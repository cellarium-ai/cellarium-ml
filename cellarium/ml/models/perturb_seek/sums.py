# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

from collections.abc import Iterator
from typing import Literal

import lightning.pytorch as pl
import numpy as np
import torch

from cellarium.ml.models.negative_binomial_regression import NegativeBinomialRegression
from cellarium.ml.models.perturb_seek.base import PerturbSeekModel
from cellarium.ml.utilities.distributed import all_reduce_sums


class PerturbSeekSums(PerturbSeekModel):
    """
    The sums over cells from which perturb_seek's tier-1 test of each (guide, gene) pair is computed, in one pass.

    Given a null fit of the genes (a :class:`~cellarium.ml.models.NegativeBinomialRegression`), each cell's score
    residual ``a = (y - μ) / (1 + μ/θ)`` is added up by guide, through two maps from the cells' guide codes
    (``group_index_n``) to rows of sums:

    * **tested rows** (``tested_row_k``), the guides under test: per (row, gene) the sums of :attr:`tested_names`
      over all strata (``Σa, Σa², Σa³``, the nonzero cells, ``Σy`` and ``Σμ``; also ``Σy², Σyμ, Σμ²`` with
      ``fold_change_se``), and per (row, stratum) the cells. These are the "hybrid" sums: the guide's totals are
      later spread over the strata in proportion to its cells.
    * **reference rows** (``reference_row_k``), the cells the tested guides are compared with: ``Σa, Σa², Σa³`` per
      (row, stratum, gene), the nonzero cells per (row, gene), and the cells per (row, stratum). A reference guide
      whose cells are left out of some genes' references gets a row of its own, so that the reference of each gene
      is a sum of rows.

    Several guides can share a row. A guide that maps to -1 is not summed, nor are cells with a guide code outside
    ``[0, K)`` (no tested guide). The strata are the batches (``batch_index_n``) of the fit.

    Args:
        var_names_g: The names of the genes.
        tested_row_k: For each of the ``K`` guide codes, its tested row, or -1.
        reference_row_k: For each of the ``K`` guide codes, its reference row, or -1.
        fit: A :class:`~cellarium.ml.models.NegativeBinomialRegression` fitted to these genes, with the same
            batches and covariates.
        n_batch: The number of batches of the fit, which are the strata.
        n_log_covariates: The number of logged covariates of the fit.
        n_covariates: The number of other covariates of the fit.
        fold_change_se: Whether to also sum ``y², yμ, μ²`` for the tested rows, for the standard error of the fold
            change.
        accumulator_dtype: The dtype of the residuals and the sums.
    """

    tested_sums_srg: torch.Tensor
    tested_n_rh: torch.Tensor
    reference_sums_srhg: torch.Tensor
    reference_nonzero_rg: torch.Tensor
    reference_n_rh: torch.Tensor
    tested_row_k: torch.Tensor
    reference_row_k: torch.Tensor

    def __init__(
        self,
        var_names_g: np.ndarray,
        tested_row_k: np.ndarray,
        reference_row_k: np.ndarray,
        fit: NegativeBinomialRegression,
        n_batch: int = 1,
        n_log_covariates: int = 0,
        n_covariates: int = 0,
        fold_change_se: bool = False,
        accumulator_dtype: Literal["float32", "float64"] = "float32",
    ) -> None:
        row_maps = {"tested_row_k": tested_row_k, "reference_row_k": reference_row_k}
        super().__init__(var_names_g, fit, n_batch, n_log_covariates, n_covariates, accumulator_dtype, row_maps)
        self.fold_change_se = fold_change_se

        G, H = len(var_names_g), n_batch
        n_tested, n_reference = (int(np.max(rows, initial=-1)) + 1 for rows in row_maps.values())
        shapes = {
            "tested_sums_srg": (len(self.tested_names), n_tested, G),
            "tested_n_rh": (n_tested, H),
            "reference_sums_srhg": (len(self.reference_names), n_reference, H, G),
            "reference_nonzero_rg": (n_reference, G),
            "reference_n_rh": (n_reference, H),
        }
        for name, shape in shapes.items():
            self.register_buffer(name, torch.zeros(shape, dtype=self.residual_dtype))
        self.reset_parameters()

    @property
    def tested_names(self) -> tuple[str, ...]:
        """The sums of the tested rows, in the order of the first axis of ``tested_sums_srg``."""
        return ("a", "a2", "a3", "nonzero", "y", "mu") + (("y2", "y_mu", "mu2") if self.fold_change_se else ())

    @property
    def reference_names(self) -> tuple[str, ...]:
        """The sums of the reference rows, in the order of the first axis of ``reference_sums_srhg``."""
        return ("a", "a2", "a3")

    @property
    def tested_sums(self) -> dict[str, torch.Tensor]:
        """The sums of the tested rows by name, each ``(rows, G)``."""
        return dict(zip(self.tested_names, self.tested_sums_srg))

    @property
    def reference_sums(self) -> dict[str, torch.Tensor]:
        """The sums of the reference rows by name, each ``(rows, H, G)``."""
        return dict(zip(self.reference_names, self.reference_sums_srhg))

    @torch.no_grad()
    def forward(
        self,
        x_ng: torch.Tensor,
        var_names_g: np.ndarray,
        group_index_n: torch.Tensor,
        batch_index_n: torch.Tensor | None = None,
        log_covariates_nc: torch.Tensor | None = None,
        covariates_nc: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """
        Add the cells of a minibatch to the sums.

        Args:
            x_ng: Counts, dense.
            var_names_g: The names of the genes.
            group_index_n: Each cell's guide code.
            batch_index_n: Each cell's batch, if ``n_batch > 1``.
            log_covariates_nc: The covariates that enter logged, if ``n_log_covariates > 0``.
            covariates_nc: The covariates that enter as they are, if ``n_covariates > 0``.

        Returns:
            An empty dictionary.
        """
        _, rows, b_n, y, mu, a = self._residuals(
            x_ng, var_names_g, group_index_n, batch_index_n, log_covariates_nc, covariates_nc
        )
        tested, reference = rows["tested_row_k"], rows["reference_row_k"]
        ones, H = torch.ones_like(y[:, 0]), self.n_batch

        t = tested >= 0
        self.tested_n_rh.view(-1).index_add_(0, tested[t] * H + b_n[t], ones[t])
        for sums_rg, values in zip(self.tested_sums_srg, self._tested_values(y[t], mu[t], a[t])):
            sums_rg.index_add_(0, tested[t], values)

        r = reference >= 0
        flat = reference[r] * H + b_n[r]
        self.reference_n_rh.view(-1).index_add_(0, flat, ones[r])
        self.reference_nonzero_rg.index_add_(0, reference[r], (y[r] > 0).to(y.dtype))
        a_r = a[r]
        for power, sums_rhg in enumerate(self.reference_sums_srhg, start=1):
            sums_rhg.view(-1, sums_rhg.shape[-1]).index_add_(0, flat, a_r**power)
        return {}

    def _tested_values(self, y: torch.Tensor, mu: torch.Tensor, a: torch.Tensor) -> Iterator[torch.Tensor]:
        """The per-cell values of each of :attr:`tested_names`, in that order, one at a time."""
        yield from (a, a**2, a**3, (y > 0).to(a.dtype), y, mu)
        if self.fold_change_se:
            yield from (y**2, y * mu, mu**2)

    @torch.no_grad()
    def on_train_epoch_end(self, trainer: pl.Trainer) -> None:
        """Combine the sums of all devices; one pass is all it takes."""
        all_reduce_sums(
            trainer,
            [
                self.tested_sums_srg,
                self.tested_n_rh,
                self.reference_sums_srhg,
                self.reference_nonzero_rg,
                self.reference_n_rh,
            ],
        )
        trainer.should_stop = True
