# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

from typing import Literal

import lightning.pytorch as pl
import numpy as np
import torch

from cellarium.ml.models.model import CellariumModel
from cellarium.ml.models.negative_binomial_regression import NegativeBinomialRegression
from cellarium.ml.utilities.distributed import check_strategy_for_sums
from cellarium.ml.utilities.perturb_seek import cell_design, nb_mean, score_residual
from cellarium.ml.utilities.testing import assert_arrays_equal, assert_columns_and_array_lengths_equal


class PerturbSeekModel(CellariumModel):
    """
    The part shared by perturb_seek's one-pass models: the score residuals ``a = (y - μ) / (1 + μ/θ)`` of a null fit,
    for the cells whose guide code maps to a row.

    A subclass registers its buffers, and the arrays it needs as buffers through :meth:`_register_constant`, then
    calls :meth:`reset_parameters`. Every other buffer starts at zero, and is filled by the pass.

    Args:
        var_names_g: The names of the genes.
        fit: A :class:`~cellarium.ml.models.NegativeBinomialRegression` fitted to these genes, with the same
            batches and covariates.
        n_batch: The number of batches of the fit, which are the strata.
        n_log_covariates: The number of logged covariates of the fit.
        n_covariates: The number of other covariates of the fit.
        dtype: The dtype of the residuals.
        row_maps: Maps from the ``K`` guide codes to rows, by name, each with -1 for a guide not in the map. Each is
            a ``(K + 1,)`` buffer, whose last entry, -1, is for cells with a code outside ``[0, K)``.
    """

    beta_gd: torch.Tensor
    theta_g: torch.Tensor

    def __init__(
        self,
        var_names_g: np.ndarray,
        fit: NegativeBinomialRegression,
        n_batch: int,
        n_log_covariates: int,
        n_covariates: int,
        dtype: Literal["float32", "float64"],
        row_maps: dict[str, np.ndarray],
    ) -> None:
        super().__init__()
        self.var_names_g = var_names_g
        self.n_batch = n_batch
        self.n_log_covariates = n_log_covariates
        self.n_covariates = n_covariates
        self.residual_dtype = getattr(torch, dtype)
        # kept as arrays, so that a model made on the meta device has them when it is initialized for training
        self._constants: dict[str, torch.Tensor] = {}
        beta_gd, theta_g = self._fit_values(fit)
        self._register_constant("beta_gd", beta_gd)
        self._register_constant("theta_g", theta_g)
        if len({len(rows) for rows in row_maps.values()}) > 1:
            raise ValueError(f"{', '.join(row_maps)} must have one entry per guide code.")
        self.row_map_names = tuple(row_maps)
        for name, rows in row_maps.items():
            self._register_constant(name, np.append(np.asarray(rows, dtype=np.int64), -1))
        # DDP requires at least one parameter with requires_grad=True even when no optimizer is used
        self._dummy_param = torch.nn.Parameter(torch.empty(()))

    def _register_constant(self, name: str, values: np.ndarray) -> None:
        """Register a buffer that :meth:`reset_parameters` sets to ``values``, in the model's dtype if floating."""
        tensor = torch.from_numpy(values)
        tensor = tensor.to(self.residual_dtype) if tensor.is_floating_point() else tensor
        self._constants[name] = tensor
        self.register_buffer(name, torch.empty(tensor.shape, dtype=tensor.dtype))  # on the default device

    def reset_parameters(self) -> None:
        for buffer in self.buffers():
            buffer.zero_()
        for name, values in self._constants.items():
            getattr(self, name).copy_(values)
        self._dummy_param.data.zero_()

    def _fit_values(self, fit: NegativeBinomialRegression) -> tuple[np.ndarray, np.ndarray]:
        """The fit's ``β`` and ``θ``, after checking that it is a finished fit of these genes and covariates."""
        if not fit.is_fitted:
            raise ValueError("The fit has not finished.")
        assert_arrays_equal("fit.var_names_g", fit.var_names_g, "var_names_g", self.var_names_g)
        mine = (self.n_batch, self.n_log_covariates, self.n_covariates)
        theirs = (fit.n_batch, fit.n_log_covariates, fit.n_covariates)
        if mine != theirs:
            raise ValueError(f"The fit has (n_batch, n_log_covariates, n_covariates) {theirs}, but this model {mine}.")
        return fit.beta_gd.cpu().numpy(), fit.theta_g.cpu().numpy()

    def _residuals(
        self,
        x_ng: torch.Tensor,
        var_names_g: np.ndarray,
        group_index_n: torch.Tensor,
        batch_index_n: torch.Tensor | None,
        log_covariates_nc: torch.Tensor | None,
        covariates_nc: torch.Tensor | None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        The cells with a row in some map: which they are among the minibatch's (``keep``), and for those, their row
        in each map (-1 if none), batch, counts ``y``, means ``μ`` and residuals ``a``.
        """
        assert_columns_and_array_lengths_equal("x_ng", x_ng, "var_names_g", var_names_g)
        assert_arrays_equal("var_names_g", var_names_g, "self.var_names_g", self.var_names_g)
        n_codes = len(self._constants[self.row_map_names[0]]) - 1
        codes = group_index_n.long().clamp(-1, n_codes)  # the codes outside [0, K) map through the last entry, -1
        rows = {name: getattr(self, name)[codes] for name in self.row_map_names}
        keep = torch.stack(list(rows.values())).ge(0).any(0)
        b_n, z_nc = cell_design(
            len(x_ng),
            batch_index_n,
            log_covariates_nc,
            covariates_nc,
            self.n_log_covariates,
            self.n_covariates,
            self.residual_dtype,
            x_ng.device,
        )
        y, b_n = x_ng[keep].to(self.residual_dtype), b_n[keep]
        mu = nb_mean(z_nc[keep], b_n, self.beta_gd)
        return (
            keep,
            {name: rows_n[keep] for name, rows_n in rows.items()},
            b_n,
            y,
            mu,
            score_residual(y, mu, self.theta_g),
        )

    def on_train_start(self, trainer: pl.Trainer) -> None:
        check_strategy_for_sums(trainer, type(self).__name__)
