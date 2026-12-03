# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import Literal

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from lightning.pytorch.strategies import DDPStrategy

from cellarium.ml.models.model import CellariumModel
from cellarium.ml.utilities.testing import (
    assert_arrays_equal,
    assert_columns_and_array_lengths_equal,
)

_ACCUMULATOR_DTYPES = ("float32", "float64")


def _sample_variance(n: torch.Tensor, m2: torch.Tensor) -> torch.Tensor:
    """
    The sample variance (with Bessel's correction, ``M2 / (N - 1)``, as scanpy and R compute it) from the cell count
    ``n`` and the sum of squared deviations from the mean ``m2`` (``n`` broadcasts against ``m2``). As in scanpy, a
    single cell has variance 0; no cells, ``NaN``.
    """
    variance = m2 / (n - 1).clamp(min=1).to(m2.dtype)
    return torch.where(n > 0, variance, torch.full_like(variance, float("nan")))


class OnePassMeanVarStd(CellariumModel):
    """
    Calculate the mean, variance, and standard deviation of the data in one pass (epoch) using running sums and
    running squared sums.

    Tracks per-batch statistics. Use ``n_batch=1`` when there is no meaningful batch structure. After training,
    ``batch_mean_bg`` and ``batch_var_bg`` give per-batch per-gene statistics suitable for passing to
    ``get_highly_variable_genes``, and ``mean_g``, ``var_g`` and ``std_g`` those of all the cells.

    The variances are sample variances, ``M2 / (N - 1)`` with ``M2`` the sum of squared deviations from the mean,
    as scanpy (and R) compute them. A batch of one cell has variance 0, and a batch without cells a ``NaN`` mean and
    variance.

    With ``algorithm="shifted_data"`` the sums are of the values minus a per-batch, per-gene shift (the mean of the
    first cells that a process sees from the batch), so that the variance is not computed as the difference of two
    large, nearly equal numbers. Any shift gives the same answer in exact arithmetic; one near the mean avoids the
    loss of precision. With ``algorithm="naive"`` the shift is zero.

    In a multi-process (DDP) run every process picks its own shifts, with no communication during the epoch. At the
    end of the epoch the processes combine their statistics exactly, as means and sums of squared deviations (the
    parallel algorithm of Chan et al.), so that every process has the statistics of all the cells.

    The accumulators have the precision ``accumulator_dtype``. The statistics (``mean_g`` and so on) are returned
    as float32, the precision of the data that they are used with.

    **References:**

    1. `Algorithms for calculating variance
       <https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance>`_.

    Args:
        var_names_g: The variable names schema for the input data validation.
        algorithm: ``"shifted_data"`` (default, numerically stable) or ``"naive"``.
        n_batch: Number of batches. Use 1 to reproduce ``batch_key``=None behavior.
        output_path: Optional path to save a summary CSV at the end of training, containing
            the mean and variance for each gene. If None, no CSV will be saved.
        accumulator_dtype: The dtype of the accumulators, ``"float64"`` (default) or ``"float32"``. Use
            ``"float32"`` on devices without float64 support (MPS).
    """

    def __init__(
        self,
        var_names_g: np.ndarray,
        algorithm: Literal["naive", "shifted_data"] = "shifted_data",
        n_batch: int = 1,
        output_path: str | None = "onepass_mean_var_std_output.csv",
        accumulator_dtype: Literal["float32", "float64"] = "float64",
    ) -> None:
        super().__init__()
        if algorithm not in ("naive", "shifted_data"):
            raise ValueError(f"algorithm must be 'naive' or 'shifted_data', got {algorithm!r}")
        if accumulator_dtype not in _ACCUMULATOR_DTYPES:
            raise ValueError(f"accumulator_dtype must be 'float32' or 'float64', got {accumulator_dtype!r}")
        self.var_names_g = var_names_g
        n_vars = len(self.var_names_g)
        self.n_vars = n_vars
        self.algorithm = algorithm
        self.n_batch = n_batch
        self.output_path = output_path
        if (self.output_path is not None) and not self.output_path.endswith(".csv"):
            raise ValueError("OnePassMeanVarStd output_path must end with .csv")
        self.accumulator_dtype = accumulator_dtype
        dtype = getattr(torch, accumulator_dtype)

        # The sums are of ``x - x_shift_bg``, not of ``x``. The shift of a batch is set when the batch first appears
        # (``x_shift_set_b``), and stays zero with ``algorithm="naive"``.
        self.x_shift_bg: torch.Tensor
        self.x_shift_set_b: torch.Tensor
        self.x_sums_bg: torch.Tensor
        self.x_squared_sums_bg: torch.Tensor
        self.x_size_b: torch.Tensor
        self.register_buffer("x_shift_bg", torch.empty(n_batch, n_vars, dtype=dtype))
        self.register_buffer("x_shift_set_b", torch.empty(n_batch, dtype=torch.bool))
        self.register_buffer("x_sums_bg", torch.empty(n_batch, n_vars, dtype=dtype))
        self.register_buffer("x_squared_sums_bg", torch.empty(n_batch, n_vars, dtype=dtype))
        # int64 so that the count stays exact past 2**24 cells (a float32 count stops incrementing there)
        self.register_buffer("x_size_b", torch.empty(n_batch, dtype=torch.int64))
        # whether every batch has a shift (a cache, to skip looking for batches without one once they all have one)
        self._shifts_complete = False

        self._dummy_param = torch.nn.Parameter(torch.empty(()))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.x_shift_bg.zero_()
        self.x_shift_set_b.zero_()
        self.x_sums_bg.zero_()
        self.x_squared_sums_bg.zero_()
        self.x_size_b.zero_()
        self._dummy_param.data.zero_()
        self._shifts_complete = False

    def forward(
        self,
        x_ng: torch.Tensor,
        var_names_g: np.ndarray,
        batch_index_n: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """
        Args:
            x_ng: Gene counts matrix.
            var_names_g: Variable names in the input data.
            batch_index_n: Optional batch indices for each cell, required if ``n_batch`` > 1.

        Returns:
            An empty dictionary.
        """
        assert_columns_and_array_lengths_equal("x_ng", x_ng, "var_names_g", var_names_g)
        assert_arrays_equal("var_names_g", var_names_g, "var_names_g", self.var_names_g)

        if batch_index_n is None:
            batch_index_n = torch.zeros(x_ng.shape[0], dtype=torch.long, device=x_ng.device)
        else:
            batch_index_n = batch_index_n.long()  # needed for scatter_add_

        x_ng = x_ng.to(self.x_sums_bg.dtype)
        if self.algorithm == "shifted_data":
            self._set_new_shifts(x_ng, batch_index_n)
        dev_ng = x_ng - self.x_shift_bg[batch_index_n]

        idx_expanded_ng = batch_index_n.unsqueeze(1).expand_as(dev_ng)
        sums_contrib_bg = torch.zeros_like(self.x_sums_bg)
        sq_sums_contrib_bg = torch.zeros_like(self.x_squared_sums_bg)
        sums_contrib_bg.scatter_add_(0, idx_expanded_ng, dev_ng)
        sq_sums_contrib_bg.scatter_add_(0, idx_expanded_ng, dev_ng**2)
        self.x_sums_bg = self.x_sums_bg + sums_contrib_bg
        self.x_squared_sums_bg = self.x_squared_sums_bg + sq_sums_contrib_bg
        self.x_size_b = self.x_size_b + torch.bincount(batch_index_n, minlength=self.n_batch)

        return {}

    def _set_new_shifts(self, x_ng: torch.Tensor, batch_index_n: torch.Tensor) -> None:
        """
        Set the shift of every batch that has cells in ``x_ng`` and no shift yet to the mean of those cells. Each
        process sets its own shifts (see :meth:`merge_across_processes`).
        """
        if self._shifts_complete:
            return
        new_n = ~self.x_shift_set_b[batch_index_n]
        if not bool(new_n.any()):
            return
        new_batches_u, inverse_n = torch.unique(batch_index_n[new_n], return_inverse=True)
        sums_ug = torch.zeros(len(new_batches_u), self.n_vars, dtype=x_ng.dtype, device=x_ng.device)
        sums_ug.index_add_(0, inverse_n, x_ng[new_n])
        counts_u = torch.bincount(inverse_n, minlength=len(new_batches_u))
        self.x_shift_bg = self.x_shift_bg.index_copy(0, new_batches_u, sums_ug / counts_u.unsqueeze(1))
        self.x_shift_set_b = self.x_shift_set_b.index_fill(0, new_batches_u, True)
        self._shifts_complete = bool(self.x_shift_set_b.all())

    def on_train_start(self, trainer: pl.Trainer) -> None:
        if trainer.world_size > 1:
            assert isinstance(trainer.strategy, DDPStrategy), (
                "OnePassMeanVarStd requires that the trainer uses the DDP strategy."
            )
            assert trainer.strategy._ddp_kwargs["broadcast_buffers"] is False, (
                "OnePassMeanVarStd requires that broadcast_buffers is set to False."
            )

    def on_train_epoch_end(self, trainer: pl.Trainer) -> None:
        if trainer.world_size > 1:
            self.merge_across_processes()
        trainer.should_stop = True

    # ---- the statistics as cell counts, means and sums of squared deviations ----

    def batch_moments(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        The cell count ``n_b``, mean ``mean_bg`` and sum of squared deviations from the mean ``m2_bg`` of each batch,
        in the precision of the accumulators. A batch without cells has a mean of its shift (zero if it has none)
        and an ``m2`` of zero.
        """
        n_b = self.x_size_b
        n_b1 = n_b.clamp(min=1).unsqueeze(1).to(self.x_sums_bg.dtype)
        mean_bg = self.x_shift_bg + self.x_sums_bg / n_b1
        # never negative in exact arithmetic
        m2_bg = (self.x_squared_sums_bg - self.x_sums_bg**2 / n_b1).clamp(min=0)
        return n_b, mean_bg, m2_bg

    def pooled_moments(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The cell count ``n``, mean ``mean_g`` and sum of squared deviations ``m2_g`` of all the cells."""
        n_b, mean_bg, m2_bg = self.batch_moments()
        n = n_b.sum()
        weight_b1 = n_b.unsqueeze(1).to(mean_bg.dtype)
        mean_g = (weight_b1 * mean_bg).sum(0) / n.clamp(min=1).to(mean_bg.dtype)
        # the deviations of the batch means from the overall mean (weighted by zero for a batch without cells)
        m2_g = (m2_bg + weight_b1 * (mean_bg - mean_g) ** 2).sum(0)
        return n, mean_g, m2_g

    def set_moments(self, n_b: torch.Tensor, mean_bg: torch.Tensor, m2_bg: torch.Tensor) -> None:
        """
        Make the accumulators hold the batches with cell counts ``n_b``, means ``mean_bg`` and sums of squared
        deviations from the mean ``m2_bg``: the shift of each batch is its mean, so the sums are zero.
        """
        dtype, device = self.x_sums_bg.dtype, self.x_sums_bg.device
        self.x_size_b = n_b.to(device=device, dtype=torch.int64)
        self.x_shift_set_b = self.x_size_b > 0
        self.x_shift_bg = torch.where(self.x_shift_set_b.unsqueeze(1), mean_bg.to(device=device, dtype=dtype), 0)
        self.x_sums_bg = torch.zeros_like(self.x_sums_bg)
        self.x_squared_sums_bg = m2_bg.to(device=device, dtype=dtype)
        self._shifts_complete = bool(self.x_shift_set_b.all())

    def load_moments_from(self, other: OnePassMeanVarStd) -> None:
        """
        Make this model hold the statistics that ``other`` has fit, of the same genes: per batch if the two have
        the same number of batches, and those of all the cells of ``other`` if this model has a single batch.
        The statistics are converted to this model's ``accumulator_dtype``.

        Raises:
            ValueError: If the genes differ, or the batches can not be matched.
        """
        assert_arrays_equal("var_names_g", other.var_names_g, "var_names_g", self.var_names_g)
        if other.n_batch == self.n_batch:
            self.set_moments(*other.batch_moments())
        elif self.n_batch == 1:
            n, mean_g, m2_g = other.pooled_moments()
            self.set_moments(n.reshape(1), mean_g.unsqueeze(0), m2_g.unsqueeze(0))
        else:
            raise ValueError(
                f"The statistics of {other.n_batch} batches can not be used for {self.n_batch} batches: the numbers "
                "of batches must be equal, or this model must have a single batch."
            )

    def merge_across_processes(self) -> None:
        """
        Combine the statistics of all the processes, so that every process has those of all the cells.

        The processes have different shifts, so their sums can not simply be added. Instead each batch's overall mean
        is found from the processes' cell counts and means, and its sum of squared deviations from that mean is the
        sum over the processes of ``M2_p + N_p (mean_p - mean) ** 2``: a sum of nonnegative terms, so it is exact to
        the precision of the accumulators. Two all-reduces of ``(n_batch, n_genes)`` arrays, and one of the counts.
        """
        n_b, mean_bg, m2_bg = self.batch_moments()
        weight_b1 = n_b.unsqueeze(1).to(mean_bg.dtype)

        total_n_b = n_b.clone()
        dist.all_reduce(total_n_b)
        total_bg = weight_b1 * mean_bg
        dist.all_reduce(total_bg)
        merged_mean_bg = total_bg / total_n_b.clamp(min=1).unsqueeze(1).to(mean_bg.dtype)

        merged_m2_bg = m2_bg + weight_b1 * (mean_bg - merged_mean_bg) ** 2
        dist.all_reduce(merged_m2_bg)

        self.set_moments(total_n_b, merged_mean_bg, merged_m2_bg)

    # ---- the statistics, as float32 ----

    @property
    def mean_g(self) -> torch.Tensor:
        """Mean of all the cells, shape ``(n_genes,)``."""
        n, mean_g, _ = self.pooled_moments()
        return torch.where(n > 0, mean_g, float("nan")).float()

    @property
    def var_g(self) -> torch.Tensor:
        """Sample variance of all the cells, shape ``(n_genes,)``."""
        n, _, m2_g = self.pooled_moments()
        return _sample_variance(n, m2_g).float()

    @property
    def std_g(self) -> torch.Tensor:
        """Sample standard deviation of all the cells, shape ``(n_genes,)``."""
        return torch.sqrt(self.var_g)

    @property
    def batch_mean_bg(self) -> torch.Tensor:
        """Per-batch mean, shape ``(n_batch, n_genes)``."""
        n_b, mean_bg, _ = self.batch_moments()
        return torch.where(n_b.unsqueeze(1) > 0, mean_bg, float("nan")).float()

    @property
    def batch_var_bg(self) -> torch.Tensor:
        """Per-batch sample variance, shape ``(n_batch, n_genes)``."""
        n_b, _, m2_bg = self.batch_moments()
        return _sample_variance(n_b.unsqueeze(1), m2_bg).float()

    def on_train_end(self, trainer: pl.Trainer) -> None:
        """Save a summary output CSV so we need not load the checkpoint downstream."""
        if trainer.is_global_zero and (self.output_path is not None):
            df = pd.DataFrame(
                {
                    "var_names_g": self.var_names_g,
                    "mean_g": self.mean_g.detach().cpu().numpy(),
                    "var_g": self.var_g.detach().cpu().numpy(),
                    "std_g": self.std_g.detach().cpu().numpy(),
                }
            )
            df.to_csv(self.output_path, index=False)
