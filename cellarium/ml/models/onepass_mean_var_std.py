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
from cellarium.ml.utilities.data import sparse_rows_cols_values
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


class SparseFormatCheck(torch.nn.Module):
    """
    Checks that the sparse counts a model reads are in scipy's canonical format: the column indices of each row
    strictly increasing (sorted, and without duplicate entries). The sums over the stored entries of a sparse ``x_ng``
    assume it: a duplicate entry would be counted as a nonzero of its own, which leaves the mean right but makes the
    variance wrong. Unsorted columns alone are harmless to the sums, but are rejected too, as the format is the
    contract.

    The entries that break the format are counted on the device, without waiting for it, and the count is checked
    after the first sparse minibatch (to fail early, if the data is not in the format at all) and when
    :meth:`raise_if_failed` is called (at the end of each epoch). In a multi-process run the counts of all processes
    are summed, so that every process raises.

    Args:
        owner: The name of the model, for the error message.
    """

    def __init__(self, owner: str) -> None:
        super().__init__()
        self.owner = owner
        self.n_bad: torch.Tensor
        self.register_buffer("n_bad", torch.zeros((), dtype=torch.int64), persistent=False)
        self._checked_first = False

    def reset(self) -> None:
        self.n_bad.zero_()
        self._checked_first = False

    def update(self, row: torch.Tensor, col: torch.Tensor) -> None:
        """Count the stored entries whose column is not greater than that of the entry before them in their row."""
        if len(row) > 1:
            same_row = row[1:] == row[:-1]
            self.n_bad = self.n_bad + (same_row & (col[1:] <= col[:-1])).sum()
        if not self._checked_first:
            self._checked_first = True
            self.raise_if_failed()

    def raise_if_failed(self) -> None:
        n_bad = self.n_bad.clone()
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(n_bad)
        if n_bad.item() > 0:
            raise ValueError(
                f"{self.owner} was given sparse counts that are not in canonical format: {n_bad.item()} stored "
                "entries are not to the right of the entry before them in their row. The column indices of each row "
                "must be strictly increasing (sorted, without duplicate entries), as in scipy's canonical format: "
                "duplicate entries would make the variances wrong. Call `sum_duplicates()` on the scipy matrices "
                "before they are converted (or `coalesce()` on a torch sparse COO tensor)."
            )


class GroupedMinibatch:
    """
    A minibatch of cells, grouped by batch and gene for the sums of the statistics models.

    ``present_p`` are the batches that have cells in the minibatch, ``n_p`` their cell counts, and ``values`` the
    counts in the accumulator dtype: for a dense ``x_ng`` all of them, of shape ``(n_cells, n_genes)``; for a sparse
    ``x_ng`` (CSR or COO) its stored entries, one for each nonzero. :meth:`sum_pg` sums a function of the values over
    the cells of each (present batch, gene); for a sparse ``x_ng`` the zeros that are not stored add the function at
    zero, once for each of them (see :meth:`sum_squares_pg`). Only the batches that are present are summed over, so
    that the work does not grow with the number of batches.
    """

    def __init__(
        self,
        x_ng: torch.Tensor,
        batch_index_n: torch.Tensor | None,
        n_batch: int,
        dtype: torch.dtype,
        format_check: SparseFormatCheck,
    ) -> None:
        n_cells, n_genes = x_ng.shape
        device = x_ng.device
        self.n_genes = n_genes
        self.dtype = dtype
        self.single = n_batch == 1 or batch_index_n is None
        inverse_n: torch.Tensor | None = None
        if self.single:
            self.present_p = torch.zeros(1, dtype=torch.long, device=device)
            self.n_p = torch.full((1,), n_cells, dtype=torch.long, device=device)
        else:
            assert batch_index_n is not None
            self.present_p, inverse_n = torch.unique(batch_index_n.long(), return_inverse=True)
            self.n_p = torch.bincount(inverse_n, minlength=len(self.present_p))
        self.n_p1 = self.n_p.to(dtype).unsqueeze(1)

        self.sparse = x_ng.layout in (torch.sparse_csr, torch.sparse_coo)
        if self.sparse:
            row, col, values = sparse_rows_cols_values(x_ng)
            format_check.update(row, col)
            # each entry's index in the flattened (present batch, gene) array
            self.key = col.long() if inverse_n is None else inverse_n[row] * n_genes + col.long()
            self.values = values.to(dtype)
            self.count_pg = self.sum_pg(torch.ones_like(self.values))
        else:
            self.inverse_n = inverse_n
            self.values = x_ng.to(dtype)

    def sum_pg(self, values: torch.Tensor) -> torch.Tensor:
        """The sums of ``values`` (one for each of :attr:`values`) over the cells of each (present batch, gene)."""
        n_present = len(self.present_p)
        if self.sparse:
            sums = torch.zeros(n_present * self.n_genes, dtype=values.dtype, device=values.device)
            return sums.index_add_(0, self.key, values).view(n_present, self.n_genes)
        if self.inverse_n is None:
            return values.sum(0, keepdim=True)
        sums = torch.zeros(n_present, self.n_genes, dtype=values.dtype, device=values.device)
        return sums.index_add_(0, self.inverse_n, values)

    def at_values(self, t_pg: torch.Tensor) -> torch.Tensor:
        """The entries of a ``(present batch, gene)`` array at each of :attr:`values` (broadcastable against them)."""
        if self.sparse:
            return t_pg.reshape(-1)[self.key]
        return t_pg if self.inverse_n is None else t_pg[self.inverse_n]

    def sum_squares_pg(self, dev: torch.Tensor, dev_at_zero_pg: torch.Tensor) -> torch.Tensor:
        """
        The sums of squares of a deviation over the cells of each (present batch, gene): ``dev`` is the deviation at
        each of :attr:`values`, and ``dev_at_zero_pg`` that of a zero, which for a sparse ``x_ng`` is added once for
        each zero that is not stored. Every term is nonnegative.
        """
        sums_pg = self.sum_pg(dev**2)
        if self.sparse:
            sums_pg = sums_pg + (self.n_p1 - self.count_pg) * dev_at_zero_pg**2
        return sums_pg


class OnePassMeanVarStd(CellariumModel):
    """
    Calculate the mean, variance, and standard deviation of the data in one pass (epoch).

    Tracks per-batch statistics. Use ``n_batch=1`` when there is no meaningful batch structure. After training,
    ``batch_mean_bg`` and ``batch_var_bg`` give per-batch per-gene statistics suitable for passing to
    ``get_highly_variable_genes``, and ``mean_g``, ``var_g`` and ``std_g`` those of all the cells.

    The variances are sample variances, ``M2 / (N - 1)`` with ``M2`` the sum of squared deviations from the mean,
    as scanpy (and R) compute them. A batch of one cell has variance 0, and a batch without cells a ``NaN`` mean and
    variance.

    The model keeps, for each batch, the cell count, the sum of the values and ``M2`` (the mean is the sum over the
    count). Each minibatch's own count, sum and ``M2`` (from the deviations from its own mean) are merged into them
    exactly, with the parallel algorithm of Chan et al.; so are the statistics of the processes of a multi-process
    (DDP) run at the end of the epoch, so that every process has those of all the cells. No sum of squares is ever
    taken of values far from their mean, so the variance does not lose precision. The sums of integer counts are
    exact (in float64, up to ``2**53``; in float32, up to ``2**24``).

    With ``variance=False`` only the counts and the sums are kept (half the memory): the means can be read, the
    variances cannot. The entries of a sparse ``x_ng`` are then added straight into the sums, with no per-minibatch
    arrays of the batches it has, which suits many batches (such as the groups of a pseudobulk).

    ``x_ng`` can be dense, or sparse (a CSR or COO tensor, as from
    :func:`~cellarium.ml.utilities.data.to_torch_sparse_csr`, with no :class:`~cellarium.ml.transforms.Densify` in
    front of the model): the statistics are then summed over the stored entries, and the zeros add their known
    deviations, which is much faster for single-cell counts. Sparse counts must be in scipy's canonical format, which
    is checked (see :class:`SparseFormatCheck`).

    The accumulators have the precision ``accumulator_dtype``. The statistics (``mean_g`` and so on) are returned
    as float32, the precision of the data that they are used with.

    **References:**

    1. `Algorithms for calculating variance
       <https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance>`_.

    Args:
        var_names_g: The variable names schema for the input data validation.
        n_batch: Number of batches. Use 1 to reproduce ``batch_key``=None behavior.
        output_path: Optional path to save a summary CSV at the end of training, containing
            the mean and variance for each gene. If None, no CSV will be saved.
        accumulator_dtype: The dtype of the accumulators, ``"float64"`` (default) or ``"float32"``. Use
            ``"float32"`` on devices without float64 support (MPS).
        variance: Whether to keep ``M2``, for the variances.
    """

    accepts_sparse_x_ng = True

    def __init__(
        self,
        var_names_g: np.ndarray,
        n_batch: int = 1,
        output_path: str | None = "onepass_mean_var_std_output.csv",
        accumulator_dtype: Literal["float32", "float64"] = "float64",
        variance: bool = True,
    ) -> None:
        super().__init__()
        if accumulator_dtype not in _ACCUMULATOR_DTYPES:
            raise ValueError(f"accumulator_dtype must be 'float32' or 'float64', got {accumulator_dtype!r}")
        self.var_names_g = var_names_g
        n_vars = len(self.var_names_g)
        self.n_vars = n_vars
        self.n_batch = n_batch
        self.output_path = output_path
        if (self.output_path is not None) and not self.output_path.endswith(".csv"):
            raise ValueError("OnePassMeanVarStd output_path must end with .csv")
        self.accumulator_dtype = accumulator_dtype
        self.variance = variance
        dtype = getattr(torch, accumulator_dtype)

        # per batch: the cell count (int64, so that it stays exact past 2**24 cells), the sum, and (with variance) the
        # sum of squared deviations from the mean
        self.x_size_b: torch.Tensor
        self.x_sum_bg: torch.Tensor
        self.x_m2_bg: torch.Tensor | None
        self.register_buffer("x_size_b", torch.empty(n_batch, dtype=torch.int64))
        self.register_buffer("x_sum_bg", torch.empty(n_batch, n_vars, dtype=dtype))
        self.register_buffer("x_m2_bg", torch.empty(n_batch, n_vars, dtype=dtype) if variance else None)
        self.format_check = SparseFormatCheck(type(self).__name__)

        self._dummy_param = torch.nn.Parameter(torch.empty(()))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.x_size_b.zero_()
        self.x_sum_bg.zero_()
        if self.x_m2_bg is not None:
            self.x_m2_bg.zero_()
        self.format_check.reset()
        self._dummy_param.data.zero_()

    def __setstate__(self, state: dict) -> None:
        # a model pickled when the means were kept rather than the sums (the meta-device copy in the hyperparameters of
        # an older checkpoint): its state dict is converted by _load_from_state_dict
        buffers = state.get("_buffers", {})
        if "x_mean_bg" in buffers:
            buffers["x_sum_bg"] = buffers.pop("x_mean_bg")
        state.setdefault("variance", True)
        super().__setstate__(state)

    def _load_from_state_dict(self, state_dict: dict, prefix: str, *args, **kwargs) -> None:
        mean_key = prefix + "x_mean_bg"
        if mean_key in state_dict:  # an older checkpoint, of the means: the sums are the means times the counts
            mean_bg = state_dict.pop(mean_key)
            n_b1 = state_dict[prefix + "x_size_b"].unsqueeze(1).to(mean_bg.dtype)
            state_dict[prefix + "x_sum_bg"] = mean_bg * n_b1
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    @property
    def x_mean_bg(self) -> torch.Tensor:
        """The mean of each batch, in the precision of the accumulators (0 for a batch without cells)."""
        return self.x_sum_bg / self.x_size_b.clamp(min=1).unsqueeze(1).to(self.x_sum_bg.dtype)

    def _m2(self) -> torch.Tensor:
        if self.x_m2_bg is None:
            raise ValueError("This OnePassMeanVarStd was fit with variance=False, so it has no variances.")
        return self.x_m2_bg

    def forward(
        self,
        x_ng: torch.Tensor,
        var_names_g: np.ndarray,
        batch_index_n: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """
        Args:
            x_ng: Gene counts matrix, dense or sparse (CSR or COO, in canonical format).
            var_names_g: Variable names in the input data.
            batch_index_n: Optional batch indices for each cell, required if ``n_batch`` > 1.

        Returns:
            An empty dictionary.
        """
        assert_columns_and_array_lengths_equal("x_ng", x_ng, "var_names_g", var_names_g)
        assert_arrays_equal("var_names_g", var_names_g, "var_names_g", self.var_names_g)
        if x_ng.shape[0] == 0:
            return {}
        if not self.variance:
            self._add_sums(x_ng, batch_index_n)
            return {}

        chunk = GroupedMinibatch(x_ng, batch_index_n, self.n_batch, self.x_sum_bg.dtype, self.format_check)
        sum_pg = chunk.sum_pg(chunk.values)
        mean_pg = sum_pg / chunk.n_p1
        m2_pg = chunk.sum_squares_pg(chunk.values - chunk.at_values(mean_pg), -mean_pg)
        self._merge(chunk.present_p, chunk.n_p, sum_pg, m2_pg)
        return {}

    def _add_sums(self, x_ng: torch.Tensor, batch_index_n: torch.Tensor | None) -> None:
        """Add the cells to the counts and the sums of their batches (all in batch 0 without ``batch_index_n``)."""
        n_cells = x_ng.shape[0]
        if self.n_batch == 1 or batch_index_n is None:
            batch_n = torch.zeros(n_cells, dtype=torch.long, device=x_ng.device)
        else:
            batch_n = batch_index_n.long()
        self.x_size_b += torch.bincount(batch_n, minlength=self.n_batch)
        if x_ng.layout in (torch.sparse_csr, torch.sparse_coo):
            # (duplicate or unsorted entries add up all the same: the format is not checked)
            row, col, values = sparse_rows_cols_values(x_ng)
            key = batch_n[row] * self.n_vars + col.long()  # the entry's index in the flattened (batch, gene) sums
            self.x_sum_bg.view(-1).index_add_(0, key, values.to(self.x_sum_bg.dtype))
        else:
            self.x_sum_bg.index_add_(0, batch_n, x_ng.to(self.x_sum_bg.dtype))

    def _merge(self, present_p: torch.Tensor, n_p: torch.Tensor, sum_pg: torch.Tensor, m2_pg: torch.Tensor) -> None:
        """
        Merge the cell counts ``n_p``, sums ``sum_pg`` and sums of squared deviations ``m2_pg`` of cells of the
        batches ``present_p`` (distinct) into the statistics of those batches (Chan et al.), in place.
        """
        dtype = self.x_sum_bg.dtype
        n_a_p = self.x_size_b[present_p]
        n_new_p = n_a_p + n_p
        n_a, n_c, n_new = (t.to(dtype).unsqueeze(1) for t in (n_a_p, n_p, n_new_p))
        sum_a_pg = self.x_sum_bg[present_p]
        delta_pg = sum_pg / n_c - sum_a_pg / n_a.clamp(min=1)
        m2 = self._m2()
        m2.index_put_((present_p,), m2[present_p] + m2_pg + delta_pg**2 * (n_a * n_c / n_new))
        self.x_sum_bg.index_put_((present_p,), sum_a_pg + sum_pg)
        self.x_size_b.index_put_((present_p,), n_new_p)

    def on_train_start(self, trainer: pl.Trainer) -> None:
        if trainer.world_size > 1:
            assert isinstance(trainer.strategy, DDPStrategy), (
                "OnePassMeanVarStd requires that the trainer uses the DDP strategy."
            )
            assert trainer.strategy._ddp_kwargs["broadcast_buffers"] is False, (
                "OnePassMeanVarStd requires that broadcast_buffers is set to False."
            )

    def on_train_epoch_end(self, trainer: pl.Trainer) -> None:
        self.format_check.raise_if_failed()
        if trainer.world_size > 1:
            self.merge_across_processes()
        trainer.should_stop = True

    # ---- the statistics as cell counts, means and sums of squared deviations ----

    def batch_sums(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The cell count ``n_b`` and the sum ``sum_bg`` of each batch, in the precision of the accumulators."""
        return self.x_size_b, self.x_sum_bg

    def batch_moments(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        The cell count ``n_b``, mean ``mean_bg`` and sum of squared deviations from the mean ``m2_bg`` of each batch,
        in the precision of the accumulators. A batch without cells has a mean and an ``m2`` of zero.
        """
        return self.x_size_b, self.x_mean_bg, self._m2()

    def _pooled_sums(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The cell count ``n`` and the sum ``sum_g`` of all the cells."""
        return self.x_size_b.sum(), self.x_sum_bg.sum(0)

    def pooled_moments(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The cell count ``n``, mean ``mean_g`` and sum of squared deviations ``m2_g`` of all the cells."""
        n_b, mean_bg, m2_bg = self.batch_moments()
        n, sum_g = self._pooled_sums()
        mean_g = sum_g / n.clamp(min=1).to(sum_g.dtype)
        # the deviations of the batch means from the overall mean (weighted by zero for a batch without cells)
        m2_g = (m2_bg + n_b.unsqueeze(1).to(mean_bg.dtype) * (mean_bg - mean_g) ** 2).sum(0)
        return n, mean_g, m2_g

    def set_moments(self, n_b: torch.Tensor, mean_bg: torch.Tensor, m2_bg: torch.Tensor | None) -> None:
        """
        Make the model hold the batches with cell counts ``n_b``, means ``mean_bg`` and sums of squared deviations
        from the mean ``m2_bg`` (which a model with ``variance=False`` does not keep), converted to the accumulators'
        precision.
        """
        self._set_sums(n_b, mean_bg * n_b.unsqueeze(1).to(mean_bg.dtype), m2_bg)

    def _set_sums(self, n_b: torch.Tensor, sum_bg: torch.Tensor, m2_bg: torch.Tensor | None) -> None:
        dtype, device = self.x_sum_bg.dtype, self.x_sum_bg.device
        self.x_size_b = n_b.to(device=device, dtype=torch.int64)
        has_cells_b1 = self.x_size_b.unsqueeze(1) > 0
        self.x_sum_bg = torch.where(has_cells_b1, sum_bg.to(device=device, dtype=dtype), 0)
        if self.variance:
            if m2_bg is None:
                raise ValueError("The statistics have no variances, which this model keeps.")
            self.x_m2_bg = torch.where(has_cells_b1, m2_bg.to(device=device, dtype=dtype), 0)

    def load_moments_from(self, other: OnePassMeanVarStd, scale: float = 1.0) -> None:
        """
        Make this model hold the statistics that ``other`` has fit, of the same genes: per batch if the two have
        the same number of batches, and those of all the cells of ``other`` if this model has a single batch.
        The statistics are converted to this model's ``accumulator_dtype``.

        Args:
            other: The fitted model.
            scale: The statistics are those of ``scale`` times the values that ``other`` was fit to: the sums are
                multiplied by ``scale``, the sums of squared deviations by ``scale ** 2``. For example, counts
                normalized to a total of 1e6 are 100 times those normalized to 1e4.

        Raises:
            ValueError: If the genes differ, if the batches can not be matched, or if this model keeps variances and
                ``other`` does not.
        """
        assert_arrays_equal("var_names_g", other.var_names_g, "var_names_g", self.var_names_g)
        if self.variance and not other.variance:
            raise ValueError("The statistics of a model fit with variance=False have no variances, which this keeps.")
        m2_bg: torch.Tensor | None = None
        if other.n_batch == self.n_batch:
            n_b, sum_bg = other.batch_sums()
            if self.variance:
                m2_bg = other._m2()
        elif self.n_batch == 1:
            n, sum_g = other._pooled_sums()
            n_b, sum_bg = n.reshape(1), sum_g.unsqueeze(0)
            if self.variance:
                m2_bg = other.pooled_moments()[2].unsqueeze(0)
        else:
            raise ValueError(
                f"The statistics of {other.n_batch} batches can not be used for {self.n_batch} batches: the numbers "
                "of batches must be equal, or this model must have a single batch."
            )
        self._set_sums(n_b, sum_bg * scale, None if m2_bg is None else m2_bg * scale**2)

    def merge_across_processes(self) -> None:
        """
        Combine the statistics of all the processes, so that every process has those of all the cells.

        The counts and the sums are summed. Each batch's sum of squared deviations from its overall mean is the sum
        over the processes of ``M2_p + N_p (mean_p - mean) ** 2``: a sum of nonnegative terms, so it is exact to the
        precision of the accumulators. All-reduces of the counts and of one or two ``(n_batch, n_genes)`` arrays.
        """
        n_b, sum_bg = self.batch_sums()
        total_n_b = n_b.clone()
        dist.all_reduce(total_n_b)
        total_sum_bg = sum_bg.clone()
        dist.all_reduce(total_sum_bg)

        merged_m2_bg = None
        if self.variance:
            n_b1, total_n_b1 = (t.clamp(min=1).unsqueeze(1).to(sum_bg.dtype) for t in (n_b, total_n_b))
            deviation_bg = sum_bg / n_b1 - total_sum_bg / total_n_b1
            # (a process without cells of a batch has a weight of zero)
            merged_m2_bg = self._m2() + n_b.unsqueeze(1).to(sum_bg.dtype) * deviation_bg**2
            dist.all_reduce(merged_m2_bg)

        self._set_sums(total_n_b, total_sum_bg, merged_m2_bg)

    # ---- the statistics, as float32 ----

    @property
    def mean_g(self) -> torch.Tensor:
        """Mean of all the cells, shape ``(n_genes,)``."""
        n, sum_g = self._pooled_sums()
        return torch.where(n > 0, sum_g / n.clamp(min=1).to(sum_g.dtype), float("nan")).float()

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
        return torch.where(self.x_size_b.unsqueeze(1) > 0, self.x_mean_bg, float("nan")).float()

    @property
    def batch_var_bg(self) -> torch.Tensor:
        """Per-batch sample variance, shape ``(n_batch, n_genes)``."""
        n_b, _, m2_bg = self.batch_moments()
        return _sample_variance(n_b.unsqueeze(1), m2_bg).float()

    def on_train_end(self, trainer: pl.Trainer) -> None:
        """Save a summary output CSV so we need not load the checkpoint downstream."""
        if trainer.is_global_zero and (self.output_path is not None):
            columns = {"var_names_g": self.var_names_g, "mean_g": self.mean_g.detach().cpu().numpy()}
            if self.variance:
                columns["var_g"] = self.var_g.detach().cpu().numpy()
                columns["std_g"] = self.std_g.detach().cpu().numpy()
            pd.DataFrame(columns).to_csv(self.output_path, index=False)
