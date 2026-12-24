# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

from typing import Literal

import lightning.pytorch as pl
import numpy as np
import torch

from cellarium.ml.models.negative_binomial_regression import NegativeBinomialRegression
from cellarium.ml.models.perturb_seek.base import PerturbSeekModel
from cellarium.ml.utilities.distributed import all_reduce_sums


class PerturbSeekResidualGather(PerturbSeekModel):
    """
    The per-cell residuals that perturb_seek's tier 2 needs, gathered in one pass.

    Given a null fit of the genes (a :class:`~cellarium.ml.models.NegativeBinomialRegression`), the score residuals
    ``a = (y - μ) / (1 + μ/θ)`` of the cells of each row (``row_k`` maps the cells' guide codes, ``group_index_n``, to
    rows) are gathered for the genes of that row's **blocks**. Block ``j`` is row ``block_row_j[j]`` and gene
    ``block_gene_j[j]``. It occupies the slots ``block_offset_j[j]`` to ``block_offset_j[j] + n_cells_r[r]`` of
    ``residuals_s``, and the cell of rank ``q`` in its row is at offset ``q``. So the slots of a row's cells are in the
    order their ranks give, such as by stratum.

    Each cell is read once and each slot is written once, so the devices' buffers are combined by a sum. A row whose
    number of cells read differs from ``n_cells_r`` is an error at the end of the pass.

    Args:
        var_names_g: The names of the genes.
        row_k: For each of the ``K`` guide codes, its row, or -1.
        n_cells_r: The cells of each row.
        block_row_j: The row of each block, nondecreasing.
        block_gene_j: The gene of each block, as an index into ``var_names_g``.
        fit: A :class:`~cellarium.ml.models.NegativeBinomialRegression` fitted to these genes, with the same
            batches and covariates.
        n_batch: The number of batches of the fit.
        n_log_covariates: The number of logged covariates of the fit.
        n_covariates: The number of other covariates of the fit.
        dtype: The dtype of the residuals.
    """

    residuals_s: torch.Tensor
    n_read_r: torch.Tensor
    row_k: torch.Tensor
    n_cells_r: torch.Tensor
    row_block_start_r: torch.Tensor
    block_row_j: torch.Tensor
    block_gene_j: torch.Tensor
    block_offset_j: torch.Tensor

    def __init__(
        self,
        var_names_g: np.ndarray,
        row_k: np.ndarray,
        n_cells_r: np.ndarray,
        block_row_j: np.ndarray,
        block_gene_j: np.ndarray,
        fit: NegativeBinomialRegression,
        n_batch: int = 1,
        n_log_covariates: int = 0,
        n_covariates: int = 0,
        dtype: Literal["float32", "float64"] = "float32",
    ) -> None:
        super().__init__(var_names_g, fit, n_batch, n_log_covariates, n_covariates, dtype, {"row_k": row_k})
        n_cells_r, block_row_j = np.asarray(n_cells_r, dtype=np.int64), np.asarray(block_row_j, dtype=np.int64)
        if (np.diff(block_row_j) < 0).any():
            raise ValueError("block_row_j must be nondecreasing.")
        block_size_j = n_cells_r[block_row_j]
        self._register_constant("n_cells_r", n_cells_r)
        self._register_constant("row_block_start_r", np.searchsorted(block_row_j, np.arange(len(n_cells_r) + 1)))
        self._register_constant("block_row_j", block_row_j)
        self._register_constant("block_gene_j", np.asarray(block_gene_j, dtype=np.int64))
        self._register_constant("block_offset_j", np.cumsum(block_size_j) - block_size_j)
        self.register_buffer("residuals_s", torch.zeros(int(block_size_j.sum()), dtype=self.residual_dtype))
        self.register_buffer("n_read_r", torch.zeros(len(n_cells_r), dtype=torch.long))
        self.reset_parameters()

    def block(self, j: int) -> torch.Tensor:
        """The residuals of block ``j``, by the rank of the cells in its row."""
        start = int(self.block_offset_j[j])
        return self.residuals_s[start : start + int(self.n_cells_r[self.block_row_j[j]])]

    @torch.no_grad()
    def forward(
        self,
        x_ng: torch.Tensor,
        var_names_g: np.ndarray,
        group_index_n: torch.Tensor,
        rank_n: torch.Tensor,
        batch_index_n: torch.Tensor | None = None,
        log_covariates_nc: torch.Tensor | None = None,
        covariates_nc: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """
        Write the residuals of the cells of a minibatch into their slots.

        Args:
            x_ng: Counts, dense.
            var_names_g: The names of the genes.
            group_index_n: Each cell's guide code.
            rank_n: Each cell's rank in its row, in ``[0, n_cells_r)``, ``(n,)`` or ``(n, 1)``.
            batch_index_n: Each cell's batch, if ``n_batch > 1``.
            log_covariates_nc: The covariates that enter logged, if ``n_log_covariates > 0``.
            covariates_nc: The covariates that enter as they are, if ``n_covariates > 0``.

        Returns:
            An empty dictionary.
        """
        keep, rows, _, _, _, a = self._residuals(
            x_ng, var_names_g, group_index_n, batch_index_n, log_covariates_nc, covariates_nc
        )
        row, rank = rows["row_k"], rank_n.reshape(-1)[keep].long()
        in_row = (rank >= 0) & (rank < self.n_cells_r[row])  # a cell out of its row is not written, nor counted
        row, rank, a = row[in_row], rank[in_row], a[in_row]
        self.n_read_r.index_add_(0, row, torch.ones_like(row))

        # one entry per (cell, block of its row)
        first = self.row_block_start_r[row]
        n_blocks = self.row_block_start_r[row + 1] - first
        cell = torch.repeat_interleave(torch.arange(len(row), device=row.device), n_blocks)
        j = first[cell] + torch.arange(len(cell), device=row.device) - (n_blocks.cumsum(0) - n_blocks)[cell]
        self.residuals_s[self.block_offset_j[j] + rank[cell]] = a[cell, self.block_gene_j[j]]
        return {}

    @torch.no_grad()
    def on_train_epoch_end(self, trainer: pl.Trainer) -> None:
        """Combine the slots of all devices, and check that every cell of every row was read once."""
        all_reduce_sums(trainer, [self.residuals_s, self.n_read_r])
        wrong = torch.nonzero(self.n_read_r != self.n_cells_r).flatten()
        if len(wrong):
            r = int(wrong[0])
            raise RuntimeError(
                f"{len(wrong)} rows were not read whole: row {r} has {int(self.n_cells_r[r])} cells, but "
                f"{int(self.n_read_r[r])} were read with a rank in [0, {int(self.n_cells_r[r])})."
            )
        trainer.should_stop = True
