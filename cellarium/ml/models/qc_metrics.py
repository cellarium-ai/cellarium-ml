# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from lightning.pytorch.strategies import DDPStrategy

from cellarium.ml.models.model import CellariumModel
from cellarium.ml.models.onepass_mean_var_std import SparseFormatCheck
from cellarium.ml.utilities.data import sparse_rows_cols_values
from cellarium.ml.utilities.testing import assert_arrays_equal, assert_columns_and_array_lengths_equal

_ACCUMULATOR_DTYPES = ("float32", "float64")


def feature_type_suffix(feature_type: str) -> str:
    """The suffix of the per-cell metrics of a feature type: ``"Antibody Capture"`` gives ``"antibody_capture"``."""
    return re.sub(r"[^0-9a-z]+", "_", str(feature_type).lower()).strip("_") or "features"


class QCMetrics(CellariumModel):
    """
    Quality-control metrics of raw counts, computed in one pass (epoch) over the cells.

    **Per feature**, of all the cells: the total count, and the number of cells in which the feature is detected
    (nonzero), per batch if ``n_batch > 1`` (see :meth:`feature_metrics`).

    **Per cell**, when the batches carry the positions of their cells (``row_indices_n``, between 0 and ``n_obs``)
    and ``n_obs`` is given (see :attr:`cell_metrics`), of the gene features:

    * ``total_count``: the total count of the genes, and ``n_features_nonzero`` the number of genes detected;
    * ``frac_count_<name>``: the fraction of the gene count in each of the sets of genes ``feature_sets`` (for example
      the mitochondrial genes);
    * ``max_feature_frac``: the fraction of the gene count in the gene with the most counts;
    * ``entropy``: the entropy (in nats) of the distribution of the cell's gene counts over the genes, a measure of
      the complexity of its transcriptome, estimated with the coverage-adjusted estimator of Chao and Shen (2003),
      which corrects for the genes that a cell's counts are too few to detect. With ``T`` the gene count, ``f1`` the
      number of genes with a count of 1 (``T - 1`` if every count is 1), the coverage ``C = 1 - f1 / T`` and
      ``p_g = C x_g / T``, it is ``-sum_g p_g log(p_g) / (1 - (1 - p_g) ** T)`` over the detected genes;

    and of the features that are not genes, ``total_count_<type>`` and ``n_features_nonzero_<type>`` for each of
    their types (``feature_types_g``; the suffix is the type in lower case, with ``_`` for other characters). Of the
    CRISPR guides (``guide_mask_g``): ``top_guide``, the index among the guides of the guide with the most counts
    (the first, in the order of the features, of guides with equal counts; -1 if no guide is detected),
    ``top_guide_count``, ``top_guide_frac`` (of the cell's guide count) and ``second_guide_count``, the count of the
    guide with the most counts after it (equal to ``top_guide_count`` if two guides tie). A cell with no gene counts
    has ``NaN`` fractions and entropy.

    The counts are those of the stored entries of a sparse ``x_ng`` (CSR or COO, in canonical format, see
    :class:`~cellarium.ml.models.onepass_mean_var_std.SparseFormatCheck`), or of a dense one. In a multi-process (DDP)
    run, the per-feature sums of the processes are added up, and their per-cell metrics are gathered, at the end of
    the epoch, so that every process has those of all the cells; every cell must be read exactly once.

    Args:
        var_names_g: The names of the features.
        gene_mask_g: Whether each feature is a gene (all of them by default).
        feature_types_g: The type of each feature, for the per-cell metrics of the features that are not genes (which
            are of the type ``"other"`` without it).
        feature_sets: Sets of genes, by name: lists of feature names, all of them genes.
        guide_mask_g: Whether each feature is a CRISPR guide (none by default).
        n_batch: The number of batches, for the per-batch counts of the cells in which a feature is detected (with
            ``batch_index_n``).
        n_obs: The number of cells, for the per-cell metrics. ``None`` computes the per-feature metrics only.
        accumulator_dtype: The precision of the sums, ``"float64"`` (default) or ``"float32"`` (for MPS).
    """

    accepts_sparse_x_ng = True

    def __init__(
        self,
        var_names_g: np.ndarray,
        gene_mask_g: np.ndarray | Sequence[bool] | None = None,
        feature_types_g: np.ndarray | Sequence[str] | None = None,
        feature_sets: Mapping[str, Sequence[str]] | None = None,
        guide_mask_g: np.ndarray | Sequence[bool] | None = None,
        n_batch: int = 1,
        n_obs: int | None = None,
        accumulator_dtype: Literal["float32", "float64"] = "float64",
    ) -> None:
        super().__init__()
        if accumulator_dtype not in _ACCUMULATOR_DTYPES:
            raise ValueError(f"accumulator_dtype must be 'float32' or 'float64', got {accumulator_dtype!r}")
        self.var_names_g = np.asarray(var_names_g)
        n_vars = len(self.var_names_g)
        self.n_vars = n_vars
        self.n_batch = n_batch
        self.n_obs = n_obs
        self.accumulator_dtype = accumulator_dtype
        dtype = getattr(torch, accumulator_dtype)

        is_gene = np.ones(n_vars, dtype=bool) if gene_mask_g is None else np.asarray(gene_mask_g, dtype=bool)
        is_guide = np.zeros(n_vars, dtype=bool) if guide_mask_g is None else np.asarray(guide_mask_g, dtype=bool)
        for name, mask in (("gene_mask_g", is_gene), ("guide_mask_g", is_guide)):
            if mask.shape != (n_vars,):
                raise ValueError(f"{name} must have one entry per feature ({n_vars}), got shape {mask.shape}.")
        if (is_gene & is_guide).any():
            raise ValueError("A feature can not be both a gene and a guide.")
        types = (
            np.full(n_vars, "other", dtype=object) if feature_types_g is None else np.asarray(feature_types_g, object)
        )
        if types.shape != (n_vars,):
            raise ValueError(f"feature_types_g must have one entry per feature ({n_vars}), got shape {types.shape}.")
        # the groups of the features: 0 the genes, then one for each type of the other features
        self.group_names: list[str] = [str(t) for t in pd.unique(types[~is_gene])]
        group_g = np.zeros(n_vars, dtype=np.int64)
        for k, name in enumerate(self.group_names, start=1):
            group_g[~is_gene & (types.astype(str) == name)] = k
        suffixes = [feature_type_suffix(name) for name in self.group_names]
        if len(set(suffixes)) != len(suffixes) or "" in suffixes:
            raise ValueError(f"The feature types {self.group_names} do not give distinct suffixes {suffixes}.")
        self.group_suffixes = suffixes

        name_index = pd.Index(self.var_names_g.astype(str))
        self.set_names = list(feature_sets or {})
        set_member_gs = np.zeros((n_vars, len(self.set_names)), dtype=bool)
        for s, name in enumerate(self.set_names):
            assert feature_sets is not None
            positions = name_index.get_indexer(pd.Index(np.asarray(feature_sets[name]).astype(str)))
            if (positions < 0).any():
                raise ValueError(f"The feature set {name!r} has names that are not features.")
            if not is_gene[positions].all():
                raise ValueError(f"The feature set {name!r} has features that are not genes.")
            set_member_gs[positions, s] = True

        self.guide_names = self.var_names_g[is_guide]
        guide_index_g = np.full(n_vars, -1, dtype=np.int64)
        guide_index_g[is_guide] = np.arange(int(is_guide.sum()))

        # the features' groups, sets and guide indices: buffers, so that they are on the device of the counts
        self._group_g_np, self._set_member_gs_np, self._guide_index_g_np = group_g, set_member_gs, guide_index_g
        self.group_g: torch.Tensor
        self.set_member_gs: torch.Tensor
        self.guide_index_g: torch.Tensor
        self.register_buffer("group_g", torch.empty(n_vars, dtype=torch.int64))
        self.register_buffer("set_member_gs", torch.empty((n_vars, len(self.set_names)), dtype=torch.bool))
        self.register_buffer("guide_index_g", torch.empty(n_vars, dtype=torch.int64))

        # the per-feature sums
        self.total_count_g: torch.Tensor
        self.n_cells_nonzero_bg: torch.Tensor
        self.n_cells_b: torch.Tensor
        self.register_buffer("total_count_g", torch.empty(n_vars, dtype=dtype))
        self.register_buffer("n_cells_nonzero_bg", torch.empty((n_batch, n_vars), dtype=torch.int64))
        self.register_buffer("n_cells_b", torch.empty(n_batch, dtype=torch.int64))
        self.format_check = SparseFormatCheck(type(self).__name__)

        # the per-cell metrics of the batches read so far (positions, metrics), and of all the cells once the epoch ends
        self._cell_chunks: list[tuple[np.ndarray, dict[str, np.ndarray]]] = []
        self.cell_metrics: dict[str, np.ndarray] | None = None

        self._dummy_param = torch.nn.Parameter(torch.empty(()))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        device = self.total_count_g.device
        self.group_g = torch.as_tensor(self._group_g_np, device=device)
        self.set_member_gs = torch.as_tensor(self._set_member_gs_np, device=device)
        self.guide_index_g = torch.as_tensor(self._guide_index_g_np, device=device)
        self.total_count_g.zero_()
        self.n_cells_nonzero_bg.zero_()
        self.n_cells_b.zero_()
        self.format_check.reset()
        self._cell_chunks = []
        self.cell_metrics = None
        self._dummy_param.data.zero_()

    @property
    def n_guides(self) -> int:
        return len(self.guide_names)

    # ---- the pass ----

    def forward(
        self,
        x_ng: torch.Tensor,
        var_names_g: np.ndarray,
        batch_index_n: torch.Tensor | None = None,
        row_indices_n: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """
        Args:
            x_ng: The raw counts, dense or sparse (CSR or COO, in canonical format).
            var_names_g: The names of the features of ``x_ng``.
            batch_index_n: The batch of each cell, if ``n_batch > 1``.
            row_indices_n: The position of each cell among the ``n_obs`` cells, for the per-cell metrics.

        Returns:
            An empty dictionary.
        """
        assert_columns_and_array_lengths_equal("x_ng", x_ng, "var_names_g", var_names_g)
        assert_arrays_equal("var_names_g", var_names_g, "var_names_g", self.var_names_g)
        n_cells = x_ng.shape[0]
        if n_cells == 0:
            return {}
        if self.n_batch > 1 and batch_index_n is None:
            raise ValueError("batch_index_n is required when n_batch > 1.")
        if x_ng.layout in (torch.sparse_csr, torch.sparse_coo):
            row, col, values = sparse_rows_cols_values(x_ng)
            self.format_check.update(row, col)
            # stored zeros are not detections (checked first: filtering copies every entry, and there are rarely any)
            if (values == 0).any():
                detected = values != 0
                row, col, values = row[detected], col[detected], values[detected]
        else:
            row, col = torch.nonzero(x_ng, as_tuple=True)
            values = x_ng[row, col]
        values = values.to(self.total_count_g.dtype)

        # (the sums are added in place, and the column indices are used as they are, int32 or int64: no copies)
        if self.n_batch == 1 or batch_index_n is None:
            batch_n = torch.zeros(n_cells, dtype=torch.long, device=row.device)
            key = col
        else:
            batch_n = batch_index_n.reshape(-1).long()
            key = batch_n[row] * self.n_vars + col  # the entry's index in the flattened (batch, feature) counts
        self.total_count_g.index_add_(0, col, values)
        ones = torch.ones(1, dtype=self.n_cells_nonzero_bg.dtype, device=key.device).expand(len(key))
        self.n_cells_nonzero_bg.view(-1).index_add_(0, key, ones)
        self.n_cells_b.index_add_(0, batch_n, torch.ones_like(batch_n))

        if self.n_obs is not None and row_indices_n is not None:
            metrics = self._cell_metrics(n_cells, row, col.long(), values)
            positions = np.asarray(row_indices_n.detach().cpu().numpy(), dtype=np.int64).reshape(-1)
            self._cell_chunks.append((positions, {k: v.detach().cpu().numpy() for k, v in metrics.items()}))
        return {}

    def _cell_metrics(
        self, n_cells: int, row: torch.Tensor, col: torch.Tensor, values: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """The per-cell metrics of a batch of ``n_cells`` cells, from its detected entries."""
        dtype, device = values.dtype, values.device
        n_groups = 1 + len(self.group_names)
        group = self.group_g[col]
        flat = row * n_groups + group
        totals_nk = torch.zeros(n_cells * n_groups, dtype=dtype, device=device).index_add_(0, flat, values)
        totals_nk = totals_nk.view(n_cells, n_groups)
        detected_nk = torch.zeros(n_cells * n_groups, dtype=torch.long, device=device)
        detected_nk = detected_nk.index_add_(0, flat, torch.ones_like(flat)).view(n_cells, n_groups)

        metrics: dict[str, torch.Tensor] = {"total_count": totals_nk[:, 0], "n_features_nonzero": detected_nk[:, 0]}
        for k, suffix in enumerate(self.group_suffixes, start=1):
            metrics[f"total_count_{suffix}"] = totals_nk[:, k]
            metrics[f"n_features_nonzero_{suffix}"] = detected_nk[:, k]

        is_gene = group == 0
        gene_row, gene_col, gene_values = row[is_gene], col[is_gene], values[is_gene]
        total_n = totals_nk[:, 0]
        if self.set_names:
            member_es = self.set_member_gs[gene_col].to(dtype)
            set_totals_ns = torch.zeros(n_cells, len(self.set_names), dtype=dtype, device=device)
            set_totals_ns.index_add_(0, gene_row, gene_values.unsqueeze(1) * member_es)
            for s, name in enumerate(self.set_names):
                metrics[f"frac_count_{name}"] = set_totals_ns[:, s] / total_n
        largest_n = torch.zeros(n_cells, dtype=dtype, device=device)
        largest_n = largest_n.scatter_reduce(0, gene_row, gene_values, "amax", include_self=True)
        metrics["max_feature_frac"] = largest_n / total_n
        metrics["entropy"] = self._chao_shen_entropy(n_cells, gene_row, gene_values, total_n)

        if self.n_guides:
            guide = self.guide_index_g[col]
            is_guide = guide >= 0
            metrics.update(self._top_guides(n_cells, row[is_guide], values[is_guide], guide[is_guide]))
        return metrics

    @staticmethod
    def _chao_shen_entropy(
        n_cells: int, row: torch.Tensor, values: torch.Tensor, total_n: torch.Tensor
    ) -> torch.Tensor:
        """The Chao-Shen estimate of the entropy of each cell's counts ``values`` (its detected entries, in the rows
        ``row``), whose totals are ``total_n`` (see the class)."""
        dtype, device = values.dtype, values.device
        singletons_n = torch.zeros(n_cells, dtype=dtype, device=device).index_add_(0, row, (values == 1).to(dtype))
        # every count a singleton: one is taken as not, so that the coverage is not 0
        singletons_n = torch.where(singletons_n >= total_n, total_n - 1, singletons_n)
        coverage_n = 1 - singletons_n / total_n
        total_e = total_n[row]
        p_e = (coverage_n[row] * values / total_e).clamp(max=1)
        # the probability that the gene is seen in T draws: 1 - (1 - p) ** T, computed accurately for small p
        seen_e = -torch.expm1(total_e * torch.log1p(-p_e))
        terms_e = -p_e * torch.log(p_e) / seen_e
        entropy_n = torch.zeros(n_cells, dtype=dtype, device=device).index_add_(0, row, terms_e)
        return torch.where(total_n > 0, entropy_n, torch.full_like(entropy_n, float("nan")))

    def _top_guides(
        self, n_cells: int, row: torch.Tensor, values: torch.Tensor, guide: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """The guide with the most counts in each cell, from the detected guide entries."""
        dtype, device = values.dtype, values.device
        top_n = torch.zeros(n_cells, dtype=dtype, device=device).scatter_reduce(
            0, row, values, "amax", include_self=True
        )
        at_top = values == top_n[row]
        none = float(self.n_guides)
        guide_f = guide.to(dtype)
        top_guide_n = torch.full((n_cells,), none, dtype=dtype, device=device).scatter_reduce(
            0, row[at_top], guide_f[at_top], "amin", include_self=True
        )
        others = torch.where(guide_f == top_guide_n[row], torch.zeros_like(values), values)
        second_n = torch.zeros(n_cells, dtype=dtype, device=device).scatter_reduce(
            0, row, others, "amax", include_self=True
        )
        guide_total_n = torch.zeros(n_cells, dtype=dtype, device=device).index_add_(0, row, values)
        return {
            "top_guide": torch.where(top_guide_n >= none, -1, top_guide_n.long()),
            "top_guide_count": top_n,
            "top_guide_frac": top_n / guide_total_n,
            "second_guide_count": second_n,
        }

    def on_train_start(self, trainer: pl.Trainer) -> None:
        if trainer.world_size > 1:
            if not isinstance(trainer.strategy, DDPStrategy):
                raise ValueError("QCMetrics requires the DDP strategy.")
            if trainer.strategy._ddp_kwargs.get("broadcast_buffers") is not False:
                raise ValueError("QCMetrics requires broadcast_buffers=False.")

    def on_train_epoch_end(self, trainer: pl.Trainer) -> None:
        self.format_check.raise_if_failed()
        if trainer.world_size > 1:
            for name in ("total_count_g", "n_cells_nonzero_bg", "n_cells_b"):
                tensor = getattr(self, name).clone()
                dist.all_reduce(tensor)
                setattr(self, name, tensor)
        if self.n_obs is not None:
            self._finish_cell_metrics(trainer.world_size)
        trainer.should_stop = True

    def _finish_cell_metrics(self, world_size: int) -> None:
        """Put the per-cell metrics of the batches (of all the processes) in :attr:`cell_metrics`, in cell order."""
        chunks = self._cell_chunks
        self._cell_chunks = []
        if world_size > 1:
            gathered: list[Any] = [None] * world_size
            dist.all_gather_object(gathered, chunks)
            chunks = [chunk for part in gathered for chunk in part]
        if not chunks:
            return
        assert self.n_obs is not None
        dtypes = self.cell_metric_dtypes()
        outputs = {name: np.zeros(self.n_obs, dtype=dtype) for name, dtype in dtypes.items()}
        seen = np.zeros(self.n_obs, dtype=bool)
        for positions, metrics in chunks:
            if seen[positions].any() or len(np.unique(positions)) != len(positions):
                raise RuntimeError("QCMetrics read some cells more than once: their per-cell metrics are ambiguous.")
            seen[positions] = True
            for name, array in outputs.items():
                array[positions] = metrics[name]
        if not seen.all():
            raise RuntimeError(
                f"QCMetrics read {int(seen.sum())} of the {self.n_obs} cells: the per-cell metrics need all of them."
            )
        self.cell_metrics = outputs

    # ---- the metrics ----

    def cell_metric_dtypes(self) -> dict[str, np.dtype]:
        """The per-cell metrics, in order, with the dtypes of :attr:`cell_metrics`."""
        count_dtype = np.dtype(np.uint16 if self.n_vars <= np.iinfo(np.uint16).max else np.uint32)
        f32 = np.dtype(np.float32)
        dtypes: dict[str, np.dtype] = {"total_count": f32, "n_features_nonzero": count_dtype}
        for suffix in self.group_suffixes:
            dtypes[f"total_count_{suffix}"] = f32
            dtypes[f"n_features_nonzero_{suffix}"] = count_dtype
        dtypes.update({f"frac_count_{name}": f32 for name in self.set_names})
        dtypes.update({"max_feature_frac": f32, "entropy": f32})
        if self.n_guides:
            guide_dtype = np.dtype(np.int16 if self.n_guides <= np.iinfo(np.int16).max else np.int32)
            dtypes.update(
                {"top_guide": guide_dtype, "top_guide_count": f32, "top_guide_frac": f32, "second_guide_count": f32}
            )
        return dtypes

    @property
    def n_cells(self) -> int:
        """The number of cells read."""
        return int(self.n_cells_b.sum().item())

    def feature_metrics(self) -> pd.DataFrame:
        """
        The per-feature metrics, indexed by the feature names: ``total_count``, ``mean_count_per_cell``,
        ``n_cells_nonzero`` (the number of cells in which the feature is detected) and ``frac_cells_nonzero``.
        """
        n_cells = self.n_cells
        total = self.total_count_g.detach().cpu().numpy().astype(np.float64)
        nonzero = self.n_cells_nonzero_bg.sum(0).detach().cpu().numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            return pd.DataFrame(
                {
                    "total_count": total,
                    "mean_count_per_cell": total / n_cells if n_cells else np.full_like(total, np.nan),
                    "n_cells_nonzero": nonzero.astype(np.int64),
                    "frac_cells_nonzero": nonzero / n_cells if n_cells else np.full(len(total), np.nan),
                },
                index=pd.Index(self.var_names_g, name=None),
            )

    def n_batches_nonzero(self) -> np.ndarray:
        """The number of batches in which each feature is detected (in at least one cell)."""
        return (self.n_cells_nonzero_bg > 0).sum(0).detach().cpu().numpy().astype(np.int64)
