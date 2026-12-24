# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

"""
The passes of :func:`~cellarium.ml.api.tools.perturb_seek`, for families of tests that share one BH: each family's
rows of guides (``row_k``) tested against its reference guides' cells, gene chunk by gene chunk. Each step writes a
file and is skipped if its file is there, so an interrupted run resumes.

Layout of a family's directory:

* ``fit/chunk_<c>.parquet``: the null fit of the chunk's genes on the reference cells (per gene: ``β``, ``θ``).
* ``tier1/chunk_<c>.parquet``: every (row, gene) pair of the chunk, row by row, with ``log10_p_tier1``. Its footer
  holds the QC-passing pairs of each row (``n_pass_qc_r``), for BH.
* ``tier2/chunk_<c>.parquet``: the pairs routed to tier 2, by their position in the tier-1 file (``pair``), with
  ``log10_p_is`` and ``is_rse``.
"""

import json
import math
import os
import zlib
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from cellarium.ml import CellariumModule
from cellarium.ml.api._data_transforms import _fit, accumulator_budget
from cellarium.ml.api._datamodule_context import CellValuesField
from cellarium.ml.api.cellariumdata import CellariumData
from cellarium.ml.api.utils import release_unused_memory, resolve_device
from cellarium.ml.models import NegativeBinomialRegression, PerturbSeekResidualGather, PerturbSeekSums
from cellarium.ml.models.negative_binomial_regression import DONE
from cellarium.ml.transforms import Densify, Filter
from cellarium.ml.utilities import perturb_seek as ps

# bytes per (tested row, stratum, gene) of the tier-1 arithmetic (the pool sums and moments, float32)
_TIER1_BYTES = 64
# bytes of a batch of tier 2 per entry of its ESP table (the table and its two reordered copies, float32), per pool
# cell of a block (the blocks, and the saddlepoint's temporaries), and per draw of a block (its sum, position and
# weight, and the temporaries of a step); measured on CUDA: 8, 23 and 44
_TIER2_TABLE_BYTES, _TIER2_POOL_BYTES, _TIER2_DRAW_BYTES = 12, 32, 48


class Design(TypedDict):
    """The arguments of the models that say what the design is."""

    n_batch: int
    n_log_covariates: int
    n_covariates: int


@dataclass(frozen=True)
class Settings:
    """What every family of tests of a run shares."""

    batch_labels: tuple[str, ...]
    log_covariates: tuple[str, ...]
    covariates: tuple[str, ...]
    qc_rule: str
    min_nonzero: int
    fdr: float
    fold_change_se: bool
    tier2_floor: float
    tier2_samples: int
    seed: int
    accelerator: Any

    @property
    def design(self) -> Design:
        """The arguments of the models that say what the design is."""
        return {
            "n_batch": len(self.batch_labels),
            "n_log_covariates": len(self.log_covariates),
            "n_covariates": len(self.covariates),
        }

    @property
    def coefficient_names(self) -> list[str]:
        """The names of the columns of ``β``: one intercept per batch, then the covariates."""
        return [
            *(f"beta_batch_{b}" for b in self.batch_labels),
            *(f"beta_log_{c}" for c in self.log_covariates),
            *(f"beta_{c}" for c in self.covariates),
        ]

    @property
    def device(self) -> torch.device:
        return resolve_device(self.accelerator)

    @property
    def fit_accelerator(self) -> Any:
        """The fit runs in float64, which MPS does not have: there it runs on the CPU."""
        return "cpu" if self.device.type == "mps" else self.accelerator


@dataclass
class Cells:
    """
    Cells to make a pass over, and their values: each one's guide (``guide_n``, a code in ``[0, K]``, ``K`` for no
    tested guide), batch and covariates, in the order of the cells of ``data``.
    """

    data: CellariumData
    guide_n: np.ndarray
    batch_n: np.ndarray
    log_covariates_nc: np.ndarray
    covariates_nc: np.ndarray

    def take(self, positions: np.ndarray, data: CellariumData) -> "Cells":
        """The values of the cells at ``positions``, which are the cells of ``data``."""
        return Cells(
            data,
            self.guide_n[positions],
            self.batch_n[positions],
            self.log_covariates_nc[positions],
            self.covariates_nc[positions],
        )

    def fields(self, **values: np.ndarray) -> dict[str, Any]:
        """The batch fields of the cells' values, and of ``values`` (one per cell each)."""
        arrays = {
            "group_index_n": self.guide_n,
            "batch_index_n": self.batch_n,
            "log_covariates_nc": self.log_covariates_nc,
            "covariates_nc": self.covariates_nc,
        } | values
        return {name: CellValuesField((name,), array) for name, array in arrays.items()}

    def rows(self, row_k: np.ndarray, n_rows: int, n_batch: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        The cells of each row of ``row_k`` (a row, or -1, for each guide), by batch and then by their order: each cell's
        rank in its row (-1 if none), the cells of each (row, batch), and the cells in the order of their rows and
        ranks.
        """
        row_n = np.append(row_k, -1)[self.guide_n]
        inside = np.flatnonzero(row_n >= 0)
        order = inside[np.lexsort((self.batch_n[inside], row_n[inside]))]  # stable: by row, batch, then position
        n_rh = np.bincount(row_n[inside] * n_batch + self.batch_n[inside], minlength=n_rows * n_batch)
        n_rh = n_rh.reshape(n_rows, n_batch)
        n_r = n_rh.sum(1)
        rank_n = np.full(len(row_n), -1, dtype=np.int64)
        rank_n[order] = np.arange(len(order)) - (np.cumsum(n_r) - n_r)[row_n[order]]
        return rank_n, n_rh, order


@dataclass
class Family:
    """
    A family of tests: the rows ``row_k`` of the guides of ``cells``, each tested against the cells of the reference
    guides (``reference_k``) among ``reference`` (the NT cells), on which the null model is also fit. The reference of
    a gene leaves out the guides ``excluded`` for it (guide code to genes).
    """

    path: Path
    cells: Cells
    reference: Cells
    row_k: np.ndarray
    row_names: np.ndarray
    row_target: np.ndarray
    reference_k: np.ndarray
    nt_index_k: np.ndarray
    excluded: dict[int, set[str]]
    fits: pd.DataFrame | None = None
    n_rows: int = field(init=False)

    def __post_init__(self) -> None:
        self.n_rows = len(self.row_names)

    def file(self, kind: str, chunk: int) -> Path:
        return self.path / kind / f"chunk_{chunk}.parquet"

    def n_pass_qc_r(self, chunk: int) -> np.ndarray:
        """The QC-passing pairs of each row in a chunk (kept in the tier-1 file's footer)."""
        return np.array(json.loads(pq.read_metadata(self.file("tier1", chunk)).metadata[b"n_pass_qc_r"]))

    def exclusion(self, genes: np.ndarray) -> np.ndarray:
        """``(K_nt, G)``: which NT guides are left out of the fit and the reference of each gene."""
        nt_k = np.flatnonzero(self.nt_index_k[:-1] >= 0)
        excluded = np.zeros((len(nt_k), len(genes)), dtype=bool)
        excluded[~self.reference_k[nt_k]] = True
        for k, names in self.excluded.items():
            excluded[self.nt_index_k[k]] |= np.isin(genes, list(names))
        return excluded


def run_families(families: list[Family], settings: Settings, chunks: list[np.ndarray]) -> None:
    """Tier 1 of every chunk of the families, then their BH on tier 1 (one), then tier 2 of the pairs it routes."""
    for family in families:
        for c, genes in enumerate(chunks):
            if not family.file("tier1", c).exists():
                _tier1(family, settings, c, genes)
    log10_cutoff = cutoff(families, settings, len(chunks), final=False)
    for family in families:
        for c, genes in enumerate(chunks):
            if not family.file("tier2", c).exists():
                _tier2(family, settings, c, genes, log10_cutoff)


def cutoff(families: list[Family], settings: Settings, n_chunks: int, final: bool) -> float:
    """
    The BH cutoff (``log10 p``) of all the pairs of the families, on tier-1 p-values, or on the final ones. Only the
    pairs that may be below it are read: tier 1 at most ``fdr``, and routed pairs, whose tier-1 p is at most the
    routing bound.
    """
    bound = settings.fdr if not final else max(2 * settings.fdr, settings.tier2_floor, 0.05)
    filters = [("pass_qc", "=", True), ("log10_p_tier1", "<=", math.log10(bound))]
    column = "log10_p_value" if final else "log10_p_tier1"
    log10_p = [
        read_pairs(family.path, c, [column], filters, final=final)[column].to_numpy()
        for family in families
        for c in range(n_chunks)
    ]
    n_pass_qc = sum(int(family.n_pass_qc_r(c).sum()) for family in families for c in range(n_chunks))
    return ps.bh_cutoff(np.concatenate(log10_p), n_pass_qc, settings.fdr)


def read_pairs(
    path: Path, chunk: int, columns: list[str] | None = None, filters: Any = None, final: bool = True
) -> pd.DataFrame:
    """
    The pairs of a chunk of the family at ``path``, with the ``columns`` of the tier-1 file (all by default) and, if
    ``final``, ``log10_p_is``, ``is_rse``, the final ``log10_p_value`` (tier 2's where it has one, else tier 1's)
    and its ``tier``. ``filters`` (in the form of :func:`pyarrow.parquet.read_table`) apply to the tier-1 columns.
    ``"row"`` is the pair's row of the family. ``columns`` may name these derived columns too.
    """
    file = path / "tier1" / f"chunk_{chunk}.parquet"
    tier1 = pq.read_table(file)
    n_genes = int(pq.read_metadata(file).metadata[b"n_genes"])
    tier1 = tier1.append_column("pair", pa.array(np.arange(tier1.num_rows, dtype=np.int64)))
    if filters is not None:
        tier1 = tier1.filter(pq.filters_to_expression(filters))
    wanted = [name for name in (columns or tier1.column_names) if name in tier1.column_names]
    frame = tier1.select(list(dict.fromkeys([*wanted, "pair", "log10_p_tier1"]))).to_pandas()
    frame["row"] = frame["pair"] // max(n_genes, 1)
    if final:
        tier2 = pq.read_table(path / "tier2" / f"chunk_{chunk}.parquet").to_pandas().set_index("pair")
        frame = frame.join(tier2, on="pair")
        use_is = frame["log10_p_is"].notna().to_numpy()
        frame["log10_p_value"] = np.where(use_is, frame["log10_p_is"], frame["log10_p_tier1"])
        frame["tier"] = np.where(use_is, 2, 1).astype(np.int8)
    keep = [*(columns or wanted), *(["log10_p_is", "is_rse", "log10_p_value", "tier"] if final else [])]
    return frame[list(dict.fromkeys(keep))]


# ---- tier 1 ----


def _tier1(family: Family, settings: Settings, chunk: int, genes: np.ndarray) -> None:
    """Fit the chunk's genes on the reference cells, sum over the tested cells, and test every pair of the chunk."""
    fit_frame = _fit_frame(family, settings, chunk, genes)
    excluded = family.exclusion(genes)
    nt_k = np.flatnonzero(family.nt_index_k[:-1] >= 0)
    # reference rows: 0 for the reference guides with nothing excluded in this chunk, one row each for the others
    own_row = [k for i, k in enumerate(nt_k) if family.reference_k[k] and excluded[i].any()]
    reference_row_k = np.where(family.reference_k, 0, -1)
    reference_row_k[own_row] = np.arange(1, len(own_row) + 1)
    include_rg = np.ones((1 + len(own_row), len(genes)), dtype=bool)
    include_rg[1:] = ~excluded[family.nt_index_k[own_row]]

    sums = _pass(
        family.cells,
        genes,
        PerturbSeekSums(
            genes,
            family.row_k,
            reference_row_k,
            _fit_model(fit_frame, settings),
            fold_change_se=settings.fold_change_se,
            **settings.design,
        ),
        settings.accelerator,
    )
    assert isinstance(sums, PerturbSeekSums)
    device = settings.device
    sums.to(device)
    include = torch.as_tensor(include_rg, device=device, dtype=sums.reference_sums_srhg.dtype)
    ref_sums_hg = [torch.einsum("rg,rhg->hg", include, s) for s in sums.reference_sums_srhg]
    ref_n_hg = torch.einsum("rg,rh->hg", include, sums.reference_n_rh)
    ref_n_g, ref_nnz_g = ref_n_hg.sum(0), (include * sums.reference_nonzero_rg).sum(0)
    tested = sums.tested_sums

    path = family.file("tier1", chunk)
    path.parent.mkdir(parents=True, exist_ok=True)
    n_genes, n_batch = len(genes), settings.design["n_batch"]
    step = max(1, int(accumulator_budget(settings.accelerator) // (_TIER1_BYTES * n_batch * n_genes)))
    n_pass_qc_r = np.zeros(family.n_rows, dtype=np.int64)
    with _ParquetFile(path) as writer:
        for start in range(0, family.n_rows, step):
            rows = slice(start, min(start + step, family.n_rows))
            n_kh = sums.tested_n_rh[rows]
            n_k1 = n_kh.sum(1, keepdim=True)
            T, skew = ps.tier1_statistics(
                n_kh, (tested["a"][rows], tested["a2"][rows], tested["a3"][rows]), ref_n_hg, ref_sums_hg
            )
            pass_qc = ps.pass_qc(
                settings.qc_rule, settings.min_nonzero, n_k1, tested["nonzero"][rows], ref_n_g, ref_nnz_g
            )
            qc = (pass_qc & T.isfinite()).cpu().numpy()
            T_np, skew_np = T.double().cpu().numpy(), skew.double().cpu().numpy()
            log10_p = np.full(T_np.shape, np.nan)
            log10_p[qc] = ps.skew_normal_log10_p(T_np[qc], skew_np[qc])[0]
            se_names = ("y2", "y_mu", "mu2") if settings.fold_change_se else ()
            fc, se = ps.fold_change(tested["y"][rows], tested["mu"][rows], *(tested[n][rows] for n in se_names))
            n_pass_qc_r[rows] = qc.sum(1)
            names = family.row_names[rows]
            columns = {
                "grna_id": pd.Categorical(np.repeat(names, n_genes), categories=family.row_names),
                "response_id": pd.Categorical(np.tile(genes, len(names)), categories=genes),
                "n_trt": np.repeat(n_k1.cpu().numpy().ravel(), n_genes).astype(np.int32),
                "n_nonzero_trt": tested["nonzero"][rows].cpu().numpy().ravel().astype(np.int32),
                "n_nonzero_cntrl": np.tile(ref_nnz_g.cpu().numpy(), len(names)).astype(np.int32),
                "pass_qc": qc.ravel(),
                "T": T_np.ravel().astype(np.float32),
                "skew": skew_np.ravel().astype(np.float32),
                "log10_p_tier1": log10_p.ravel(),
                "log_2_fold_change": fc.log2().cpu().numpy().ravel().astype(np.float32),
                "on_target": (family.row_target[rows, None] == genes[None, :]).ravel(),
            }
            if se is not None:
                columns["se_fold_change"] = se.cpu().numpy().ravel().astype(np.float32)
            writer.write(pd.DataFrame(columns))
        writer.metadata = {"n_pass_qc_r": json.dumps(n_pass_qc_r.tolist()), "n_genes": str(n_genes)}
    del sums
    release_unused_memory()


# ---- the fit ----


def _fit_frame(family: Family, settings: Settings, chunk: int, genes: np.ndarray) -> pd.DataFrame:
    """The null fit of the chunk's genes: the family's saved fit, or one made now on the reference cells (and saved)."""
    if family.fits is not None:
        return family.fits.loc[genes]
    path = family.file("fit", chunk)
    if not path.exists():
        model = NegativeBinomialRegression(genes, exclude_kg=family.exclusion(genes), **settings.design)
        reference = family.reference
        model = _pass(
            reference, genes, model, settings.fit_accelerator, group_index_n=family.nt_index_k[reference.guide_n]
        )
        assert isinstance(model, NegativeBinomialRegression)
        columns = {
            "response_id": genes,
            **dict(zip(settings.coefficient_names, model.beta_gd.cpu().numpy().T)),
            "theta": model.theta_g.cpu().numpy(),
            "converged": model.converged_g.cpu().numpy() & model.theta_converged_g.cpu().numpy(),
            "n_nonzero_cntrl": model.n_nonzero_g.cpu().numpy().astype(np.int64),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with _ParquetFile(path) as writer:
            writer.write(pd.DataFrame(columns))
    return pq.read_table(path).to_pandas().set_index("response_id")


def _fit_model(frame: pd.DataFrame, settings: Settings) -> NegativeBinomialRegression:
    """A finished :class:`NegativeBinomialRegression` of the genes of a fit's ``frame`` (see :func:`_fit_frame`)."""
    model = NegativeBinomialRegression(frame.index.to_numpy(), **settings.design)
    model.beta_gd.copy_(torch.as_tensor(frame[settings.coefficient_names].to_numpy(np.float64)))
    model.theta_g.copy_(torch.as_tensor(frame["theta"].to_numpy(np.float64)))
    model.phase.fill_(DONE)
    return model


# ---- tier 2 ----


def _tier2(family: Family, settings: Settings, chunk: int, genes: np.ndarray, log10_cutoff: float) -> None:
    """Tier 2 of the chunk's routed pairs: gather their cells' residuals, then tilted importance sampling."""
    tier1 = pq.read_table(family.file("tier1", chunk), columns=["pass_qc", "skew", "log10_p_tier1"]).to_pandas()
    n_genes = len(genes)
    row_q, gene_q = np.divmod(np.arange(len(tier1)), n_genes)
    routed = tier1["pass_qc"].to_numpy() & ps.route_to_tier2(
        tier1["log10_p_tier1"].to_numpy(), tier1["skew"].to_numpy(), log10_cutoff, settings.tier2_floor
    )
    pairs = np.flatnonzero(routed)
    log10_p, rse = np.full(len(pairs), np.nan), np.full(len(pairs), np.nan)
    if len(pairs):
        fit_frame = _fit_frame(family, settings, chunk, genes)
        excluded = family.exclusion(genes)
        seed = settings.seed + zlib.crc32(f"{family.path.name}/{chunk}".encode())
        generator = torch.Generator(device=settings.device).manual_seed(seed)
        for group in _pair_groups(family, settings, row_q[pairs], gene_q[pairs]):
            group_pairs = pairs[group]
            log10_p[group], rse[group] = _tier2_group(
                family, settings, genes[gene_q[group_pairs]], row_q[group_pairs], fit_frame, excluded, genes, generator
            )
    path = family.file("tier2", chunk)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _ParquetFile(path) as writer:
        writer.write(pd.DataFrame({"pair": pairs, "log10_p_is": log10_p, "is_rse": rse}))


def _pair_groups(family: Family, settings: Settings, row_p: np.ndarray, gene_p: np.ndarray) -> Iterator[np.ndarray]:
    """
    The routed pairs in groups whose gathered residuals fit in memory: the guide cells of each pair and the reference
    cells of each gene. A group is a range of genes, so that each gene's reference is gathered once.
    """
    n_cells_r = np.bincount(np.append(family.row_k, -1)[family.cells.guide_n] + 1, minlength=family.n_rows + 1)[1:]
    n_reference = int(np.append(family.reference_k, False)[family.reference.guide_n].sum())
    order = np.argsort(gene_p, kind="stable")
    new_gene = np.r_[True, gene_p[order][1:] != gene_p[order][:-1]]
    floats = n_cells_r[row_p[order]] + new_gene * n_reference
    budget = accumulator_budget(settings.accelerator) / 4 / 4  # float32 residuals, with room for the tier-2 inputs
    start = 0
    while start < len(order):
        stop = start + max(1, int(np.searchsorted(np.cumsum(floats[start:]), budget, side="right")))
        while stop < len(order) and not new_gene[stop]:  # a gene's pairs stay together
            stop += 1
        yield order[start:stop]
        start = stop


def _tier2_group(
    family: Family,
    settings: Settings,
    gene_names_p: np.ndarray,
    row_p: np.ndarray,
    fit_frame: pd.DataFrame,
    excluded_kg: np.ndarray,
    chunk_genes: np.ndarray,
    generator: torch.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """``log10 p`` and its relative error for a group of routed pairs (row, gene), from two gathers."""
    n_batch, device = settings.design["n_batch"], settings.device
    genes, gene_p = np.unique(gene_names_p, return_inverse=True)
    fit = fit_frame.loc[genes]

    # the guide cells of each pair: one block per pair, with the rows' cells by batch
    rows, gather_row_p = np.unique(row_p, return_inverse=True)
    by_row = np.argsort(gather_row_p, kind="stable")
    gather_row_r = np.full(family.n_rows + 1, -1)  # (the last entry for the guides with no row)
    gather_row_r[rows] = np.arange(len(rows))
    gather_row_k = gather_row_r[family.row_k]
    rank_n, tested_n_rh, _ = family.cells.rows(gather_row_k, len(rows), n_batch)
    tested = _gather(
        family.cells, fit, settings, gather_row_k, tested_n_rh.sum(1), gather_row_p[by_row], gene_p[by_row], rank_n
    )

    # the reference cells of each gene, in one row of their own
    reference_row_k = np.where(family.reference_k, 0, -1)
    rank_n, reference_n_rh, order = family.reference.rows(reference_row_k, 1, n_batch)
    reference = _gather(
        family.reference,
        fit,
        settings,
        reference_row_k,
        reference_n_rh.sum(1),
        np.zeros(len(genes), int),
        np.arange(len(genes)),
        rank_n,
    )

    tested_start_p = np.empty(len(row_p), dtype=np.int64)
    tested_start_p[by_row] = tested.block_offset_j.numpy()
    nt_group_m = family.nt_index_k[family.reference.guide_n[order]]
    excluded_pk = excluded_kg[:, pd.Index(chunk_genes).get_indexer(gene_names_p)].T
    inputs = {
        "tested_s": tested.residuals_s.to(device),
        "tested_start_p": torch.as_tensor(tested_start_p, device=device),
        "tested_n_ph": torch.as_tensor(tested_n_rh[gather_row_p], device=device),
        "reference_s": reference.residuals_s.to(device),
        "reference_start_p": reference.block_offset_j.to(device)[torch.as_tensor(gene_p, device=device)],
        "reference_n_h": torch.as_tensor(reference_n_rh[0], device=device),
        "reference_group_m": torch.as_tensor(nt_group_m, device=device),
    }
    excluded = torch.as_tensor(excluded_pk, device=device) if excluded_pk.any() else None
    log10_p, rse = np.empty(len(row_p)), np.empty(len(row_p))
    for batch in _tier2_batches(tested_n_rh[gather_row_p], reference_n_rh[0], settings):
        p = torch.as_tensor(batch, device=device)
        blocks = ps.pool_blocks(
            inputs["tested_s"],
            inputs["tested_start_p"][p],
            inputs["tested_n_ph"][p],
            inputs["reference_s"],
            inputs["reference_start_p"][p],
            inputs["reference_n_h"],
            inputs["reference_group_m"],
            None if excluded is None else excluded[p],
        )
        result = ps.tier2_log10_p(*blocks, n_pairs=len(batch), n_samples=settings.tier2_samples, generator=generator)
        log10_p[batch], rse[batch] = (r.double().cpu().numpy() for r in result)
    return log10_p, rse


def _tier2_batches(tested_n_ph: np.ndarray, reference_n_h: np.ndarray, settings: Settings) -> Iterator[np.ndarray]:
    """The pairs in batches that fit in memory (blocks padded to the largest pool and guide), similar ones together."""
    blocks_p = (tested_n_ph > 0).sum(1)
    pool_p = np.where(tested_n_ph > 0, tested_n_ph + reference_n_h, 0).max(1)
    n_max_p = tested_n_ph.max(1)
    order = np.lexsort((pool_p, n_max_p))
    # half the free memory, measured again for each batch: the other half is for the allocator's fragmentation
    budget = accumulator_budget(settings.accelerator) / 2
    batch: list[int] = []
    n_blocks = pool = n_max = 0
    for p in order:
        per_cell = (max(n_max, n_max_p[p]) + 1) * _TIER2_TABLE_BYTES + _TIER2_POOL_BYTES
        per_block = (max(pool, pool_p[p]) + 1) * per_cell + settings.tier2_samples * _TIER2_DRAW_BYTES
        grown = (n_blocks + blocks_p[p]) * per_block
        if batch and grown > budget:
            yield np.array(batch)
            budget = accumulator_budget(settings.accelerator) / 2
            batch, n_blocks, pool, n_max = [], 0, 0, 0
        batch.append(p)
        n_blocks, pool, n_max = n_blocks + blocks_p[p], max(pool, pool_p[p]), max(n_max, n_max_p[p])
    if batch:
        yield np.array(batch)


def _gather(
    cells: Cells,
    fit: pd.DataFrame,
    settings: Settings,
    row_k: np.ndarray,
    n_cells_r: np.ndarray,
    block_row_j: np.ndarray,
    block_gene_j: np.ndarray,
    rank_n: np.ndarray,
) -> PerturbSeekResidualGather:
    genes = fit.index.to_numpy()
    model = PerturbSeekResidualGather(
        genes, row_k, n_cells_r, block_row_j, block_gene_j, _fit_model(fit, settings), **settings.design
    )
    gathered = _pass(cells, genes, model, settings.accelerator, rank_n=rank_n)
    assert isinstance(gathered, PerturbSeekResidualGather)
    return gathered.cpu()


# ---- passes and files ----


def _pass(cells: Cells, genes: np.ndarray, model: Any, accelerator: Any, **values: np.ndarray) -> Any:
    """One fit of ``model`` over ``cells``, with the counts of ``genes``; the model, fitted."""
    module = CellariumModule(cpu_transforms=[Filter(filter_list=list(genes))], transforms=[Densify()], model=model)
    trained = _fit(cells.data, module, accelerator, cells.fields(**values), key=None, config={})
    return trained.module.model


class _ParquetFile:
    """A Parquet file written in pieces, which appears at ``path`` only once it is complete (with ``metadata``)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.partial = path.with_name(path.name + ".partial")
        self.writer: pq.ParquetWriter | None = None
        self.metadata: dict[str, str] = {}

    def __enter__(self) -> "_ParquetFile":
        return self

    def write(self, frame: pd.DataFrame) -> None:
        table = pa.Table.from_pandas(frame, preserve_index=False)
        if self.writer is None:
            self.writer = pq.ParquetWriter(self.partial, table.schema)
        self.writer.write_table(table)

    def __exit__(self, kind: Any, *rest: Any) -> None:
        if self.writer is None:
            return
        if kind is None and self.metadata:
            self.writer.add_key_value_metadata(self.metadata)
        self.writer.close()
        if kind is None:
            os.replace(self.partial, self.path)
