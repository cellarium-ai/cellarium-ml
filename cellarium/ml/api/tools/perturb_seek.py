# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from cellarium.ml.api._data_transforms import accumulator_budget
from cellarium.ml.api._datamodule_context import cell_values_field
from cellarium.ml.api._features import feature_mask
from cellarium.ml.api.cellariumdata import CellariumData, CellariumDataView
from cellarium.ml.api.tools._perturb_seek import Cells, Family, Settings, cutoff, read_pairs, run_families
from cellarium.ml.data import DistributedDeltaCellsCollection
from cellarium.ml.utilities import perturb_seek as ps

# the guides' QC flags, as the prototype's: an on-target effect that is not significant while the siblings' is
# strong, and a profile that does not follow the siblings'
_ONTARGET_ALPHA, _SIBLINGS_LOG2FC, _MIN_CONCORDANCE_GENES, _DISCORDANT = 0.01, -0.5, 5, 0.2


def perturb_seek(
    cdata: CellariumData,
    output_dir: str,
    guide_key: str,
    target_key: str,
    non_targeting: Sequence[str],
    gene_key: str | None = None,
    target_to_gene: Callable[[pd.Series], pd.Series] | None = None,
    genes: Any = None,
    batch_key: str | None = None,
    log_covariates: Sequence[str] = ("total_count", "n_features_nonzero"),
    covariates: Sequence[str] = (),
    qc_rule: Literal["invariant", "observed"] = "invariant",
    min_nonzero: int = 7,
    fdr: float = 0.1,
    fold_change_se: bool = False,
    n_folds: int = 3,
    min_exclusion_log2fc: float = 1.0,
    max_rounds: int = 5,
    tier2_floor: float = 1e-2,
    tier2_samples: int = 2000,
    seed: int = 0,
    accelerator: Literal["cpu", "mps", "cuda", "auto"] = "auto",
) -> "PerturbSeekOutput":
    """
    Test the effect of each guide on each gene of a low-MOI perturb-seq screen, as SCEPTRE does, in passes over the
    data.

    The null of each gene is a negative binomial regression on the cells of the non-targeting (NT) guides, with one
    intercept per batch (``batch_key``) and the covariates ``log_covariates`` (logged) and ``covariates``. Each cell's
    score residual ``a = (y - μ) / (1 + μ/θ)`` is summed over a guide's cells, and the sum is compared with its
    permutation distribution: the guide's cells and the NT cells, permuted within each batch. Tier 1 refers the
    standardized sum to the skew-normal with its exact moments. Tier 2 estimates the exact permutation tail by tilted
    importance sampling, for the pairs that need it (decision 14 of the design).

    Before the discovery run, the NT guides are screened: each fold of a rotation is tested against the other folds.
    An NT guide is left out of the reference and fit of a gene only on overwhelming evidence of an effect on it: a BH
    discovery among all the NT pairs of the round, with a fold change of at least ``2 ** min_exclusion_log2fc`` either
    way. The most significant guide of each gene goes first, round after round until a round adds none (at most
    ``max_rounds`` rounds).

    p-values are kept as ``log10 p``, which does not underflow. The results are written to ``output_dir`` step by
    step: a call with the same arguments resumes an interrupted run.

    Args:
        cdata: The cells, QC'd. Low MOI: one guide call per cell.
        output_dir: The directory of the results.
        guide_key: The ``obs`` column (or ``obs_computed`` entry) of each cell's guide: the name of a guide feature
            (see ``guide_feature_type`` of :class:`CellariumData`). Cells with another value, or none, are not used.
        target_key: The ``var`` column of the guide features' targets.
        non_targeting: The values of ``target_key`` of the non-targeting guides.
        gene_key: The ``var`` column of the gene features that the targets name (default: the feature names).
        target_to_gene: A function from the targets (a Series) to the values of ``gene_key`` they name, such as
            ``lambda s: s.str.split("_").str[0]``. A target that names no gene has no on-target values.
        genes: The genes to test (default: every gene feature): a boolean mask over the features, feature names, or
            the name of a boolean column of ``var`` or ``var_computed``.
        batch_key: The categorical ``obs`` column (or ``obs_computed`` entry) of each cell's batch: a covariate of the
            null, and the strata of the permutations. ``None``: one batch.
        log_covariates: ``obs`` columns or ``obs_computed`` entries that enter the null logged (by default the gene
            features' UMI count and detected genes, from :func:`~cellarium.ml.api.preprocessing.calculate_qc_metrics`).
        covariates: ``obs`` columns or ``obs_computed`` entries that enter the null as they are.
        qc_rule: The pairwise QC: ``"invariant"``, the guide and the reference each expect ``min_nonzero`` nonzero
            cells at the pool's fraction (an exact test); ``"observed"``, SCEPTRE's, they each have ``min_nonzero``.
        min_nonzero: See ``qc_rule``.
        fdr: The FDR of the discoveries, and of the NT screen within each NT guide.
        fold_change_se: Whether to also compute the standard error of the fold change (3 more sums per pair).
        n_folds: The folds of the NT screen's rotation.
        min_exclusion_log2fc: The smallest ``|log2 fold change|`` of an NT guide on a gene for which the NT screen
            leaves it out of the gene's reference. Weaker effects stay in: they barely move the reference, and leaving
            out the guides that look extreme by chance would make the reference look less variable than it is.
        max_rounds: The most rounds of the NT screen.
        tier2_floor: The floor of tier 2's routing (decision 14); 0.05 routes every skewed pair with p < 0.05.
        tier2_samples: Tier 2's draws per pair.
        seed: The random seed of the folds and of tier 2.
        accelerator: Where the passes run. The null fit runs on the CPU instead of MPS, which has no float64.

    Returns:
        A :class:`PerturbSeekOutput` of ``output_dir``.

    Raises:
        ValueError: If ``output_dir`` holds a run with other arguments, or an input cannot be used.
    """
    started = time.time()
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    arguments = {
        "guide_key": guide_key,
        "target_key": target_key,
        "non_targeting": [str(value) for value in non_targeting],
        "gene_key": gene_key,
        "batch_key": batch_key,
        "log_covariates": list(log_covariates),
        "covariates": list(covariates),
        "qc_rule": qc_rule,
        "min_nonzero": min_nonzero,
        "fdr": fdr,
        "fold_change_se": fold_change_se,
        "n_folds": n_folds,
        "min_exclusion_log2fc": min_exclusion_log2fc,
        "max_rounds": max_rounds,
        "tier2_floor": tier2_floor,
        "tier2_samples": tier2_samples,
        "seed": seed,
    }
    guides = _guides(cdata, target_key, non_targeting, gene_key, target_to_gene)
    tested = cdata.gene_feature_names if genes is None else cdata.var.index[feature_mask(cdata, genes, "genes")]
    cells, settings = _cells(cdata, guides, arguments, accelerator)
    run = _start(path, arguments, settings, guides, np.asarray(tested.astype(str)), cdata.datamodule.batch_size)
    chunks = [np.asarray(chunk, dtype=object) for chunk in run["chunks"]]

    nt_k = guides["non_targeting"].to_numpy()
    nt_cells = _nt_cells(cdata, cells, nt_k, path)
    print(
        f"perturb_seek: {cdata.n_obs} cells, {len(guides)} guides ({nt_k.sum()} NT), {len(tested)} genes, "
        f"{len(chunks)} chunks"
    )
    excluded, last_round = _nt_screen(
        path, settings, guides, nt_cells, chunks, n_folds, min_exclusion_log2fc, max_rounds
    )

    targeting = np.flatnonzero(~nt_k)
    discovery = Family(
        path / "discovery",
        cells,
        nt_cells,
        _row_of(targeting, len(guides)),
        guides.index.to_numpy()[targeting],
        guides["target_gene"].fillna("").to_numpy()[targeting],
        nt_k,
        _nt_index(nt_k),
        excluded,
    )
    print("perturb_seek: discovery")
    run_families([discovery], settings, chunks)
    discoveries = _write_discoveries(discovery, settings, chunks, path)

    fits = pd.concat([pq.read_table(discovery.file("fit", c)).to_pandas() for c in range(len(chunks))])
    significant = fits["response_id"].map(discoveries["response_id"].astype(str).value_counts())
    fits["n_guides_significant"] = significant.fillna(0).astype(np.int64)
    fits.to_parquet(path / "genes.parquet", index=False)
    excluded_rows = [(guides.index[k], gene) for k, names in excluded.items() for gene in sorted(names)]
    pd.DataFrame(excluded_rows, columns=["grna_id", "response_id"]).to_parquet(path / "nt_exclusions.parquet")
    _guide_table(
        path, settings, guides, cells, discovery, chunks, discoveries, excluded, last_round, n_folds
    ).to_parquet(path / "guides.parquet")
    run.update(nt_screen_rounds=last_round + 1, seconds=round(time.time() - started, 1))
    (path / "run.json").write_text(json.dumps(run, indent=1))
    return PerturbSeekOutput(str(path))


# ---- inputs ----


def _guides(
    cdata: CellariumData,
    target_key: str,
    non_targeting: Sequence[str],
    gene_key: str | None,
    target_to_gene: Callable[[pd.Series], pd.Series] | None,
) -> pd.DataFrame:
    """The guide features, with each one's target, whether it is non-targeting, and the gene its target names."""
    var = cdata.var
    names = var.index[cdata.feature_types.guide_mask(var)]
    if len(names) == 0:
        raise ValueError("The data has no guide features: see guide_feature_type of CellariumData.")
    if target_key not in var.columns:
        raise ValueError(f"target_key {target_key!r} is not a var column.")
    targets = var.loc[names, target_key].astype(str)
    nt = targets.isin([str(value) for value in non_targeting]).to_numpy()
    if not nt.any() or nt.all():
        raise ValueError(f"Some guides must be non-targeting (non_targeting={list(non_targeting)}) and some not.")
    gene_names = cdata.gene_feature_names
    keys = gene_names.to_series() if gene_key is None else var.loc[gene_names, gene_key].astype(str)
    named = targets if target_to_gene is None else target_to_gene(targets).astype(str)
    gene_of_key = pd.Series(keys.index, index=keys.to_numpy()).groupby(level=0).first()
    return pd.DataFrame(
        {
            "target": targets.to_numpy(),
            "non_targeting": nt,
            "target_gene": named.map(gene_of_key).where(~nt).to_numpy(),
        },
        index=pd.Index(names.astype(str), name="grna_id"),
    )


def _cells(cdata: CellariumData, guides: pd.DataFrame, arguments: dict, accelerator: Any) -> tuple[Cells, Settings]:
    """Each cell's guide (a code, ``K`` for none), batch and covariates, and the settings of the run."""
    called = next(cdata._cell_columns([arguments["guide_key"]]))
    guide_n = guides.index.get_indexer(called.astype(str).to_numpy())
    guide_n = np.where(guide_n < 0, len(guides), guide_n).astype(np.int64)
    used = guide_n < len(guides)
    batch_key = arguments["batch_key"]
    if batch_key is None:
        batch_n, labels = np.zeros(cdata.n_obs, dtype=np.int64), ["all"]
    else:
        _, [(batch_n, values)], _ = cdata._group_codes([batch_key], dropna=False)
        if (batch_n[used] < 0).any():
            raise ValueError(f"Some cells with a guide have no batch ({batch_key!r}).")
        labels = list(values.categories if isinstance(values, pd.CategoricalDtype) else values)
    covariates = {}
    for kind in ("log_covariates", "covariates"):
        names = arguments[kind]
        values = cell_values_field(cdata, names).values
        bad = ~np.isfinite(values[used]) | ((values[used] <= 0) if kind == "log_covariates" else False)
        if bad.any():
            raise ValueError(
                f"Some cells with a guide have a missing or infinite value (or, logged, one <= 0) of {kind} "
                f"{[name for name, b in zip(names, bad.any(0)) if b]}."
            )
        covariates[kind] = values
    settings = Settings(
        batch_labels=tuple(str(label) for label in labels),
        log_covariates=tuple(arguments["log_covariates"]),
        covariates=tuple(arguments["covariates"]),
        qc_rule=arguments["qc_rule"],
        min_nonzero=arguments["min_nonzero"],
        fdr=arguments["fdr"],
        fold_change_se=arguments["fold_change_se"],
        tier2_floor=arguments["tier2_floor"],
        tier2_samples=arguments["tier2_samples"],
        seed=arguments["seed"],
        accelerator=accelerator,
    )
    cells = Cells(cdata, guide_n, batch_n.astype(np.int64), covariates["log_covariates"], covariates["covariates"])
    return cells, settings


def _start(
    path: Path, arguments: dict, settings: Settings, guides: pd.DataFrame, genes: np.ndarray, batch_size: int
) -> dict[str, Any]:
    """
    The record of the run (``run.json``): that of the run in ``path``, which must have the same arguments, guide
    targets (as genes) and genes, or a new one, with the genes in chunks whose passes fit in memory.
    """
    record = path / "run.json"
    identity = {
        "arguments": arguments,
        "target_genes": guides["target_gene"].fillna("").to_dict(),
        "genes": genes.tolist(),
    }
    if record.exists():
        run = json.loads(record.read_text())
        if any(run[key] != value for key, value in identity.items()):
            raise ValueError(f"{path} holds a run with other arguments, guides or genes: use another output_dir.")
        return run
    n_tested, n_nt = int((~guides["non_targeting"]).sum()), int(guides["non_targeting"].sum())
    H, C = settings.design["n_batch"], settings.design["n_log_covariates"] + settings.design["n_covariates"]
    # per gene: the sums of the guides (float32), the fit's sums (float64), and the dense counts of a batch
    per_gene = 4 * (9 * n_tested + 4 * (n_nt + 1) * H) + 8 * (H * (C + 2) + (C + 2) ** 2 + 60) + 12 * batch_size
    n_chunks = max(1, math.ceil(len(genes) / max(1, int(accumulator_budget(settings.accelerator) // per_gene))))
    run = identity
    run["chunks"] = [chunk.tolist() for chunk in np.array_split(genes, n_chunks)]
    record.write_text(json.dumps(run, indent=1))
    return run


def _nt_index(nt_k: np.ndarray) -> np.ndarray:
    """Each guide's position among the NT guides (-1 for the others, and for the extra code ``K``)."""
    return np.append(np.where(nt_k, np.cumsum(nt_k) - 1, -1), -1)


def _row_of(guides: np.ndarray, n_guides: int) -> np.ndarray:
    """A row for each of ``guides`` (in their order), -1 for the other guides."""
    row_k = np.full(n_guides, -1)
    row_k[guides] = np.arange(len(guides))
    return row_k


def _nt_cells(cdata: CellariumData, cells: Cells, nt_k: np.ndarray, path: Path) -> Cells:
    """
    The NT cells, in a deltacells dataset ``path / "nt_cells"`` of their own (made once), so that the passes over
    them do not read the rest of the data.
    """
    positions = np.flatnonzero(np.append(nt_k, False)[cells.guide_n])
    view = cdata[positions]
    uri, done = path / "nt_cells", path / "nt_cell_ids.npy"
    if not done.exists():
        path.mkdir(parents=True, exist_ok=True)
        view.to_deltacells(str(uri), overwrite=True)
        np.save(done, _nt_cell_ids(cdata, cells, nt_k))  # last: it marks the dataset as complete
    collection = DistributedDeltaCellsCollection(str(uri), **view._deltacells_kwargs)
    return cells.take(positions, CellariumDataView(view, np.arange(view.n_obs), collection=collection))


def _nt_cell_ids(cdata: CellariumData, cells: Cells, nt_k: np.ndarray) -> np.ndarray:
    """The cell IDs of the NT cells of ``cdata``, in their order."""
    return cdata.cell_ids.to_numpy()[np.append(nt_k, False)[cells.guide_n]]


# ---- the NT screen ----


def _nt_screen(
    path: Path,
    settings: Settings,
    guides: pd.DataFrame,
    nt_cells: Cells,
    chunks: list[np.ndarray],
    n_folds: int,
    min_log2fc: float,
    max_rounds: int,
) -> tuple[dict[int, set[str]], int]:
    """
    The gene-level NT screen: in each round, each fold of NT guides is tested against the others, with one BH over
    all the NT pairs of the round. The pairs it discovers with ``|log2 fold change| >= min_log2fc`` are the candidates;
    on each gene, the most significant candidate that is not excluded yet is excluded from the next round on. It stops
    when a round adds none.

    The bar is high (decisions of 2026-12-24): an NT guide stays in the reference unless the evidence of an effect is
    overwhelming. One BH over the round, not one per guide: per guide, a few tested genes make it lenient, and a
    guide's strong hit lowers the bar for its other genes. One exclusion per gene and round, strongest first: a guide
    with an effect on a gene shifts the other folds' reference of the gene, so the guides tested against it can look
    affected too; without it, they do not.

    Returns:
        The exclusions (guide code to genes), and the last round.
    """
    nt_k = guides["non_targeting"].to_numpy()
    nt_codes = np.flatnonzero(nt_k)
    n_cells = np.bincount(nt_cells.guide_n, minlength=len(guides) + 1)[nt_codes]
    fold_of = ps.balanced_folds(n_cells, n_folds, settings.seed)
    excluded: dict[int, set[str]] = {}
    for round in range(max_rounds):
        print(f"perturb_seek: NT screen, round {round}")
        families = _folds(path, round, guides, nt_cells, fold_of, excluded)
        run_families(families, settings, chunks)
        log10_cutoff = cutoff(families, settings, len(chunks), final=True)
        hits = []
        for fold, family in enumerate(families):
            for frame in _final_pairs(family, settings, chunks, ["row", "response_id", "log_2_fold_change"]):
                frame = frame[
                    (frame["log10_p_value"] <= log10_cutoff) & (frame["log_2_fold_change"].abs() >= min_log2fc)
                ]
                guide = nt_codes[fold_of == fold][frame["row"].to_numpy()]
                gene = frame["response_id"].astype(str).to_numpy()
                hits.append(pd.DataFrame({"guide": guide, "gene": gene, "log10_p": frame["log10_p_value"].to_numpy()}))
        hits = pd.concat(hits, ignore_index=True)
        new = hits[[gene not in excluded.get(k, ()) for k, gene in zip(hits["guide"], hits["gene"])]]
        if new.empty:
            return excluded, round
        for k, gene in new.sort_values("log10_p", kind="stable").drop_duplicates("gene")[["guide", "gene"]].to_numpy():
            excluded.setdefault(int(k), set()).add(gene)
    return excluded, max_rounds - 1


def _folds(
    path: Path, round: int, guides: pd.DataFrame, nt_cells: Cells, fold_of: np.ndarray, excluded: dict[int, set[str]]
) -> list[Family]:
    """The families of a round of the NT screen: each fold's guides, tested against the other folds."""
    nt_k = guides["non_targeting"].to_numpy()
    nt_codes = np.flatnonzero(nt_k)
    families = []
    for fold in range(fold_of.max() + 1):
        in_fold = nt_codes[fold_of == fold]
        reference_k = nt_k.copy()
        reference_k[in_fold] = False
        families.append(
            Family(
                path / "nt_screen" / f"round_{round}" / f"fold_{fold}",
                nt_cells,
                nt_cells,
                _row_of(in_fold, len(guides)),
                guides.index.to_numpy()[in_fold],
                np.full(len(in_fold), ""),
                reference_k,
                _nt_index(nt_k),
                excluded,
            )
        )
    return families


# ---- outputs ----


def _final_pairs(family: Family, settings: Settings, chunks: list[np.ndarray], columns: list[str] | None):
    """The QC-passing pairs of each chunk that may be BH discoveries, with their final ``log10_p_value``."""
    bound = max(2 * settings.fdr, settings.tier2_floor, 0.05)
    filters = [("pass_qc", "=", True), ("log10_p_tier1", "<=", math.log10(bound))]
    for c in range(len(chunks)):
        yield read_pairs(family.path, c, columns, filters)


def _write_discoveries(family: Family, settings: Settings, chunks: list[np.ndarray], path: Path) -> pd.DataFrame:
    """The family's BH discoveries on the final p-values, written to ``discoveries.parquet`` in ``path``."""
    log10_cutoff = cutoff([family], settings, len(chunks), final=True)
    frames = [frame[frame["log10_p_value"] <= log10_cutoff] for frame in _final_pairs(family, settings, chunks, None)]
    discoveries = pd.concat(frames, ignore_index=True).drop(columns=["pair"])
    discoveries.to_parquet(path / "discoveries.parquet", index=False)
    return discoveries


def _guide_table(
    path: Path,
    settings: Settings,
    guides: pd.DataFrame,
    cells: Cells,
    discovery: Family,
    chunks: list[np.ndarray],
    discoveries: pd.DataFrame,
    excluded: dict[int, set[str]],
    last_round: int,
    n_folds: int,
) -> pd.DataFrame:
    """
    Per guide: its cells, and for a targeting guide its pairs that pass QC, discoveries, on-target values and
    concordance with its siblings (the guides of the same target); for an NT guide, its exclusions and the NT screen's
    report of diffuse excess.
    """
    table = guides.copy()
    table["n_cells"] = np.bincount(cells.guide_n, minlength=len(guides) + 1)[: len(guides)]
    targeting = pd.Index(discovery.row_names)
    n_pass_qc = sum(discovery.n_pass_qc_r(c) for c in range(len(chunks)))
    table["n_pairs_pass_qc"] = pd.Series(n_pass_qc, index=targeting)
    table["n_discoveries"] = discoveries["grna_id"].astype(str).value_counts().reindex(targeting, fill_value=0)

    columns = ["grna_id", "log_2_fold_change", "T"]
    on_target = pd.concat(
        [read_pairs(discovery.path, c, columns, [("on_target", "=", True)]) for c in range(len(chunks))]
    )
    on_target.index = pd.Index(on_target["grna_id"].astype(str))
    for column, source in (
        ("ontarget_log2fc", "log_2_fold_change"),
        ("ontarget_T", "T"),
        ("ontarget_log10_p", "log10_p_value"),
    ):
        table[column] = on_target[source]
    siblings = {target: list(members) for target, members in table.loc[targeting].groupby("target").groups.items()}
    table["n_siblings"] = pd.Series({g: len(m) - 1 for m in siblings.values() for g in m})
    lfc = table["ontarget_log2fc"]
    table["siblings_ontarget_log2fc_median"] = pd.Series(
        {g: lfc[[s for s in m if s != g]].median() for m in siblings.values() for g in m if len(m) > 1}, dtype=float
    )
    table = table.join(_concordance(discovery, settings, chunks, siblings))
    table["flag_weak_ontarget"] = (table["ontarget_log10_p"] > math.log10(_ONTARGET_ALPHA)) & (
        table["siblings_ontarget_log2fc_median"] < _SIBLINGS_LOG2FC
    )
    table["flag_discordant"] = table["corr_with_siblings"] < _DISCORDANT

    # the NT guides: the report of the last round of the screen, and their exclusions
    rotation = [
        read_pairs(
            path / "nt_screen" / f"round_{last_round}" / f"fold_{fold}", c, ["grna_id"], [("pass_qc", "=", True)]
        )
        for fold in range(n_folds)
        for c in range(len(chunks))
    ]
    report = ps.excess_tests(pd.concat(rotation, ignore_index=True), settings.fdr)
    table = table.join(report.set_index(report["grna_id"].astype(str)).drop(columns="grna_id"))
    nt = np.flatnonzero(table["non_targeting"].to_numpy())
    table["n_excluded_genes"] = pd.Series({table.index[k]: len(excluded.get(k, ())) for k in nt})
    table["excluded_genes"] = pd.Series(
        {table.index[k]: ",".join(sorted(excluded.get(k, ()))) for k in nt}, dtype=object
    )
    return table.reset_index()


def _concordance(
    discovery: Family, settings: Settings, chunks: list[np.ndarray], siblings: dict[str, Any]
) -> pd.DataFrame:
    """
    Per targeting guide with siblings: the correlation of its ``T`` with the mean ``T`` of its siblings over the genes
    that pass QC for all of them and are a discovery of one, and the Jaccard index of its discoveries and theirs.
    Streamed over the chunks, as sums.
    """
    names = discovery.row_names
    index = pd.Index(names)
    sums = np.zeros((len(names), 8))  # n, Σx, Σy, Σxy, Σx², Σy², |S ∩ S_siblings|, |S ∪ S_siblings|
    log10_cutoff = cutoff([discovery], settings, len(chunks), final=True)
    for c, genes in enumerate(chunks):
        pairs = read_pairs(discovery.path, c, ["T", "pass_qc"])
        T = pairs["T"].to_numpy(np.float64).reshape(len(names), len(genes))
        passed = pairs["pass_qc"].to_numpy().reshape(T.shape)
        found = passed & (pairs["log10_p_value"].to_numpy() <= log10_cutoff).reshape(T.shape)
        for members in siblings.values():
            rows = index.get_indexer(list(members))
            if len(rows) < 2:
                continue
            genes_used = found[rows].any(0) & passed[rows].all(0)
            for i, row in enumerate(rows):
                others = np.delete(rows, i)
                x, y = T[row, genes_used], T[others][:, genes_used].mean(0)
                mine, theirs = found[row], found[others].any(0)
                sums[row] += [
                    len(x),
                    x.sum(),
                    y.sum(),
                    x @ y,
                    x @ x,
                    y @ y,
                    (mine & theirs).sum(),
                    (mine | theirs).sum(),
                ]
    n, sx, sy, sxy, sxx, syy, both, either = sums.T
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = (n * sxy - sx * sy) / np.sqrt((n * sxx - sx**2) * (n * syy - sy**2))
        jaccard = both / either
    has = n >= _MIN_CONCORDANCE_GENES
    return pd.DataFrame(
        {
            "n_concordance_genes": n.astype(np.int64),
            "corr_with_siblings": np.where(has, corr, np.nan),
            "jaccard_discoveries_with_siblings": np.where(has, jaccard, np.nan),
        },
        index=index.astype(str),
    )


@dataclass(frozen=True)
class PerturbSeekOutput:
    """
    The results of :func:`perturb_seek` in the directory ``path``. The loaders return DataFrames; p-values are
    ``log10 p``, as they are stored (p itself underflows for the strongest effects).

    The pairs' columns are those of SCEPTRE where it has them: ``grna_id``, ``response_id``, ``n_trt``,
    ``n_nonzero_trt``, ``n_nonzero_cntrl``, ``pass_qc``, ``log_2_fold_change`` (and ``se_fold_change``), and ``T``,
    ``skew``, ``on_target``, ``log10_p_tier1``, tier 2's ``log10_p_is`` and ``is_rse`` for the routed pairs, and the
    final ``log10_p_value`` with its ``tier``.

    Args:
        path: The output directory of :func:`perturb_seek`.
    """

    path: str

    @classmethod
    def from_dir(cls, path: str) -> "PerturbSeekOutput":
        """The results in ``path``, which must hold a finished run."""
        run = json.loads((Path(path) / "run.json").read_text())
        if "seconds" not in run:
            raise ValueError(f"The run in {path} has not finished: call perturb_seek again to resume it.")
        return cls(str(path))

    @property
    def run(self) -> dict[str, Any]:
        """The run's arguments, genes, gene chunks, rounds of the NT screen and seconds (``run.json``)."""
        return json.loads((Path(self.path) / "run.json").read_text())

    def pairs(self, columns: list[str] | None = None, filters: Any = None, union: str | None = None) -> pd.DataFrame:
        """
        Every pair of the discovery run (or of the union-by-target run ``union``). ``filters``, in the form of
        :func:`pyarrow.parquet.read_table`, apply to the stored columns (not to ``log10_p_value``), and are applied
        chunk by chunk, so only the pairs that pass them are held.
        """
        path = Path(self.path) / ("discovery" if union is None else f"union/{union}")
        n_chunks = len(self.run["chunks"])
        frames = [read_pairs(path, c, columns, filters) for c in range(n_chunks)]
        return pd.concat(frames, ignore_index=True).drop(columns="pair", errors="ignore")

    def nt_rotation(self, columns: list[str] | None = None, filters: Any = None) -> pd.DataFrame:
        """The pairs of the last round of the NT screen: each NT guide tested against the other folds."""
        run = self.run
        folds = sorted((Path(self.path) / "nt_screen" / f"round_{run['nt_screen_rounds'] - 1}").glob("fold_*"))
        frames = [read_pairs(fold, c, columns, filters) for fold in folds for c in range(len(run["chunks"]))]
        return pd.concat(frames, ignore_index=True).drop(columns="pair", errors="ignore")

    def discoveries(self, union: str | None = None) -> pd.DataFrame:
        """The BH discoveries of the discovery run (or of the union-by-target run ``union``)."""
        return pd.read_parquet(Path(self.path) / ("" if union is None else f"union/{union}") / "discoveries.parquet")

    def guides(self) -> pd.DataFrame:
        """Per guide: its target, cells, discoveries, on-target values, concordance with its siblings and flags; for
        an NT guide, its exclusions and the NT screen's report of diffuse excess."""
        return pd.read_parquet(Path(self.path) / "guides.parquet")

    def genes(self) -> pd.DataFrame:
        """Per tested gene: the null fit (``β``, ``θ``, convergence, nonzero NT cells) and ``n_guides_significant``."""
        return pd.read_parquet(Path(self.path) / "genes.parquet")

    def nt_exclusions(self) -> pd.DataFrame:
        """The (NT guide, gene) pairs left out of the fit and the reference."""
        return pd.read_parquet(Path(self.path) / "nt_exclusions.parquet")

    def union_by_target(
        self,
        cdata: CellariumData,
        guides: Any = None,
        name: str = "union",
        accelerator: Literal["cpu", "mps", "cuda", "auto"] = "auto",
    ) -> pd.DataFrame:
        """
        Test each target, with the cells of its guides together, as the discovery run tests a guide (tier 2
        included), with the run's null fit and NT exclusions: the fit depends only on the NT cells, so it is not
        made again. The results go to ``union/<name>`` (see :meth:`pairs` and :meth:`discoveries`).

        Args:
            cdata: The cells: those of the run, or some of them (a view). The reference is their NT cells.
            guides: The targeting guides to keep (default: all): names, or the name of a boolean column of
                :meth:`guides` (such as one made from its flags).
            name: The name of the results.
            accelerator: Where the passes run.

        Returns:
            The discoveries, one row per (target, gene).
        """
        run = self.run
        table = self.guides().set_index("grna_id")
        targeting = table.index[~table["non_targeting"].to_numpy(bool)]
        if guides is None:
            kept = targeting
        elif isinstance(guides, str):
            kept = targeting[table.loc[targeting, guides].fillna(False).to_numpy(bool)]
        else:
            kept = pd.Index([str(g) for g in guides])
            if not kept.isin(targeting).all():
                raise ValueError(f"Not targeting guides of the run: {kept[~kept.isin(targeting)][:5].tolist()}.")
        frame = table[["target", "non_targeting", "target_gene"]]
        cells, settings = _cells(cdata, frame, run["arguments"], accelerator)
        targets = np.unique(table.loc[kept, "target"].to_numpy(str))
        row_k = np.full(len(frame), -1)
        row_k[frame.index.get_indexer(kept)] = np.searchsorted(targets, table.loc[kept, "target"].to_numpy(str))
        target_gene = table.loc[kept].groupby("target")["target_gene"].first().reindex(targets)

        path = Path(self.path) / "union" / name
        nt_k = frame["non_targeting"].to_numpy(bool)
        same = np.array_equal(np.load(Path(self.path) / "nt_cell_ids.npy"), _nt_cell_ids(cdata, cells, nt_k))
        nt_cells = _nt_cells(cdata, cells, nt_k, Path(self.path) if same else path)
        exclusions = self.nt_exclusions()
        excluded: dict[int, set[str]] = {}
        for guide, gene in zip(frame.index.get_indexer(exclusions["grna_id"]), exclusions["response_id"]):
            excluded.setdefault(int(guide), set()).add(str(gene))
        family = Family(
            path,
            cells,
            nt_cells,
            row_k,
            targets.astype(object),
            target_gene.fillna("").to_numpy(),
            nt_k,
            _nt_index(nt_k),
            excluded,
            fits=self.genes().set_index("response_id"),
        )
        chunks = [np.asarray(chunk, dtype=object) for chunk in run["chunks"]]
        run_families([family], settings, chunks)
        return _write_discoveries(family, settings, chunks, path)
