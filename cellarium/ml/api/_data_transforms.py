# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

"""
Recipes for the statistics models that api functions fit over the genes of ``cdata.datamodule``: the
:class:`~cellarium.ml.models.OnePassMeanVarStd` that the highly variable gene flavors ``"seurat"`` and ``"kotliar"``,
the z-scoring of :func:`~cellarium.ml.api.tools.pca`, the scaling of :func:`~cellarium.ml.api.tools.cnmf` and
:func:`~cellarium.ml.api.preprocessing.pseudobulk` read, the :class:`~cellarium.ml.models.HVGSeuratV3`, and the
:class:`~cellarium.ml.models.QCMetrics` of :func:`~cellarium.ml.api.preprocessing.calculate_qc_metrics`.

A recipe says everything that determines what such a model computes. It builds the module to fit, and the fitted
module is stored in ``cdata.trained_modules`` (under :meth:`OnePassRecipe.key`, unless the caller names it) with the
recipe in its ``config``, so that asking for the same statistics again (a different ``n_top_genes``, another HVG
flavor, another PCA, a saved and loaded session) does not read the data again. The models do not know what is later
done with their statistics (the HVG flavor and ``n_top_genes``, for example), so those are not part of a recipe.
Nor is the precision of the accumulators: statistics fit in float32 (on MPS) serve everywhere.

Reading the data is what takes the time, so a pass that fits one :class:`OnePassRecipe` also fits the default
recipes that the api functions use (:func:`default_recipes`: the statistics of the raw counts, of the normalized
counts and of their log1p, and the per-feature QC metrics), unless they are fit already, each over its own
preprocessing of the same sparse counts. Normalized counts that differ only in their target total are multiples of
one another, so the statistics of one serve the others, rescaled (see :meth:`OnePassRecipe.value_scale`): the TPM
statistics of cNMF are those of :data:`NORMALIZED`, for example.

The pass reads every cell of the data exactly once (see :func:`~cellarium.ml.api.cellariumdata.full_coverage_training`),
whatever the training split of the datamodule. When the data has features that are not genes (see
:attr:`CellariumData.feature_types`), the statistics of normalized counts are of the genes only, normalized by each
cell's gene count (see :func:`for_genes`); those of the raw counts are of all the features.
"""

import hashlib
import math
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import Any, Literal

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import torch
from torch import nn

from cellarium.ml import CellariumModule, CellariumPipeline
from cellarium.ml.api._datamodule_context import batch_index_field, group_index_field, temporary_batch_keys
from cellarium.ml.api._features import resolve_qc_feature_sets
from cellarium.ml.api._groups import BatchGroups, BatchKey
from cellarium.ml.api._view_collections import available_memory_bytes
from cellarium.ml.api.cellariumdata import CellariumData, TrainedModule, fit_and_register, full_coverage_training
from cellarium.ml.api.utils import resolve_device
from cellarium.ml.models import CellariumModel, HVGSeuratV3, OnePassMeanVarStd, QCMetrics
from cellarium.ml.transforms import Densify, Filter, Log1p, NormalizeTotal
from cellarium.ml.utilities.data import AnnDataField

Accelerator = Literal["cpu", "mps", "cuda", "auto"]

_DEFAULT_TARGET_COUNT = 10_000
_DEFAULT_EPS = 1e-6


def _check_batch_groups(batch_key: BatchKey, batch_groups: BatchGroups) -> None:
    if isinstance(batch_key, tuple) != (batch_groups is not None):
        raise ValueError("batch_groups go with a batch_key that is a tuple of obs columns, and it needs them.")


def _batch_keys(batch_key: BatchKey, batch_groups: BatchGroups = None) -> dict[str, AnnDataField]:
    """
    The field ``batch_index_n`` of the batches: the codes of the categorical ``obs`` column ``batch_key``, or for a
    tuple of columns the position of each cell's combination of values in ``batch_groups`` (see
    :func:`~cellarium.ml.api._datamodule_context.group_index_field`); none without a ``batch_key``.
    """
    if batch_key is None:
        return {}
    if isinstance(batch_key, tuple):
        assert batch_groups is not None
        return {"batch_index_n": group_index_field(batch_key, batch_groups)}
    return {"batch_index_n": batch_index_field(batch_key)}


def _n_batch(cdata: CellariumData, batch_key: BatchKey, batch_groups: BatchGroups = None) -> int:
    """The number of batches: with ``batch_groups``, one more than the groups, for the cells in none of them."""
    if batch_groups is not None:
        return len(batch_groups) + 1
    assert not isinstance(batch_key, tuple)
    return 1 if batch_key is None else cdata.datamodule.obs_key_nunique(batch_key)


def _batches_key(batch_key: BatchKey) -> str | None:
    """The part of a module's key that names its batches, for example ``"by_donor"`` or ``"grouped_by_a+b"``."""
    if isinstance(batch_key, tuple):
        return "grouped_by_" + "+".join(batch_key)
    return None if batch_key is None else f"by_{batch_key}"


def _batches_fingerprint(batch_key: BatchKey, batch_groups: BatchGroups) -> str:
    """The part of a fingerprint that describes the batches, for example ``" by donor"``."""
    if isinstance(batch_key, tuple):
        assert batch_groups is not None
        return f" by {' x '.join(batch_key)} ({len(batch_groups)} groups)"
    return "" if batch_key is None else f" by {batch_key}"


def _names_digest(names: tuple[str, ...]) -> str:
    """A short digest of a list of feature names, for the keys of the modules fit for them."""
    return hashlib.sha1("\n".join(names).encode()).hexdigest()[:8]


def accumulator_dtype_for(accelerator: Accelerator) -> Literal["float32", "float64"]:
    """The precision of the accumulators of the statistics models: float32 on MPS (which has no float64)."""
    return "float32" if resolve_device(accelerator).type == "mps" else "float64"


@dataclass(frozen=True)
class OnePassRecipe:
    """
    A :class:`~cellarium.ml.models.OnePassMeanVarStd` over the library-size normalized (and optionally log1p
    transformed) counts of all genes, with per-``batch_key`` statistics if ``batch_key`` is given. The pooled
    ``mean_g`` and ``std_g`` do not depend on the batches. With ``normalize_total=False`` the counts are not
    normalized (``target_count`` and ``eps`` then do nothing).

    With ``features``, the statistics are of those features only (in that order), and the counts are restricted to
    them before they are normalized, so that each cell is normalized by its count of those features: the gene features
    of data that has other features too (see :func:`for_genes`).

    ``batch_key`` can also be a tuple of ``obs`` columns, whose combinations of values make the batches: then batch
    ``i`` is the cells with the values ``batch_groups[i]`` (as strings, in the order of ``batch_key``), and the cells
    with other values are in one more batch, the last (see :func:`group_index_field`). So the batches are the groups
    that are wanted, such as the combinations that some cells have, rather than every combination of the categories.

    With ``variance=False`` the model keeps the sums and not the variances (half the memory); a recipe with variances
    serves one without them.

    With ``computed_features``, the statistics are of those features only (in that order, and of the ``features`` if
    there are), which are selected after the counts are normalized: so that a pass computes the statistics of some of
    the features, normalized by the total of all of them (for :func:`~cellarium.ml.api.preprocessing.pseudobulk`,
    which computes them a chunk of the features at a time).

    The defaults of ``target_count`` and ``eps`` are those of :class:`~cellarium.ml.transforms.NormalizeTotal`.
    """

    target_count: int = _DEFAULT_TARGET_COUNT
    eps: float = _DEFAULT_EPS
    log1p: bool = False
    batch_key: BatchKey = None
    normalize_total: bool = True
    features: tuple[str, ...] | None = None
    batch_groups: BatchGroups = None
    variance: bool = True
    computed_features: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        _check_batch_groups(self.batch_key, self.batch_groups)

    def cpu_transforms(self) -> list[nn.Module]:
        """
        The transforms to run on the cpu, in front of any gene :class:`~cellarium.ml.transforms.Filter`: the
        restriction to the ``features`` (if any), the normalization, then the restriction to the
        ``computed_features`` (if any).
        """
        steps: list[nn.Module] = []
        if self.features is not None:
            steps.append(Filter(filter_list=list(self.features), ordering=True))
        if self.normalize_total:
            steps.append(NormalizeTotal(target_count=self.target_count, eps=self.eps))
        if self.computed_features is not None:
            steps.append(Filter(filter_list=list(self.computed_features), ordering=True))
        return steps

    def transforms(self) -> list[nn.Module]:
        """
        The transforms to run after those of :meth:`cpu_transforms`, for a model that needs dense counts (such as
        :func:`~cellarium.ml.api.tools.pca`'s).
        """
        return [Densify(), *([Log1p()] if self.log1p else [])]

    def onepass_transforms(self) -> list[nn.Module]:
        """
        All the transforms of :meth:`cpu_transforms` and :meth:`transforms` but
        :class:`~cellarium.ml.transforms.Densify`, to run on the accelerator in front of the
        :class:`~cellarium.ml.models.OnePassMeanVarStd`, which reads the sparse counts.
        """
        return [*self.cpu_transforms(), *([Log1p()] if self.log1p else [])]

    def batch_keys(self) -> dict[str, AnnDataField]:
        """The data fields beyond ``cdata.datamodule.batch_keys`` that the module needs in order to run."""
        return _batch_keys(self.batch_key, self.batch_groups)

    def n_batch(self, cdata: CellariumData) -> int:
        """The number of batches (with that of the cells in none of the ``batch_groups``)."""
        return _n_batch(cdata, self.batch_key, self.batch_groups)

    def var_names_g(self, cdata: CellariumData) -> np.ndarray:
        """The features whose statistics are computed."""
        features = self.features if self.computed_features is None else self.computed_features
        return cdata.datamodule.var_names_g if features is None else np.asarray(features, dtype=object)

    def accumulator_bytes(self, cdata: CellariumData, accumulator_dtype: Literal["float32", "float64"]) -> int:
        """The memory of the ``(n_batch, n_genes)`` accumulators of the model: the sums, and the ``M2`` if any."""
        n_arrays = 2 if self.variance else 1
        itemsize = torch.empty((), dtype=getattr(torch, accumulator_dtype)).element_size()
        return n_arrays * self.n_batch(cdata) * len(self.var_names_g(cdata)) * itemsize

    def build_model(
        self, cdata: CellariumData, accumulator_dtype: Literal["float32", "float64"] = "float64"
    ) -> OnePassMeanVarStd:
        return OnePassMeanVarStd(
            var_names_g=self.var_names_g(cdata),
            n_batch=self.n_batch(cdata),
            output_path=None,
            accumulator_dtype=accumulator_dtype,
            variance=self.variance,
        )

    def build_module(
        self, cdata: CellariumData, accumulator_dtype: Literal["float32", "float64"] = "float64"
    ) -> CellariumModule:
        return CellariumModule(
            transforms=self.onepass_transforms(),
            model=self.build_model(cdata, accumulator_dtype),
        )

    def value_scale(self, other: Any) -> float | None:
        """
        The factor ``c`` for which the values of this recipe are ``c`` times those of the recipe ``other``, if a
        module fitted for ``other`` can stand in for this one, with its statistics rescaled (the means by ``c``, the
        variances by ``c ** 2``); else ``None``.

        It can when either this recipe has no ``batch_key`` or ``other`` has the same (and the same
        ``batch_groups``), it has variances if this recipe has, and every other field is the same, except that
        ``target_count`` may differ if the counts are normalized but not log1p transformed (as
        ``target_count * x / (total + eps)`` is proportional to ``target_count``).
        """
        if not isinstance(other, OnePassRecipe) or (self.variance and not other.variance):
            return None
        if self.batch_key is not None and (other.batch_key, other.batch_groups) != (self.batch_key, self.batch_groups):
            return None
        if (other.eps, other.log1p, other.normalize_total) != (self.eps, self.log1p, self.normalize_total):
            return None
        if (other.features, other.computed_features) != (self.features, self.computed_features):
            return None
        if other.target_count == self.target_count:
            return 1.0
        if self.normalize_total and not self.log1p:
            return self.target_count / other.target_count
        return None

    def is_served_by(self, other: Any) -> bool:
        """Whether a module fitted for the recipe ``other`` can stand in for this one (see :meth:`value_scale`)."""
        return self.value_scale(other) is not None

    def fingerprint(self) -> str:
        """A short description of the statistics, for the record of what was computed."""
        steps = [f"normalize_total(target_count={self.target_count}, eps={self.eps})"]
        if not self.normalize_total:
            steps = ["raw counts"]
        if self.features is not None:
            steps.insert(0, f"the {len(self.features)} gene features")
        if self.computed_features is not None:
            steps.append(f"{len(self.computed_features)} of the features")
        if self.log1p:
            steps.append("log1p")
        if not self.variance:
            steps.append("sums")
        return " > ".join(steps) + _batches_fingerprint(self.batch_key, self.batch_groups)

    def key(self) -> str:
        """
        The key of the fitted module in ``cdata.trained_modules``, for example ``"onepass_raw"``,
        ``"onepass_norm1e4_log1p"``, ``"onepass_norm1e6_by_donor"`` or
        ``"onepass_raw_sums_grouped_by_donor+cell_type"``. Different recipes have different keys (but for the
        ``batch_groups``, which follow from the data and the ``batch_key``, and the ``features``).
        """
        parts = ["onepass"]
        if self.normalize_total:
            exponent = round(math.log10(self.target_count)) if self.target_count > 0 else 0
            target = f"1e{exponent}" if 10**exponent == self.target_count else str(self.target_count)
            parts.append(f"norm{target}")
            if self.eps != _DEFAULT_EPS:
                parts.append(f"eps{self.eps:g}")
        else:
            parts.append("raw")
        if self.log1p:
            parts.append("log1p")
        if self.features is not None:
            parts.append("genes")
        if self.computed_features is not None:
            parts.append(f"features{_names_digest(self.computed_features)}")
        if not self.variance:
            parts.append("sums")
        batches = _batches_key(self.batch_key)
        if batches is not None:
            parts.append(batches)
        return "_".join(parts)


# the statistics that the api functions use by default: a pass that fits a OnePassRecipe fits these too (those of
# normalized counts restricted to the genes, see `for_genes`, and the per-feature QC metrics, see `default_recipes`)
RAW_COUNTS = OnePassRecipe(normalize_total=False)  # cnmf (and the HVG flavor "seurat_v3")
NORMALIZED = OnePassRecipe()  # the HVG flavors "seurat" and "kotliar"
NORMALIZED_LOG1P = OnePassRecipe(log1p=True)  # pca
TPM = OnePassRecipe(target_count=1_000_000)  # the refit of cnmf: served by NORMALIZED, rescaled
DEFAULT_ONEPASS_RECIPES = (RAW_COUNTS, NORMALIZED, NORMALIZED_LOG1P)


def for_genes(cdata: CellariumData, recipe: OnePassRecipe) -> OnePassRecipe:
    """
    ``recipe`` for the data ``cdata``: of its gene features only if it normalizes the counts and the data has features
    that are not genes (so that each cell is normalized by its gene count), else ``recipe`` as it is. The statistics of
    counts that are not normalized are of all the features (the statistics of a feature do not depend on the others).
    """
    if not recipe.normalize_total or not cdata.has_non_gene_features or recipe.features is not None:
        return recipe
    return replace(recipe, features=tuple(cdata.gene_feature_names.astype(str)))


@dataclass(frozen=True)
class QCRecipe:
    """
    A :class:`~cellarium.ml.models.QCMetrics` of the raw counts of all the features, with the feature types and the
    sets of genes of the data (see :meth:`of`): per-feature metrics, per ``batch_key`` if it is given, and per-cell
    metrics (unless ``var_only``).

    Attributes:
        feature_types: The type of each kind of feature that is not a gene, with the names of its features.
        feature_sets: The sets of genes whose fraction of each cell's gene count is computed, with their genes.
        guides: The CRISPR guide features.
        batch_key: The ``obs`` column of the batches, for the number of batches in which each feature is detected, or
            a tuple of columns whose combinations of values ``batch_groups`` make the batches (as in
            :class:`OnePassRecipe`).
        var_only: The per-feature metrics only, which do not depend on the feature types, sets and guides (those
            fields are not used).
        batch_groups: The batches of a ``batch_key`` that is a tuple of columns.
    """

    feature_types: tuple[tuple[str, tuple[str, ...]], ...] = ()
    feature_sets: tuple[tuple[str, tuple[str, ...]], ...] = ()
    guides: tuple[str, ...] = ()
    batch_key: BatchKey = None
    var_only: bool = False
    batch_groups: BatchGroups = None

    def __post_init__(self) -> None:
        _check_batch_groups(self.batch_key, self.batch_groups)

    @classmethod
    def of(cls, cdata: CellariumData, batch_key: BatchKey = None, batch_groups: BatchGroups = None) -> "QCRecipe":
        """The QC metrics of ``cdata``, with its feature types and :attr:`CellariumData.qc_feature_sets`."""
        names = cdata.var.index.astype(str)
        types = cdata.feature_types.types_of(cdata.var)
        feature_types: tuple[tuple[str, tuple[str, ...]], ...] = ()
        if types is not None:
            feature_types = tuple(
                (t, tuple(names[(types == t) & ~cdata.gene_feature_mask]))
                for t in cdata.feature_types.other_types(cdata.var)
            )
        guides = tuple(names[cdata.feature_types.guide_mask(cdata.var)])
        feature_sets = tuple(resolve_qc_feature_sets(cdata).items())
        return cls(
            feature_types=feature_types,
            feature_sets=feature_sets,
            guides=guides,
            batch_key=batch_key,
            batch_groups=batch_groups,
        )

    def onepass_transforms(self) -> list[nn.Module]:
        """None: the metrics are of the raw counts."""
        return []

    def batch_keys(self) -> dict[str, AnnDataField]:
        """The data fields beyond ``cdata.datamodule.batch_keys`` that the module needs in order to run."""
        return _batch_keys(self.batch_key, self.batch_groups)

    def build_model(
        self, cdata: CellariumData, accumulator_dtype: Literal["float32", "float64"] = "float64"
    ) -> QCMetrics:
        var_names_g = np.asarray(cdata.datamodule.var_names_g)
        if self.var_only:
            return QCMetrics(
                var_names_g=var_names_g,
                n_batch=_n_batch(cdata, self.batch_key, self.batch_groups),
                n_obs=None,
                accumulator_dtype=accumulator_dtype,
            )
        names = pd.Index(var_names_g.astype(str))
        types_g = np.full(len(names), "", dtype=object)  # (the type of a gene is not used)
        is_gene_g = np.ones(len(names), dtype=bool)
        for feature_type, members in self.feature_types:
            in_type = names.isin(members)
            types_g[in_type] = feature_type
            is_gene_g &= ~in_type
        return QCMetrics(
            var_names_g=var_names_g,
            gene_mask_g=is_gene_g if self.feature_types else None,
            feature_types_g=types_g if self.feature_types else None,
            feature_sets={name: list(members) for name, members in self.feature_sets},
            guide_mask_g=names.isin(self.guides) if self.guides else None,
            n_batch=_n_batch(cdata, self.batch_key, self.batch_groups),
            n_obs=cdata.n_obs,
            accumulator_dtype=accumulator_dtype,
        )

    def build_module(
        self, cdata: CellariumData, accumulator_dtype: Literal["float32", "float64"] = "float64"
    ) -> CellariumModule:
        return CellariumModule(model=self.build_model(cdata, accumulator_dtype))

    def is_served_by(self, other: Any) -> bool:
        """
        The metrics of the same features and sets serve, those of batches also serve a recipe without them. Any
        metrics (of the batches, if any) serve the per-feature metrics of ``var_only``, which serve nothing else.
        """
        if not isinstance(other, QCRecipe):
            return False
        if self.batch_key is not None and (other.batch_key, other.batch_groups) != (self.batch_key, self.batch_groups):
            return False
        if self.var_only:
            return True
        if other.var_only:
            return False
        return (other.feature_types, other.feature_sets, other.guides) == (
            self.feature_types,
            self.feature_sets,
            self.guides,
        )

    def fingerprint(self) -> str:
        """A short description of the metrics, for the record of what was computed."""
        batches = _batches_fingerprint(self.batch_key, self.batch_groups)
        if self.var_only:
            return "qc_metrics of the features" + batches
        sets = ", ".join(f"{name} ({len(members)} genes)" for name, members in self.feature_sets)
        return "qc_metrics" + (f" with {sets}" if sets else "") + batches

    def key(self) -> str:
        """The key of the fitted module in ``cdata.trained_modules``."""
        batches = _batches_key(self.batch_key)
        return "qc_metrics" + ("_var" if self.var_only else "") + ("" if batches is None else f"_{batches}")


QC_PER_FEATURE = QCRecipe(var_only=True)  # the QC metrics that a pass that fits a OnePassRecipe fits too


def default_recipes(cdata: CellariumData) -> tuple["OnePassRecipe | QCRecipe", ...]:
    """
    The statistics that a pass over the data fits if they are not fit yet: those of the raw counts (cnmf, the HVG
    flavor ``"seurat_v3"``), of the normalized counts (the HVG flavors ``"seurat"`` and ``"kotliar"``) and of their
    log1p (pca), of the genes (see :func:`for_genes`), and the per-feature QC metrics. The per-cell QC metrics, which
    cost several times more, are computed only by :func:`~cellarium.ml.api.preprocessing.calculate_qc_metrics`.
    """
    return (RAW_COUNTS, for_genes(cdata, NORMALIZED), for_genes(cdata, NORMALIZED_LOG1P), QC_PER_FEATURE)


@dataclass(frozen=True)
class SeuratV3Recipe:
    """
    A :class:`~cellarium.ml.models.HVGSeuratV3` over the counts of all features, per ``batch_key`` if it is given,
    which selects among the features ``genes_included`` (all of them if ``None``). Its first epoch, the mean and
    variance of the raw counts, is the :meth:`onepass_recipe`. ``batch_key`` can also be a tuple of ``obs`` columns,
    whose combinations of values ``batch_groups`` make the batches (as in :class:`OnePassRecipe`); the cells in none
    of them are in one more batch, which the model leaves out if it has too few cells (it has none when the groups are
    all the combinations that the cells have).
    """

    batch_key: BatchKey = None
    genes_included: tuple[str, ...] | None = None
    batch_groups: BatchGroups = None

    def __post_init__(self) -> None:
        _check_batch_groups(self.batch_key, self.batch_groups)

    def batch_keys(self) -> dict[str, AnnDataField]:
        """The data fields beyond ``cdata.datamodule.batch_keys`` that the module needs in order to run."""
        return _batch_keys(self.batch_key, self.batch_groups)

    def onepass_recipe(self) -> OnePassRecipe:
        """The statistics that take the place of the first epoch of the model."""
        return OnePassRecipe(normalize_total=False, batch_key=self.batch_key, batch_groups=self.batch_groups)

    def build_module(
        self,
        cdata: CellariumData,
        onepass: OnePassMeanVarStd,
        n_top_genes: int,
        accumulator_dtype: Literal["float32", "float64"] = "float64",
    ) -> CellariumModule:
        """
        ``onepass`` is the fitted :meth:`onepass_recipe` (or a module that serves it). ``n_top_genes`` is what the
        model precomputes when it is fit; the fitted statistics do not depend on it, so the result can be read for
        any number of genes. ``accumulator_dtype`` is the precision of the model's sums, which has to be float32 on
        a device without float64 (MPS).
        """
        return CellariumModule(
            model=HVGSeuratV3(
                var_names_g=cdata.datamodule.var_names_g,
                n_top_genes=n_top_genes,
                use_batch_key=self.batch_key is not None,
                n_batch=_n_batch(cdata, self.batch_key, self.batch_groups),
                output_path=None,
                accumulator_dtype=accumulator_dtype,
                onepass=onepass,
                genes_included=None if self.genes_included is None else list(self.genes_included),
            ),
        )

    def is_served_by(self, other: Any) -> bool:
        """The batch structure and the genes change what the model computes, so only the same recipe serves."""
        return self == other

    def fingerprint(self) -> str:
        """A short description of the statistics, for the record of what was computed."""
        genes = "" if self.genes_included is None else f" of {len(self.genes_included)} genes"
        return "hvg_seurat_v3" + genes + _batches_fingerprint(self.batch_key, self.batch_groups)

    def key(self) -> str:
        """The key of the fitted module in ``cdata.trained_modules`` (with a digest of the genes, if not all)."""
        genes = "" if self.genes_included is None else f"_genes{_names_digest(self.genes_included)}"
        batches = _batches_key(self.batch_key)
        return "hvg_seurat_v3" + genes + ("" if batches is None else f"_{batches}")


Recipe = OnePassRecipe | SeuratV3Recipe | QCRecipe
BundleRecipe = OnePassRecipe | QCRecipe


class OnePassBundle(CellariumModel):
    """
    Several statistics models (:class:`~cellarium.ml.models.OnePassMeanVarStd`, each over its own preprocessing of
    the same counts, and :class:`~cellarium.ml.models.QCMetrics`), fit in one pass over the data. Each branch is the
    ``onepass_transforms`` of a recipe and its model; a branch without a ``batch_key`` does not see the batches. The
    counts stay sparse (when they arrive sparse): the transforms and the models work on the stored values.

    The bundle is not kept: once it is fit, each model is put in the module of its own recipe (see
    :func:`fit_or_reuse`).
    """

    def __init__(
        self,
        recipes: list[BundleRecipe],
        models: list[OnePassMeanVarStd | QCMetrics],
    ) -> None:
        super().__init__()
        self.recipes = list(recipes)
        self.branches = nn.ModuleList(
            CellariumPipeline([*recipe.onepass_transforms(), model]) for recipe, model in zip(recipes, models)
        )

    @property
    def models(self) -> list[OnePassMeanVarStd | QCMetrics]:
        models = []
        for branch in self.branches:
            assert isinstance(branch, CellariumPipeline)
            model = branch[-1]
            assert isinstance(model, (OnePassMeanVarStd, QCMetrics))
            models.append(model)
        return models

    def reset_parameters(self) -> None:
        for model in self.models:
            model.reset_parameters()

    def forward(
        self,
        x_ng: torch.Tensor,
        var_names_g: np.ndarray,
        batch_index_n: torch.Tensor | None = None,
        total_mrna_umis_n: torch.Tensor | None = None,
        row_indices_n: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        for recipe, branch in zip(self.recipes, self.branches):
            # the transforms make new tensors: each branch starts from the same counts
            batch: dict[str, Any] = {"x_ng": x_ng, "var_names_g": var_names_g}
            if recipe.batch_key is not None:
                batch["batch_index_n"] = batch_index_n
            # the total of all the features does not normalize the counts of some of them
            if total_mrna_umis_n is not None and not (isinstance(recipe, OnePassRecipe) and recipe.features):
                batch["total_mrna_umis_n"] = total_mrna_umis_n
            if row_indices_n is not None:
                batch["row_indices_n"] = row_indices_n
            branch(batch)
        return {}

    def on_train_start(self, trainer: pl.Trainer) -> None:
        for model in self.models:
            model.on_train_start(trainer)

    def on_train_epoch_end(self, trainer: pl.Trainer) -> None:
        # combines the statistics of the processes, and ends the training after the one epoch
        for model in self.models:
            model.on_train_epoch_end(trainer)


def _recipe_of(trained: TrainedModule) -> Recipe | None:
    recipe = trained.config.get("recipe")
    return recipe if isinstance(recipe, (OnePassRecipe, SeuratV3Recipe, QCRecipe)) else None


def _serve_rank(recipe: Recipe, fitted_for: Recipe) -> int:
    """How directly a module fit for ``fitted_for`` serves ``recipe``: 0 fit for it, 1 as it is, 2 rescaled."""
    if fitted_for == recipe:
        return 0
    if isinstance(recipe, OnePassRecipe) and recipe.value_scale(fitted_for) != 1.0:
        return 2
    return 1


def find_trained(cdata: CellariumData, recipe: Recipe) -> TrainedModule | None:
    """
    The complete module in ``cdata.trained_modules`` fit for ``recipe`` (preferred), or for a recipe that serves it
    as it is, or rescaled (see ``recipe.is_served_by``), or ``None``.
    """
    best: tuple[int, TrainedModule] | None = None
    for trained in cdata.trained_modules.values():
        fitted_for = _recipe_of(trained)
        if trained.complete and fitted_for is not None and recipe.is_served_by(fitted_for):
            rank = _serve_rank(recipe, fitted_for)
            if best is None or rank < best[0]:
                best = (rank, trained)
    return None if best is None else best[1]


def _rescaled(cdata: CellariumData, recipe: OnePassRecipe, trained: TrainedModule) -> TrainedModule:
    """The module of ``recipe``, with the statistics of ``trained`` (fit for a recipe that serves it) rescaled."""
    fitted_for = _recipe_of(trained)
    scale = recipe.value_scale(fitted_for)
    assert isinstance(fitted_for, OnePassRecipe) and scale is not None
    source = trained.module.model
    assert isinstance(source, OnePassMeanVarStd)
    module = recipe.build_module(cdata, source.accumulator_dtype)
    module.configure_model()
    assert isinstance(module.model, OnePassMeanVarStd)
    module.model.load_moments_from(source, scale=scale)
    return TrainedModule(
        module=module,
        config={"recipe": recipe, "rescaled_from": fitted_for},
        n_epochs=0,
        complete=True,
        batch_keys=recipe.batch_keys(),
    )


def _fit(
    cdata: CellariumData,
    module: CellariumModule,
    accelerator: Accelerator,
    batch_keys: dict[str, AnnDataField],
    key: str | None,
    config: dict[str, Any],
) -> TrainedModule:
    trainer = pl.Trainer(
        accelerator=accelerator,
        devices=1,
        logger=False,
        enable_checkpointing=False,
        # the statistics are of all the cells: there is nothing to validate, whatever the split of the datamodule
        limit_val_batches=0,
        num_sanity_val_steps=0,
    )
    ctx = temporary_batch_keys(cdata.datamodule, batch_keys) if batch_keys else nullcontext()
    # the statistics are of every cell, whatever the training split
    with ctx, full_coverage_training(cdata):
        return fit_and_register(cdata, trainer, module, key, config=config, batch_keys=batch_keys)


def store_qc_results(cdata: CellariumData, model: QCMetrics, batch_key: BatchKey) -> None:
    """
    Put the metrics of a fitted :class:`~cellarium.ml.models.QCMetrics` of ``cdata`` in ``cdata``: the per-feature
    metrics in ``var_computed`` (with ``n_batches_nonzero_by_<batch_key>`` if it has batches, the columns of a tuple
    joined by ``+``) and the per-cell metrics (if it has them) in ``obs_computed``, which then no longer stay in the
    model. (The extra batch of a tuple of columns, of the cells in none of its groups, has no cells, so it is not
    counted.)
    """
    for column, values in model.feature_metrics().items():
        cdata.var_computed[str(column)] = values.to_numpy()
    if batch_key is not None and model.n_batch > 1:
        batches = "+".join(batch_key) if isinstance(batch_key, tuple) else batch_key
        cdata.var_computed[f"n_batches_nonzero_by_{batches}"] = model.n_batches_nonzero()
    if model.cell_metrics is None:
        return
    for name, values in model.cell_metrics.items():
        if name == "top_guide":
            categories = pd.Index(np.asarray(model.guide_names).astype(str))
            cdata.obs_computed[name] = pd.Series(
                pd.Categorical.from_codes(values.astype(np.int64), categories=categories), index=cdata.cell_ids
            )
        else:
            cdata.obs_computed[name] = values
    model.cell_metrics = None


def _fit_onepass_recipes(
    cdata: CellariumData,
    recipe: BundleRecipe,
    accelerator: Accelerator,
    key_added: str | None,
    also: Sequence[BundleRecipe] = (),
    accumulator_dtype: Literal["float32", "float64"] | None = None,
    with_defaults: bool = True,
) -> TrainedModule:
    """
    Fit ``recipe``, and in the same pass the recipes ``also`` (which need the same data fields as ``recipe``) and,
    if ``with_defaults``, the :func:`default_recipes` that are not fit yet (and that are not served by one fit in the
    pass), and store each in ``cdata.trained_modules``: ``recipe`` under ``key_added`` (or its key), the others under
    their keys. The metrics of the QC metrics are put in ``cdata`` (see :func:`store_qc_results`). If the fit is
    interrupted, nothing is stored. The accumulators are ``accumulator_dtype``, or else those of
    :func:`accumulator_dtype_for` the accelerator.
    """
    recipes: list[BundleRecipe] = [recipe]
    for extra in [*also, *(default_recipes(cdata) if with_defaults else ())]:
        if extra in recipes or any(extra.is_served_by(r) for r in recipes) or find_trained(cdata, extra) is not None:
            continue
        if extra.batch_key is not None and extra.batch_keys() != recipe.batch_keys():
            raise ValueError(f"The recipe {extra.key()} needs other data fields than {recipe.key()}.")
        recipes.append(extra)
    if accumulator_dtype is None:
        accumulator_dtype = accumulator_dtype_for(accelerator)
    check_accumulator_memory(cdata, recipes, accumulator_dtype, accelerator)
    # built on the meta device, so that configure_model allocates the accumulators once, on the device of the pass
    with torch.device("meta"):
        bundle = OnePassBundle(recipes, [r.build_model(cdata, accumulator_dtype) for r in recipes])
    print(f"Computing statistics in one pass over the data: {', '.join(r.key() for r in recipes)}")
    fitted = _fit(
        cdata,
        CellariumModule(model=bundle),
        accelerator,
        recipe.batch_keys(),
        key=None,
        config={"recipes": recipes},
    )

    assert isinstance(fitted.module.model, OnePassBundle)
    requested = None
    for each, model in zip(recipes, fitted.module.model.models):
        if isinstance(model, QCMetrics):
            assert isinstance(each, QCRecipe)
            store_qc_results(cdata, model, each.batch_key)
        trained = TrainedModule(
            module=_module_of_fitted(cdata, each, model, accumulator_dtype),
            config={"recipe": each},
            n_epochs=fitted.n_epochs,
            complete=True,
            batch_keys=each.batch_keys(),
        )
        cdata.trained_modules[key_added if each is recipe and key_added is not None else each.key()] = trained
        if each is recipe:
            requested = trained
    assert requested is not None
    return requested


def _module_of_fitted(
    cdata: CellariumData,
    recipe: BundleRecipe,
    model: OnePassMeanVarStd | QCMetrics,
    accumulator_dtype: Literal["float32", "float64"],
) -> CellariumModule:
    """
    The module that a fit of ``recipe`` alone would have made, with the fitted ``model`` of a bundle (moved to the
    cpu) as its model: the model is not copied, and the module's own is never initialized.
    """
    with torch.device("meta"):
        module = recipe.build_module(cdata, accumulator_dtype)
    module.hparams["is_initialized"] = True  # the model is replaced by the fitted one: not reset
    module.configure_model()
    assert module.pipeline is not None
    module.pipeline[-1] = model.cpu()
    return module


def _gb(n_bytes: float) -> str:
    return f"{n_bytes / 2**30:.1f} GB"


def memory_available(accelerator: Accelerator) -> dict[str, int]:
    """
    The memory available for the accumulators of a pass: that of the host (first), where the fitted statistics are
    kept, and that of the GPU, if the pass runs on one (with the memory that torch has cached but not used released).
    """
    device = resolve_device(accelerator)
    available = {"the host": available_memory_bytes()}
    if device.type == "cuda":
        torch.cuda.empty_cache()
        available[f"the GPU ({device})"] = torch.cuda.mem_get_info(device)[0]
    return available


def accumulator_budget(accelerator: Accelerator, reserved: int = 0) -> float:
    """
    The bytes that the accumulators of a pass may take: half the memory of the host available beyond ``reserved``
    bytes (the other half is for what they make), and at most 90% of that of the GPU, if the pass runs on one.
    """
    host, *gpus = memory_available(accelerator).values()
    return max(min([(host - reserved) / 2, *(0.9 * n_bytes for n_bytes in gpus)]), 0)


def check_accumulator_memory(
    cdata: CellariumData,
    recipes: Sequence[BundleRecipe],
    accumulator_dtype: Literal["float32", "float64"],
    accelerator: Accelerator,
) -> None:
    """
    Raise before a pass whose ``(n_batch, n_genes)`` accumulators (see :meth:`OnePassRecipe.accumulator_bytes`) would
    take more than 90% of the memory available (see :func:`memory_available`).

    Raises:
        MemoryError: If they would.
    """
    needed = {r.key(): r.accumulator_bytes(cdata, accumulator_dtype) for r in recipes if isinstance(r, OnePassRecipe)}
    total = sum(needed.values())
    for where, n_bytes in memory_available(accelerator).items():
        if total > 0.9 * n_bytes:
            breakdown = ", ".join(f"{key}: {_gb(size)}" for key, size in needed.items() if size > 2**27)
            raise MemoryError(
                f"The statistics of this pass need {_gb(total)} for their accumulators ({breakdown}), but {where} has "
                f"{_gb(n_bytes)} available. To need less: fewer batches or groups (for pseudobulk, min_cells), fewer "
                "features (genes_included), or no variances (variance=False)."
            )


def fit_or_reuse(
    cdata: CellariumData,
    recipe: Recipe,
    accelerator: Accelerator,
    key_added: str | None = None,
    also: Sequence[BundleRecipe] = (),
    accumulator_dtype: Literal["float32", "float64"] | None = None,
    **build_kwargs: Any,
) -> TrainedModule:
    """
    The trained module for ``recipe``: one already in ``cdata.trained_modules`` that was fit for the recipe (or for
    one that stands in for it, see ``recipe.is_served_by``), else a new one fit over ``cdata.datamodule``.

    A new fit is stored in ``cdata.trained_modules``, under ``key_added`` or else the recipe's key, with the recipe
    as its ``config["recipe"]``; a fit of a :class:`OnePassRecipe` or a :class:`QCRecipe` also fits and stores the
    recipes ``also`` and the :func:`default_recipes` that are not fit yet. So is a module made from the statistics of
    one fit for a recipe that serves this one rescaled (without reading the data; its ``config["rescaled_from"]`` is
    that recipe).
    A :class:`SeuratV3Recipe` takes its first epoch from its :meth:`~SeuratV3Recipe.onepass_recipe` (fit or reused
    the same way). If ``key_added`` is given and the module is reused, it is also stored under ``key_added``.

    Args:
        cdata: :class:`CellariumData` instance containing the data.
        recipe: The statistics to fit.
        accelerator: The accelerator to use for training the module, in ["cpu", "mps", "cuda", "auto"]. On MPS the
            accumulators are float32.
        key_added: The key under which to store the trained module in ``cdata.trained_modules``, replacing any
            module already there under that key.
        also: Other recipes to fit in the same pass, if there is one (they need the same data fields as ``recipe``,
            or none). Only for a :class:`OnePassRecipe` or a :class:`QCRecipe`.
        accumulator_dtype: The precision of the accumulators of a new fit; by default float64, but float32 on MPS.
        **build_kwargs: Passed to ``recipe.build_module`` when a new module is fit.
    """
    trained = find_trained(cdata, recipe)
    if trained is not None:
        fitted_for = _recipe_of(trained)
        assert fitted_for is not None
        if isinstance(recipe, OnePassRecipe) and _serve_rank(recipe, fitted_for) == 2:
            trained = _rescaled(cdata, recipe, trained)
            cdata.trained_modules[recipe.key() if key_added is None else key_added] = trained
        elif key_added is not None:
            cdata.trained_modules[key_added] = trained
        return trained

    if isinstance(recipe, (OnePassRecipe, QCRecipe)):
        return _fit_onepass_recipes(cdata, recipe, accelerator, key_added, also, accumulator_dtype)
    if also:
        raise ValueError("Other recipes can be fit in the same pass only with a OnePassRecipe or a QCRecipe.")

    if accumulator_dtype is None:
        accumulator_dtype = accumulator_dtype_for(accelerator)
    onepass_recipe = recipe.onepass_recipe()
    onepass = fit_or_reuse(cdata, onepass_recipe, accelerator, accumulator_dtype=accumulator_dtype).module.model
    assert isinstance(onepass, OnePassMeanVarStd)
    module = recipe.build_module(cdata, onepass=onepass, accumulator_dtype=accumulator_dtype, **build_kwargs)
    return _fit(
        cdata,
        module,
        accelerator,
        recipe.batch_keys(),
        key=recipe.key() if key_added is None else key_added,
        config={"recipe": recipe},
    )
