# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch

from cellarium.ml.api._data_transforms import OnePassRecipe, SeuratV3Recipe, fit_or_reuse, for_genes
from cellarium.ml.api._features import feature_mask
from cellarium.ml.api._groups import resolve_batch_key
from cellarium.ml.api.cellariumdata import CellariumData
from cellarium.ml.models import HVGSeuratV3, OnePassMeanVarStd
from cellarium.ml.preprocessing import kotliar_compute_highly_variable_genes, seurat_compute_highly_variable_genes


def _included_genes(cdata: CellariumData, genes_included: Any) -> np.ndarray:
    """The genes to select from (a mask over ``cdata.var``): ``genes_included``, or all the gene features."""
    is_gene = cdata.gene_feature_mask
    if genes_included is None:
        return is_gene.copy()
    included = feature_mask(cdata, genes_included, "genes_included")
    if (included & ~is_gene).any():
        raise ValueError(
            f"genes_included has features that are not genes, for example "
            f"{cdata.var.index[included & ~is_gene][:5].tolist()} (see the feature_type_column of CellariumData)."
        )
    return included


def _aligned_to_features(hvg_df: pd.DataFrame, names: pd.Index) -> pd.DataFrame:
    """
    ``hvg_df`` (of some of the features) with a row for each of the features ``names``, in their order: the features
    that it does not have are not highly variable, are highly variable in no batch, and have missing statistics.
    """
    if hvg_df.index.equals(names):
        return hvg_df
    aligned = hvg_df.reindex(names)
    for column, dtype in hvg_df.dtypes.items():
        if pd.api.types.is_bool_dtype(dtype):
            aligned[column] = aligned[column].fillna(False).astype(bool)
        elif column == "highly_variable_nbatches":
            aligned[column] = aligned[column].fillna(0).astype(dtype)
    return aligned


def highly_variable_genes(
    cdata: CellariumData,
    n_top_genes: int = 4000,
    flavor: Literal["seurat_v3", "seurat", "kotliar"] = "seurat",
    batch_key: str | Sequence[str] | None = None,
    log1p: bool = False,
    normalize_total: bool = True,
    target_count: int = 10_000,
    key_added: str | None = None,
    accelerator: Literal["cpu", "mps", "cuda", "auto"] = "auto",
    genes_included: Any = None,
) -> pd.DataFrame:
    """
    Compute highly variable genes using the specified flavor.

    Args:
        cdata: :class:`CellariumData` instance containing the data.
        n_top_genes: The number of top highly variable genes to select.
        flavor: The flavor of highly variable gene computation to use, in ["seurat_v3", "seurat", "kotliar"].
        batch_key: The categorical ``obs`` column to use for batch-aware computation, or a list of them, whose
            combinations of values that the cells have are the batches (for example ``["assay", "suspension_type"]``,
            the same as one column of the two combined; every cell then needs a value in each). If ``None``, batch
            effects are ignored. Supported when ``flavor`` is ``"seurat_v3"`` or ``"seurat"``; raises ``ValueError``
            if given together with ``"kotliar"``. Injected into ``cdata.datamodule.batch_keys`` as
            ``"batch_index_n"`` for the duration of training. As in scanpy, every batch counts, however few cells it
            has (but ``"seurat_v3"`` leaves out batches of a single cell, which have no variance).
        key_added: A key under which the trained module is also stored in ``cdata.trained_modules``, replacing any
            module already there under that key. A newly trained module is stored under ``key_added`` instead of
            its default key, which names the statistics: for example ``"hvg_seurat_v3"`` (or
            ``"hvg_seurat_v3_by_<batch_key>"``, or ``"hvg_seurat_v3_grouped_by_<a>+<b>"`` for several columns) for
            ``flavor="seurat_v3"`` and ``"onepass_norm1e4"`` (a
            :class:`OnePassMeanVarStd` of the counts normalized to 10,000) for ``"seurat"`` and ``"kotliar"``.
        log1p: Whether to apply log1p transformation before computing HVGs.
        normalize_total: Whether to normalize total counts before computing HVGs.
        target_count: The target count for normalization.
        accelerator: The accelerator to use for training the module, in ["cpu", "mps", "cuda", "auto"].
        genes_included: The genes to select from, as if the others were not in the data, for example to leave out
            the genes that are detected in few cells: a boolean mask over the features (an array, or a boolean
            Series indexed by feature names, such as ``cdata.var_computed["n_cells_nonzero"] >= 10`` after
            :func:`~cellarium.ml.api.preprocessing.calculate_qc_metrics`), feature names, or the name of a boolean
            column of ``var`` or ``var_computed``. They must be gene features. All the gene features by default (all
            the features, unless the data has a ``feature_type_column``). For ``"seurat"`` and ``"kotliar"``, the
            genes are selected from by their statistics, which need no other pass over the data; for
            ``"seurat_v3"``, the LOESS fit is of these genes, and its second epoch (a pass over the data) is
            computed for each set of genes.

    NOTE: sets the :attr:`hvg` property of the datamodule with the boolean mask of highly variable genes.

    Returns:
        A :class:`pandas.DataFrame` with the highly variable genes, with a row for each feature of ``cdata.var``, in
        its order: the features that are not included are not highly variable, and have missing statistics.

    Note:
        The trained models are the statistics of the data, not of the flavor or ``n_top_genes``: a model already
        trained for the same statistics (for example by an earlier call with another ``n_top_genes`` or flavor) is
        reused instead of reading the data again. The ``"seurat"`` and ``"kotliar"`` flavors share a model. The
        first of the two epochs of ``"seurat_v3"`` is the mean and variance of the raw counts
        (``trained_modules["onepass_raw"]``, which :func:`~cellarium.ml.api.tools.cnmf` also uses): if that is
        already computed, ``"seurat_v3"`` reads the data once. A pass that computes a mean and variance computes
        those that other api functions use, too (see :func:`~cellarium.ml.api.preprocessing.pseudobulk`), and the
        per-feature QC metrics (see :func:`~cellarium.ml.api.preprocessing.calculate_qc_metrics`).

        When the data has features that are not genes, the statistics of the normalized counts of ``"seurat"`` and
        ``"kotliar"`` are of the genes, normalized by each cell's gene count.

        When ``batch_key`` is given, temporarily mutates ``cdata.datamodule`` (injecting a
        ``"batch_index_n"`` batch key and restricting ``obs_columns_to_validate`` to ``batch_key``)
        for the duration of training, and restores the original state afterward.
    """
    datamodule = cdata.datamodule

    if flavor not in ["seurat_v3", "seurat", "kotliar"]:
        raise ValueError("Unsupported flavor, choose from ['seurat_v3', 'seurat', 'kotliar']")

    if batch_key is not None and flavor == "kotliar":
        raise ValueError(
            f"batch_key is only supported for flavor='seurat_v3' and flavor='seurat'; "
            f"got flavor={flavor!r} with batch_key={batch_key!r}."
        )
    key, groups = resolve_batch_key(cdata, batch_key)
    names = cdata.var.index
    included = _included_genes(cdata, genes_included)

    if flavor == "seurat_v3":
        genes = None if included.all() else tuple(names[included].astype(str))
        trained = fit_or_reuse(
            cdata,
            SeuratV3Recipe(batch_key=key, genes_included=genes, batch_groups=groups),
            accelerator,
            key_added=key_added,
            n_top_genes=n_top_genes,
        )
        model = trained.module.model
        assert isinstance(model, HVGSeuratV3)
        hvg_df = model._compute_hvg_df(n_top_genes=n_top_genes)
    else:
        onepass = for_genes(
            cdata,
            OnePassRecipe(
                batch_key=key,
                batch_groups=groups,
                log1p=log1p,
                normalize_total=normalize_total,
                target_count=target_count,
            ),
        )
        trained = fit_or_reuse(cdata, onepass, accelerator, key_added=key_added)
        model = trained.module.model
        assert isinstance(model, OnePassMeanVarStd)
        # the genes of the statistics (the gene features, or all the features) that are included
        model_names = np.asarray(model.var_names_g)
        keep = pd.Index(model_names.astype(str)).isin(names[included].astype(str))
        keep_t = torch.as_tensor(keep)
        var_names_g = model_names[keep]
        if flavor == "seurat":
            # go by the batch_key asked for: a module fit with batches also serves a call without
            if key is None:
                hvg_df = seurat_compute_highly_variable_genes(
                    var_names_g=var_names_g,
                    mean_g=model.mean_g[keep_t],
                    var_g=model.var_g[keep_t],
                    n_top_genes=n_top_genes,
                )
            else:
                if groups is None:
                    assert isinstance(key, str)
                    batch_ids = [str(category) for category in datamodule.dadc.obs_categories(key)]
                else:
                    # the last batch, of the cells in none of the groups, has no cells
                    batch_ids = ["_".join(group) for group in groups]
                n_batch = len(batch_ids)
                hvg_df = seurat_compute_highly_variable_genes(
                    var_names_g=var_names_g,
                    mean_g=model.mean_g[keep_t],
                    var_g=model.var_g[keep_t],
                    n_top_genes=n_top_genes,
                    batch_mean_bg=model.batch_mean_bg[:n_batch, keep_t],
                    batch_var_bg=model.batch_var_bg[:n_batch, keep_t],
                    batch_ids=batch_ids,
                )
        else:
            hvg_df = kotliar_compute_highly_variable_genes(
                var_names_g=var_names_g,
                mean_g=model.mean_g[keep_t],
                var_g=model.var_g[keep_t],
                n_top_genes=n_top_genes,
            )
        hvg_df.index = names[names.astype(str).isin(var_names_g.astype(str))]

    hvg_df = _aligned_to_features(hvg_df, names)

    # set the hvg property of CellariumData instance
    cdata.hvg = hvg_df["highly_variable"]

    return hvg_df
