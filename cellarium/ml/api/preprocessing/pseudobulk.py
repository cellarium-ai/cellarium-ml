# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

from typing import Literal

import anndata
import numpy as np
import pandas as pd

from cellarium.ml.api._data_transforms import OnePassRecipe, fit_or_reuse, for_genes
from cellarium.ml.api._datamodule_context import check_batch_key
from cellarium.ml.api.cellariumdata import CellariumData
from cellarium.ml.models import OnePassMeanVarStd

# the eps of the z-scoring, added to the standard deviation of each gene
_ZSCORE_EPS = 1e-4


def pseudobulk(
    cdata: CellariumData,
    batch_key: str,
    normalize_total: bool = False,
    log1p: bool = False,
    zscore: bool = False,
    accelerator: Literal["cpu", "mps", "cuda", "auto"] = "auto",
) -> anndata.AnnData:
    """
    Compute per-group pseudobulk mean and standard deviation using :class:`OnePassMeanVarStd`,
    grouping cells by ``batch_key``.

    The statistics are computed in one pass over the data, unless an earlier call (of this or another api function)
    has already computed them; they are stored as ``cdata.trained_modules["onepass_<preprocessing>_by_<batch_key>"]``.

    Args:
        cdata: :class:`CellariumData` instance containing the data.
        batch_key: The ``obs`` column defining the pseudobulk groups. Injected into
            ``cdata.datamodule.batch_keys`` as ``"batch_index_n"`` for the duration of the pass.
        normalize_total: Whether to apply :class:`NormalizeTotal` (to 10,000 counts per cell) before computing
            statistics.
        log1p: Whether to apply :class:`Log1p` (after ``normalize_total``, if both are set) before
            computing statistics.
        zscore: Whether to z-score genes (using the mean and standard deviation of all the cells, after
            ``normalize_total``/``log1p``) before computing per-group statistics. Z-scoring is a linear map of
            each gene, so the statistics of the z-scored values follow from those of the values: no further pass.
        accelerator: The accelerator to use for training, in ["cpu", "mps", "cuda", "auto"].

    Returns:
        An :class:`~anndata.AnnData` with one row per ``batch_key`` group:
            - ``X`` and ``layers["pseudobulk_mean"]``: per-group mean expression.
            - ``layers["pseudobulk_std"]``: per-group (sample) standard deviation; 0 for a group of one cell.
            - ``obs["n_cells"]``: number of cells contributing to each group.
        Groups with zero cells will have ``NaN`` mean/std.

    Note:
        Temporarily mutates ``cdata.datamodule`` (injecting a ``"batch_index_n"`` batch key and
        restricting ``obs_columns_to_validate`` to ``batch_key``) for the duration of the run, and
        restores the original state afterward.
    """
    if not batch_key:
        raise ValueError("batch_key must be provided; pseudobulk() always groups by a batch_key.")

    datamodule = cdata.datamodule
    check_batch_key(datamodule, batch_key)

    # (counts normalized by each cell's gene count are of the gene features, if the data has others too)
    recipe = for_genes(cdata, OnePassRecipe(normalize_total=normalize_total, log1p=log1p, batch_key=batch_key))
    model = fit_or_reuse(cdata, recipe, accelerator).module.model
    assert isinstance(model, OnePassMeanVarStd)
    group_labels = datamodule.dadc.obs_categories(batch_key)

    mean_bg = model.batch_mean_bg
    std_bg = model.batch_var_bg.sqrt()
    if zscore:
        # z = (x - mean_g) / (std_g + eps) for every cell, so the mean of a group is mapped the same way and its
        # standard deviation is divided by the same scale
        scale_g = model.std_g + _ZSCORE_EPS
        mean_bg = (mean_bg - model.mean_g) / scale_g
        std_bg = std_bg / scale_g

    mean_bg_np = mean_bg.detach().cpu().numpy()
    n_cells_b = model.x_size_b.detach().cpu().numpy().astype(int)

    var = cdata.var[cdata.var.index.isin(np.asarray(model.var_names_g))].copy()

    obs = pd.DataFrame({"n_cells": n_cells_b}, index=pd.Index(group_labels.astype(str), name=batch_key))

    return anndata.AnnData(
        X=mean_bg_np.copy(),
        obs=obs,
        var=var,
        layers={
            "pseudobulk_mean": mean_bg_np.copy(),
            "pseudobulk_std": std_bg.detach().cpu().numpy(),
        },
    )
