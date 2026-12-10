# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

from collections.abc import Sequence
from dataclasses import replace
from typing import Any, Literal

import anndata
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from cellarium.ml.api import _sampling
from cellarium.ml.api._data_transforms import (
    OnePassRecipe,
    _gb,
    find_trained,
    fit_or_reuse,
    for_genes,
    memory_available,
)
from cellarium.ml.api._datamodule_context import check_batch_key
from cellarium.ml.api._features import feature_mask
from cellarium.ml.api.cellariumdata import CellariumData
from cellarium.ml.api.utils import anndata_frame, release_unused_memory
from cellarium.ml.models import OnePassMeanVarStd

# the eps of the z-scoring, added to the standard deviation of each gene
_ZSCORE_EPS = 1e-4

# the precision of the accumulators, on every device: sums of counts are exact up to 2**24 (see `pseudobulk`)
_ACCUMULATOR_DTYPE: Literal["float32"] = "float32"

# the rows of the sums that are made into a sparse matrix at a time (as dense float32 of all the features)
_CHUNK_BYTES = 2**28


class _Groups:
    """
    The groups of the cells by the values of the ``obs`` columns ``keys``, read from ``obs`` (not from the counts):
    each cell's group (``ids``, numbered in the order of the groups' first cells), the first cell of each group, and
    the codes of the columns.
    """

    def __init__(self, cdata: CellariumData, keys: tuple[str, ...]):
        self.keys = keys
        _, self.columns, _ = cdata._group_codes(list(keys), dropna=False)
        for key, (codes, _) in zip(keys, self.columns):
            n_missing = int((codes < 0).sum())
            if n_missing:
                raise ValueError(
                    f"The batch column obs[{key!r}] has no value for {n_missing} cells, but every cell needs a group. "
                    "Give those cells a value (e.g. a category of their own), or leave them out (pseudobulk a view "
                    "of the other cells)."
                )
        self.ids = _sampling.group_ids_of_columns(self.columns)
        self.first = _sampling.first_cells(self.ids)
        self.sizes = np.bincount(self.ids, minlength=len(self.first))

    def labels(self, groups: np.ndarray) -> list[tuple[str, ...]]:
        """The values of the columns ``keys`` of the ``groups``, as strings."""
        values = [
            np.asarray(_sampling.values_of(codes[self.first[groups]], labels)).astype(str)
            for codes, labels in self.columns
        ]
        return list(zip(*values))

    def sorted_order(self) -> np.ndarray:
        """The groups sorted by the values of the columns, the first column first (by their category order)."""
        return np.lexsort([codes[self.first] for codes, _ in reversed(self.columns)])


def pseudobulk(
    cdata: CellariumData,
    batch_key: str | Sequence[str],
    normalize_total: bool = False,
    log1p: bool = False,
    zscore: bool = False,
    variance: bool = False,
    min_cells: int = 1,
    genes_included: Any = None,
    obs_columns: Sequence[str] | None = None,
    accelerator: Literal["cpu", "mps", "cuda", "auto"] = "auto",
) -> anndata.AnnData:
    """
    Pseudobulk the cells: the summed counts of each group of cells with the same values of the ``obs`` column(s)
    ``batch_key`` (for example the samples of each cell type with ``batch_key=["donor", "cell_type"]``), or, with
    ``normalize_total`` or ``log1p``, the mean of their normalized or log1p expression; and, if asked for, the standard
    deviation of the values of the cells of each group. They are computed with :class:`OnePassMeanVarStd`.

    The groups are the combinations of values that at least ``min_cells`` cells have, so groups without cells are
    left out. The ``obs`` of the result has the columns ``batch_key`` and, by default, every other ``obs`` column that
    has one value in each group (such as the condition or the sex of a donor), for the design matrix of a differential
    expression analysis.

    The statistics are accumulated (in float32, on every device) in one ``(groups, genes)`` array of sums of the values
    (the raw counts, or the normalized or log1p values), and one more for the variances. If these fit in half the
    memory available (the other half is for the result), and in the GPU if the pass runs on one, they are computed in
    one pass over the data, unless an earlier call (of this or another api function) has already computed them, and
    they are stored in ``cdata.trained_modules`` (as ``"onepass_raw_sums_grouped_by_<batch_key>"`` for the counts, for
    example, with the columns of ``batch_key`` joined by ``+``). Else they are computed for as many features as fit in
    each pass over the data, and not stored. The ``obs`` columns are read too (as integer codes, one column at a time),
    but not the counts.

    Args:
        cdata: :class:`CellariumData` instance containing the data.
        batch_key: The categorical ``obs`` column, or columns, defining the groups. Every cell needs a value in each.
        normalize_total: Whether the result is the mean of the counts normalized to 10,000 per cell
            (:class:`NormalizeTotal`) rather than the sum of the counts.
        log1p: Whether the result is the mean of the log1p of the counts (:class:`Log1p`, after ``normalize_total`` if
            both are set) rather than the sum of the counts.
        zscore: Whether to z-score genes (using the mean and standard deviation of all the cells, after
            ``normalize_total``/``log1p``) before computing the per-group mean and standard deviation. Z-scoring is a
            linear map of each gene, so the statistics of the z-scored values follow from those of the values: no
            further pass. Needs a mean or a standard deviation (``normalize_total``, ``log1p`` or ``variance``).
        variance: Whether to compute the standard deviation of the values of the cells of each group (of their
            counts, if they are neither normalized nor log1p transformed), which takes one more ``(groups, genes)``
            array.
        min_cells: The fewest cells that a group may have; smaller groups are left out.
        genes_included: The features to pseudobulk (all of them, or the gene features with ``normalize_total``, by
            default): a boolean mask over the features, feature names, or the name of a boolean column of ``var``
            or ``var_computed``. With ``normalize_total``, each cell is normalized by its total of these features.
        obs_columns: The ``obs`` columns (or ``obs_computed`` entries) to carry over to the ``obs`` of the result,
            each of which must have one value in each group. ``None`` (the default) carries over every ``obs`` column
            that has one value in each group and leaves out the others; ``[]`` carries over none, and then no ``obs``
            column but ``batch_key`` is read.
        accelerator: The accelerator to use for training, in ["cpu", "mps", "cuda", "auto"].

    Returns:
        An :class:`~anndata.AnnData` with one row per group of cells, ordered by the values of ``batch_key`` (by their
        category order, the first column first):
            - ``X``: without ``normalize_total`` and ``log1p``, the summed raw counts of each group, as a sparse CSR
              matrix: of integers (int32, or int64 if some sum is beyond it) if they all are, else float32. Sums of
              counts are exact up to ``2**24`` (the float32 accumulators hold every integer up to there, and the
              partial sums of nonnegative counts are at most the final sum); beyond, each count added may be rounded
              to the precision of the sum (about 1e-5 relative to the sums of the most expressed genes of groups of a
              million cells, well below their Poisson noise). With ``normalize_total`` or ``log1p``, the mean of the
              normalized or log1p values of each group (z-scored with ``zscore``), as a dense float32 array.
            - ``layers["pseudobulk_std"]``: with ``variance``, the (sample) standard deviation of the values of the
              cells of each group (dense float32; 0 for a group of one cell).
            - ``obs["n_cells"]``: number of cells in each group.
            - ``obs[key]`` for each column of ``batch_key``, and the columns of ``obs_columns``, with their dtypes
              (a categorical column keeps the categories that are in the result), but for strings, which are
              categorical (see :func:`~cellarium.ml.api.utils.anndata_frame`), so that the result can be written to
              h5ad.
            - ``uns["pseudobulk"]``: what ``X`` is (``"X"``, for example ``"sum of the raw counts"`` or
              ``"mean of normalize_total > log1p of the counts"``), the ``batch_key`` and the ``min_cells``.
        The ``obs_names`` are the values of ``batch_key``, joined with ``"_"`` for several columns.

    Raises:
        ValueError: If ``batch_key`` is empty, repeated or not categorical, if a cell has no value in it, if no group
            has ``min_cells`` cells, if a column of ``obs_columns`` has more than one value in some group, or if
            ``zscore`` has nothing to z-score.
        KeyError: If a column of ``obs_columns`` is neither an ``obs`` column nor an ``obs_computed`` entry.
        MemoryError: If the statistics of one feature by group take more memory than there is (see above).

    Note:
        Temporarily mutates ``cdata.datamodule`` (injecting a ``"batch_index_n"`` batch key and
        restricting ``obs_columns_to_validate`` to ``batch_key``) for the duration of the run, and
        restores the original state afterward.
    """
    keys = _batch_key_columns(batch_key)
    transformed = normalize_total or log1p
    if zscore and not (transformed or variance):
        raise ValueError("zscore z-scores the mean or the standard deviation: set normalize_total, log1p or variance.")
    if isinstance(min_cells, bool) or not isinstance(min_cells, (int, np.integer)) or min_cells < 1:
        raise ValueError(f"min_cells must be a positive integer, got {min_cells!r}.")
    for key in keys:
        check_batch_key(cdata.datamodule, key)

    # the groups, sorted by their values; those of fewer than min_cells cells go to the last batch, which is dropped
    groups = _Groups(cdata, keys)
    order = groups.sorted_order()
    kept = order[groups.sizes[order] >= min_cells]
    if len(kept) == 0:
        raise ValueError(f"No group has {min_cells} cells (the largest has {groups.sizes.max()}).")
    n_kept = len(kept)

    # the statistics by group: the sums of the raw counts, or those of the normalized or log1p values (for their means)
    features = None
    if genes_included is not None:
        features = tuple(cdata.var.index[feature_mask(cdata, genes_included, "genes_included")].astype(str))
    recipe = OnePassRecipe(
        normalize_total=normalize_total,
        log1p=log1p,
        batch_key=keys,
        batch_groups=tuple(groups.labels(kept)),
        features=features,
        variance=variance,
    )
    recipe = for_genes(cdata, recipe)
    # the mean and standard deviation of all the cells, for zscore (fit with any mean or standard deviation, which
    # costs one row, so that they can be z-scored later without another pass)
    pooled_recipe = None
    if transformed or variance:
        pooled_recipe = replace(recipe, batch_key=None, batch_groups=None, variance=True)

    # of all the features in one pass if their accumulators fit, else of as many of the features as fit in each pass
    # (whose models are then dropped): the sums as sparse blocks of rows, each made of one piece of columns per pass,
    # and the dense arrays filled in a chunk of columns at a time
    var_names = np.asarray(recipe.var_names_g(cdata))
    n_features = len(var_names)
    row_step = max(1, _CHUNK_BYTES // (4 * n_features))
    counts_blocks: list[list[sp.csr_matrix]] = [[] for _ in range(0, n_kept, row_step) if not transformed]
    dense = {
        name: np.empty((n_kept, n_features), dtype=np.float32)
        for name, wanted in [("X", transformed), ("pseudobulk_std", variance)]
        if wanted
    }
    start = 0
    while start < n_features:
        reserved = len(dense) * n_kept * (n_features - start) * 4  # for the rest of the dense arrays
        stop = start + _features_per_pass(cdata, recipe, n_features - start, reserved, accelerator)
        chunk = None if start == 0 and stop == n_features else tuple(var_names[start:stop].astype(str))
        if chunk is not None:
            print(f"Pseudobulk of the features {start} to {stop - 1} (of {n_features}):")
        chunk_recipe = replace(recipe, computed_features=chunk)
        model, pooled = _fit_in_one_pass(cdata, [chunk_recipe, pooled_recipe], accelerator)
        assert model is not None
        n_cells_b = _checked_cell_counts(model, groups, kept)
        # z = (x - mean_g) / (std_g + eps) for every cell, so the mean of a group is mapped the same way and its
        # standard deviation is divided by the same scale
        shift_g, scale_g = None, None
        if zscore:
            assert pooled is not None
            shift_g, scale_g = pooled.mean_g[start:stop], pooled.std_g[start:stop] + _ZSCORE_EPS
        if transformed:
            dense["X"][:, start:stop] = _scaled(model.batch_mean_bg[:n_kept], shift_g, scale_g)
        else:
            for blocks, piece in zip(counts_blocks, _sparse_counts(model, n_kept, var_names[start:stop], row_step)):
                blocks.append(piece)
        if variance:
            dense["pseudobulk_std"][:, start:stop] = _scaled(model.batch_var_bg[:n_kept].sqrt(), None, scale_g)
        if chunk is not None:  # the statistics of a chunk are not kept
            cdata.trained_modules.pop(chunk_recipe.key(), None)
            del model
            release_unused_memory()
        start = stop
    x = dense.pop("X") if transformed else _stacked_rows(counts_blocks, n_features)

    obs = _obs(cdata, groups, kept, obs_columns)
    obs.insert(0, "n_cells", n_cells_b[:n_kept])
    labels = obs[list(keys)].astype(str)
    names = labels.iloc[:, 0] if len(keys) == 1 else labels.apply("_".join, axis=1)
    # not named after a column of batch_key, which has the same values as a column of its own: anndata does not write
    # an index named as a column with values of another dtype
    obs.index = pd.Index(names.to_numpy())

    steps = [*(["normalize_total"] if normalize_total else []), *(["log1p"] if log1p else [])]
    contents = f"mean of {' > '.join(steps)} of the counts" if transformed else "sum of the raw counts"
    result = anndata.AnnData(
        X=x,
        obs=anndata_frame(obs),
        var=anndata_frame(cdata.var.loc[var_names]),  # in the order of the statistics
        layers=dense,
        uns={
            "pseudobulk": {
                "X": contents + (", z-scored" if zscore and transformed else ""),
                "batch_key": list(keys),
                "min_cells": int(min_cells),
            }
        },
    )
    if not result.obs_names.is_unique:
        result.obs_names_make_unique()
    return result


def _fit_in_one_pass(
    cdata: CellariumData, recipes: list[OnePassRecipe | None], accelerator: Any
) -> list[OnePassMeanVarStd | None]:
    """
    The models of the ``recipes`` (``None`` for ``None``), with those that are not fit yet fit in one pass (with
    float32 accumulators).
    """
    wanted = [recipe for recipe in recipes if recipe is not None]
    missing = [recipe for recipe in wanted if find_trained(cdata, recipe) is None]
    if missing:  # (the recipes with batches come first, and those without need no data fields)
        fit_or_reuse(cdata, missing[0], accelerator, also=missing[1:], accumulator_dtype=_ACCUMULATOR_DTYPE)
    models: list[OnePassMeanVarStd | None] = []
    for recipe in recipes:
        model = None if recipe is None else fit_or_reuse(cdata, recipe, accelerator).module.model
        assert model is None or isinstance(model, OnePassMeanVarStd)
        models.append(model)
    return models


def _features_per_pass(
    cdata: CellariumData, recipe: OnePassRecipe, n_left: int, reserved: int, accelerator: Any
) -> int:
    """
    How many of the ``n_left`` features the next pass computes the statistics ``recipe`` (by group) of: all of them if
    those of all the features are fit already, else as many as their accumulators fit in. That is in half the memory of
    the host available beyond ``reserved`` bytes (the other half is for the result they make), and in 90% of that of
    the GPU, if the pass runs on one.

    Raises:
        MemoryError: If the accumulators of one feature do not fit.
    """
    if find_trained(cdata, recipe) is not None:
        return n_left
    per_feature = recipe.accumulator_bytes(cdata, _ACCUMULATOR_DTYPE) / len(recipe.var_names_g(cdata))
    host, *gpus = memory_available(accelerator).values()
    budget = min([(host - reserved) / 2, *(0.9 * n_bytes for n_bytes in gpus)])
    n_features = int(max(budget, 0) // per_feature)
    if n_features == 0:
        raise MemoryError(
            f"The statistics of one feature by group take {_gb(per_feature)}, but there is {_gb(max(budget, 0))} for "
            f"them (half the memory of the host available beyond {_gb(reserved)} for the dense arrays of the result, "
            "and 90% of that of the GPU). To need less: fewer groups (min_cells), no variances (variance=False), or "
            "neither normalize_total nor log1p (sparse sums rather than dense means)."
        )
    return min(n_left, n_features)


def _checked_cell_counts(model: OnePassMeanVarStd, groups: _Groups, kept: np.ndarray) -> np.ndarray:
    """The number of cells of each batch of ``model``, checked against the sizes of the groups ``kept`` and the rest."""
    n_cells_b = model.x_size_b.cpu().numpy()
    n_left_out = groups.sizes.sum() - groups.sizes[kept].sum()
    if not np.array_equal(n_cells_b, np.append(groups.sizes[kept], n_left_out)):
        raise RuntimeError(
            f"The groups of the cells by {list(groups.keys)} in obs do not match those read with the counts. Are the "
            "categories of the columns the same in every file of the data?"
        )
    return n_cells_b


def _scaled(x_bg: torch.Tensor, shift_g: torch.Tensor | None, scale_g: torch.Tensor | None) -> np.ndarray:
    """``(x_bg - shift_g) / scale_g`` (without the shift or the scale if they are ``None``), as a numpy array."""
    if shift_g is not None:
        x_bg = x_bg - shift_g
    if scale_g is not None:
        x_bg = x_bg / scale_g
    return x_bg.cpu().numpy()


def _batch_key_columns(batch_key: Any) -> tuple[str, ...]:
    if isinstance(batch_key, str):
        keys: tuple[str, ...] = (batch_key,)
    elif batch_key is None:
        keys = ()
    else:
        keys = tuple(batch_key)
    if not keys or not all(isinstance(key, str) and key for key in keys):
        raise ValueError(f"batch_key must be an obs column, or a list of them, to group by. Got {batch_key!r}.")
    if len(set(keys)) != len(keys):
        raise ValueError(f"The columns of batch_key are repeated: {list(keys)}.")
    return keys


def _sparse_counts(model: OnePassMeanVarStd, n_rows: int, var_names: np.ndarray, row_step: int) -> list[sp.csr_matrix]:
    """
    The sums of the first ``n_rows`` batches of ``model`` and the features ``var_names``, as CSR matrices of
    ``row_step`` rows each (in the precision of the sums).
    """
    columns = pd.Index(np.asarray(model.var_names_g)).get_indexer(var_names)
    assert (columns >= 0).all()
    columns_t = torch.as_tensor(columns, device=model.x_sum_bg.device)
    return [
        sp.csr_matrix(model.x_sum_bg[start : min(start + row_step, n_rows)].index_select(1, columns_t).cpu().numpy())
        for start in range(0, n_rows, row_step)
    ]


def _stacked_rows(blocks: list[list[sp.csr_matrix]], n_columns: int) -> sp.csr_matrix:
    """
    The CSR matrix of the row ``blocks``, each given as its pieces of consecutive columns: of integers (int32, or int64
    if some value is beyond it) if they all are, else float32. The pieces are released from ``blocks`` as they are
    copied.

    The arrays of the result are allocated up front and filled a block at a time, as the pieces are released (and their
    memory given back to the system, see :func:`release_unused_memory`): the system gives a page of memory to an array
    when it is first written, so the result takes the memory that the pieces give back, and the whole takes about the
    memory of the result rather than twice that (as stacking the pieces would).
    """
    int32_max = np.iinfo(np.int32).max
    n_values = sum(piece.nnz for pieces in blocks for piece in pieces)
    integral = all(np.array_equal(piece.data, np.rint(piece.data)) for pieces in blocks for piece in pieces)
    largest = max((np.abs(piece.data).max() for pieces in blocks for piece in pieces if piece.nnz), default=0)
    dtype = np.float32 if not integral else np.int32 if largest <= int32_max else np.int64
    index_dtype = np.int32 if max(n_values, n_columns) <= int32_max else np.int64
    n_rows = sum(pieces[0].shape[0] for pieces in blocks)
    data = np.empty(n_values, dtype=dtype)
    indices = np.empty(n_values, dtype=index_dtype)
    indptr = np.zeros(n_rows + 1, dtype=index_dtype)
    row = position = 0
    for i in range(len(blocks)):
        block = blocks[i][0] if len(blocks[i]) == 1 else sp.hstack(blocks[i], format="csr")
        blocks[i] = []
        end = position + block.nnz
        data[position:end] = block.data
        indices[position:end] = block.indices
        indptr[row + 1 : row + 1 + block.shape[0]] = position + block.indptr[1:]
        row, position = row + block.shape[0], end
        del block
        release_unused_memory()
    return sp.csr_matrix((data, indices, indptr), shape=(n_rows, n_columns))


def _obs(cdata: CellariumData, groups: _Groups, kept: np.ndarray, obs_columns: Sequence[str] | None) -> pd.DataFrame:
    """
    The columns of the groups ``kept``: those of ``groups.keys``, and the ``obs_columns`` (or, if ``None``, the obs
    columns that have one value in each of these groups).
    """
    firsts = groups.first[kept]
    columns: dict[str, Any] = {
        key: _sampling.values_of(codes[firsts], labels) for key, (codes, labels) in zip(groups.keys, groups.columns)
    }
    explicit = obs_columns is not None
    if obs_columns is None:
        names = [name for name in cdata.obs.columns if name not in groups.keys and name != "n_cells"]
    else:
        names = list(obs_columns)
        if len(set(names)) != len(names):
            raise ValueError(f"The obs_columns are repeated: {names}.")
        if "n_cells" in names:
            raise ValueError("obs_columns cannot have 'n_cells': the result has the size of each group there.")
        names = [name for name in names if name not in groups.keys]
    if not names:
        return pd.DataFrame(columns)
    obs_names = set(cdata.obs.columns)
    cdata.obs.localize([name for name in names if name in obs_names])  # in one pass, not one for each column
    in_kept = np.zeros(len(groups.first), dtype=bool)
    in_kept[kept] = True
    in_kept_n = in_kept[groups.ids]
    for name in names:
        _, [(codes, labels)], _ = cdata._group_codes([name], dropna=False)
        # a group has one value if each of its cells has that of the group's first cell (a missing value included)
        varies = (codes != codes[groups.first][groups.ids]) & in_kept_n
        if varies.any():
            if explicit:
                group = groups.labels(groups.ids[np.flatnonzero(varies)[:1]])[0]
                raise ValueError(
                    f"The column {name!r} has more than one value in some groups, for example the group "
                    f"{dict(zip(groups.keys, group))}, so it cannot be carried over to the pseudobulk."
                )
            continue
        columns[name] = _sampling.values_of(codes[firsts], labels)
    return pd.DataFrame(columns)
