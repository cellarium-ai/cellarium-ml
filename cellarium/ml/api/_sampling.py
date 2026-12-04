# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

"""
The numpy core of :meth:`~cellarium.ml.api.CellariumData.sample_per_group` and
:meth:`~cellarium.ml.api.CellariumData.count_per_group`: the groups of the cells by the values of some columns, the
random priorities of the cells, and the cells of lowest priority in each group.

The columns are combined as integer codes, and only the combinations of values that some cell has become groups, so the
number of groups is at most the number of cells, however many values each column has (unlike
``pandas.DataFrame.groupby`` on categorical columns with ``observed=False``, which makes a group for every combination
of the categories).
"""

from typing import Any

import numpy as np
import pandas as pd

_MAX_RADIX = 1 << 62  # the combined codes of the columns are kept below this, to stay clear of int64 overflow
_PRIORITY_SHIFT = 11  # priority >> 11 has 53 bits, which a float64 threshold compares exactly
_PRIORITY_RANGE = float(1 << (64 - _PRIORITY_SHIFT))
_MARGIN_SDS = 6.0  # the threshold of a group is this many standard deviations above its n-th lowest priority


def column_codes(values: pd.Series) -> tuple[np.ndarray, Any]:
    """
    ``values`` as int64 codes (``-1`` for a missing value) and what the codes stand for: the
    :class:`pandas.CategoricalDtype` of a categorical column (its codes are taken as they are, so no value is
    compared), or else the distinct values, as a pandas array (found with :func:`pandas.factorize`).
    """
    if isinstance(values.dtype, pd.CategoricalDtype):
        return values.cat.codes.to_numpy().astype(np.int64), values.dtype
    codes, uniques = pd.factorize(values)
    return np.asarray(codes, dtype=np.int64), pd.array(uniques)


def n_values(labels: Any) -> int:
    """The number of values that the codes of a column (see :func:`column_codes`) stand for."""
    return len(labels.categories) if isinstance(labels, pd.CategoricalDtype) else len(labels)


def values_of(codes: np.ndarray, labels: Any) -> Any:
    """The values with ``codes`` (``-1``: missing) of a column (see :func:`column_codes`). A categorical column's
    keeps only the categories that are among them."""
    if isinstance(labels, pd.CategoricalDtype):
        return pd.Categorical.from_codes(codes, dtype=labels).remove_unused_categories()
    return labels.take(codes, allow_fill=True)


def group_ids(codes: list[np.ndarray], sizes: list[int]) -> np.ndarray:
    """
    The group of each cell, from the codes of its values in some columns (``codes[i]`` from ``0`` to ``sizes[i] - 1``,
    ``-1`` for a missing value, which is a value of its own): ``0, 1, ...`` in the order in which the cells first have
    each combination of values.
    """
    key: np.ndarray | None = None
    radix = 1
    for column_codes_, size in zip(codes, sizes):
        column = np.where(column_codes_ < 0, size, column_codes_).astype(np.int64)  # a missing value is the last one
        if key is None:
            key, radix = column, size + 1
            continue
        if radix > _MAX_RADIX // (size + 1):  # make the key dense again, so that the next column fits
            key, uniques = pd.factorize(key)
            radix = len(uniques)
        key = key * (size + 1) + column
        radix *= size + 1
    if key is None:
        raise ValueError("Group the cells by at least one column.")
    ids, _ = pd.factorize(key)  # numbered in the order of their first cells
    return np.asarray(ids, dtype=np.int64)


def group_ids_of_columns(columns: list[tuple[np.ndarray, Any]]) -> np.ndarray:
    """:func:`group_ids` of columns given as ``(codes, labels)`` (see :func:`column_codes`)."""
    return group_ids([codes for codes, _ in columns], [n_values(labels) for _, labels in columns])


def _run_starts(values: np.ndarray) -> np.ndarray:
    """The positions where the runs of equal consecutive ``values`` start."""
    if len(values) == 0:
        return np.empty(0, dtype=np.int64)
    return np.flatnonzero(np.r_[True, values[1:] != values[:-1]])


def first_cells(ids: np.ndarray) -> np.ndarray:
    """The position of the first cell of each group, for groups numbered in the order of their first cells (as
    :func:`group_ids` numbers them)."""
    # the running maximum is the groups so far: where it changes is the first cell of a group
    return _run_starts(np.maximum.accumulate(ids)) if len(ids) else np.empty(0, dtype=np.int64)


def _splitmix64(z: np.ndarray) -> np.ndarray:
    """The splitmix64 finalizer, which maps uint64 values one to one to well-mixed ones (wrapping arithmetic)."""
    z = z + np.uint64(0x9E3779B97F4A7C15)
    z ^= z >> np.uint64(30)
    z *= np.uint64(0xBF58476D1CE4E5B9)
    z ^= z >> np.uint64(27)
    z *= np.uint64(0x94D049BB133111EB)
    z ^= z >> np.uint64(31)
    return z


def cell_priorities(cell_ids: np.ndarray, seed: int) -> np.ndarray:
    """
    The random priority of each cell (uint64), a hash of its ID and ``seed``: the same for a cell wherever it is, so
    that a cell has the same priority in the data and in a view of it.
    """
    mixed_seed = _splitmix64(np.array([seed % (1 << 64)], dtype=np.uint64))[0]
    return _splitmix64(np.asarray(cell_ids, dtype=np.int64).view(np.uint64) ^ mixed_seed)


def lowest_per_group(ids: np.ndarray, priorities: np.ndarray, n: int) -> np.ndarray:
    """
    The positions (sorted) of the ``n`` cells of lowest priority in each group (all the cells of a group of at most
    ``n``), ties broken by position.

    Only the cells of groups of more than ``n`` are sorted, and of those only the candidates: the cells whose
    priority is below a threshold for their group well above where its ``n``-th lowest priority is expected (the
    priorities are uniformly distributed). A group that has fewer than ``n`` candidates (which almost never happens)
    has all its cells as candidates, so the result is exact.
    """
    sizes = np.bincount(ids)
    capped = sizes > n
    capped_cell = capped[ids]
    # the n-th lowest of s uniform priorities is about n / s, with a standard deviation of about sqrt(n) / s
    fraction = np.minimum(1.0, (n + _MARGIN_SDS * np.sqrt(n) + 10.0) / np.maximum(sizes, 1))
    threshold = np.ceil(fraction * _PRIORITY_RANGE)
    candidate = capped_cell & ((priorities >> np.uint64(_PRIORITY_SHIFT)) < threshold[ids])
    short = capped & (np.bincount(ids[candidate], minlength=len(sizes)) < n)
    if short.any():
        candidate |= short[ids]
    candidates = np.flatnonzero(candidate)
    del candidate
    # sorted by group, and in each group by priority and then by position (both sorts are stable)
    by_priority = np.argsort(priorities[candidates], kind="stable")
    candidates = candidates[by_priority]
    candidates = candidates[np.argsort(ids[candidates], kind="stable")]
    starts = _run_starts(ids[candidates])
    rank = np.arange(len(candidates), dtype=np.int64)
    rank -= np.repeat(starts, np.diff(np.append(starts, len(candidates))))
    kept = np.concatenate([np.flatnonzero(~capped_cell), candidates[rank < n]])
    return np.sort(kept)
