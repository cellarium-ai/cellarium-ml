# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

"""
The groups of the cells by the values of one or several ``obs`` columns, for the api functions that take a
``batch_key`` that can be a list of columns (see :func:`resolve_batch_key`).
"""

from typing import Any

import numpy as np

from cellarium.ml.api import _sampling
from cellarium.ml.api._datamodule_context import check_batch_key
from cellarium.ml.api.cellariumdata import CellariumData

# the batches of a recipe: an obs column, or several (whose combinations of values make the batches), or none
BatchKey = str | tuple[str, ...] | None
BatchGroups = tuple[tuple[str, ...], ...] | None


class Groups:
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
                    "Give those cells a value (e.g. a category of their own), or leave them out (use a view of the "
                    "other cells)."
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


def batch_key_columns(batch_key: Any) -> tuple[str, ...]:
    """The ``obs`` columns of ``batch_key`` (one column, or a list of them), checked to be named and not repeated."""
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


def resolve_batch_key(cdata: CellariumData, batch_key: Any) -> tuple[BatchKey, BatchGroups]:
    """
    The ``batch_key`` and ``batch_groups`` of a recipe for the ``batch_key`` an api function was given: ``None`` for
    none; the column itself for one column (or a list of one), as a single column has always been keyed; and for
    several columns, the tuple of them and the combinations of their values that the cells have (as strings), sorted
    by the values of the columns, the first column first. Each column must be a categorical ``obs`` column of the data
    (see :func:`~cellarium.ml.api._datamodule_context.check_batch_key`), and with several columns every cell needs a
    value in each.

    Raises:
        ValueError: If a column is not a categorical ``obs`` column of the data, if the columns are repeated, or if
            with several columns a cell has no value in one of them.
    """
    if batch_key is None:
        return None, None
    keys = batch_key_columns(batch_key)
    for key in keys:
        check_batch_key(cdata.datamodule, key)
    if len(keys) == 1:
        return keys[0], None
    groups = Groups(cdata, keys)
    return keys, tuple(groups.labels(groups.sorted_order()))
