# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

"""
Context managers for temporarily mutating a :class:`CellariumAnnDataDataModule`, used by
``api/tools`` and ``api/preprocessing`` functions that need to inject batch information or
restrict validation/train-val splits for the duration of a single training run.
"""

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd

from cellarium.ml import CellariumAnnDataDataModule
from cellarium.ml.api._view_collections import unwrap_collection
from cellarium.ml.data import DistributedAnnDataCollection
from cellarium.ml.utilities.core import train_val_split
from cellarium.ml.utilities.data import AnnDataField, batch_categories_to_codes

if TYPE_CHECKING:
    from cellarium.ml.api.cellariumdata import CellariumData


def check_batch_key(datamodule: CellariumAnnDataDataModule, batch_key: str, arg_name: str = "batch_key") -> None:
    """
    Check that ``batch_key`` is a categorical ``obs`` column of the data, from the schema of the data (deltacells) or
    the first h5ad file, without reading its values, so that a wrong column fails at once with a clear error rather
    than in a worker of the dataloader. (Missing values are found as the cells are read, see
    :func:`~cellarium.ml.utilities.data.batch_categories_to_codes`.)

    Raises:
        ValueError: If ``batch_key`` is not an ``obs`` column of the data, or is not categorical.
    """
    if not datamodule.obs_is_categorical(batch_key):
        raise ValueError(
            f"{arg_name} {batch_key!r} is not a categorical obs column, but a batch column must be categorical in the "
            f"data: e.g. adata.obs[{batch_key!r}] = adata.obs[{batch_key!r}].astype('category') before writing the "
            "h5ad files (with the same categories in every file), or before making the deltacells dataset."
        )


def batch_index_field(batch_key: str) -> AnnDataField:
    """The field ``batch_index_n`` of the codes of the categorical batch column ``batch_key`` (see
    :func:`check_batch_key`)."""
    return AnnDataField(attr="obs", key=batch_key, convert_fn=batch_categories_to_codes)


@dataclass(frozen=True)
class GroupCodes:
    """
    The ``convert_fn`` of the field of :func:`group_index_field`: the position in ``groups`` of each cell's combination
    of the values (as strings) of the ``obs`` columns ``keys``, or ``len(groups)`` for a cell whose combination is not
    one of them (a group that is left out, or a missing value). It can be pickled, for the workers of a dataloader
    and for saved sessions.
    """

    keys: tuple[str, ...]
    groups: tuple[tuple[str, ...], ...]

    @cached_property
    def index(self) -> pd.MultiIndex:
        return pd.MultiIndex.from_tuples(self.groups, names=list(self.keys))

    def __call__(self, obs: pd.DataFrame) -> np.ndarray:
        values = pd.MultiIndex.from_arrays([obs[key].astype(str) for key in self.keys], names=list(self.keys))
        codes = self.index.get_indexer(values)
        return np.where(codes < 0, len(self.groups), codes).astype(np.int32)

    def __getstate__(self) -> dict:
        state = dict(self.__dict__)
        state.pop("index", None)  # rebuilt where it is used
        return state


def group_index_field(keys: tuple[str, ...], groups: tuple[tuple[str, ...], ...]) -> AnnDataField:
    """
    The field ``batch_index_n`` of the position, in ``groups``, of each cell's combination of the values (as strings)
    of the categorical ``obs`` columns ``keys``, and ``len(groups)`` for the other cells (see :class:`GroupCodes`).
    """
    return AnnDataField(attr="obs", key=list(keys), convert_fn=GroupCodes(keys=keys, groups=groups))


@dataclass(frozen=True, eq=False)
class CellValuesField:
    """
    A batch field of values held in memory, one row per cell of the data, such as ``obs_computed`` entries, which are
    not in the files of the cells. It is read by the position of each cell, so only the datasets that know the
    positions of the cells they read put it into the batch: those of
    :func:`~cellarium.ml.api.cellariumdata.full_coverage_training` and :meth:`CellariumData.predict_batches`.

    Args:
        names: The names of the columns of ``values``.
        values: ``(n_cells, len(names))``, in the order of the cells of the data; or ``(n_cells,)`` for one name, which
            puts ``(n,)`` values into the batches.
    """

    names: tuple[str, ...]
    values: np.ndarray = field(repr=False)

    def at(self, positions: np.ndarray) -> np.ndarray:
        """The rows of the cells at ``positions``."""
        return self.values[positions]

    def __call__(self, adata: Any) -> np.ndarray:
        raise RuntimeError(
            f"The values {list(self.names)} are read by the positions of the cells, which only the passes that read "
            "every cell (full_coverage_training) and predict_batches know."
        )


def cell_values_field(cdata: "CellariumData", names: Sequence[str]) -> CellValuesField:
    """
    The numeric ``obs`` columns or ``obs_computed`` entries ``names`` of the cells of ``cdata``, as a
    :class:`CellValuesField` of float64 values (a missing value is ``NaN``). A name that is both an ``obs`` column and
    an ``obs_computed`` entry is an error, as in :meth:`CellariumData.groupby`.

    Raises:
        KeyError: If a name is neither an ``obs`` column nor an ``obs_computed`` entry.
        ValueError: If a name is ambiguous, or its values are not numeric.
    """
    names = tuple(names)
    columns = []
    for name, values in zip(names, cdata._cell_columns(names)):
        if not (pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values)):
            raise ValueError(f"'{name}' must be numeric, but its dtype is {values.dtype}.")
        columns.append(values.to_numpy(dtype=np.float64, na_value=np.nan))
    return CellValuesField(names=names, values=np.stack(columns, axis=1) if columns else np.zeros((cdata.n_obs, 0)))


@contextmanager
def temporary_batch_keys(
    datamodule: CellariumAnnDataDataModule,
    extra_batch_keys: Mapping[str, AnnDataField | CellValuesField],
) -> Iterator[None]:
    """
    Temporarily merge ``extra_batch_keys`` into ``datamodule.batch_keys`` for the duration of the
    ``with`` block, and restrict ``obs_columns_to_validate`` to the ``obs`` columns referenced by
    those fields. Restores the original ``batch_keys`` entries and ``obs_columns_to_validate`` on
    exit, even if the block raises.

    Args:
        datamodule: The datamodule to mutate.
        extra_batch_keys: Mapping of batch key name to :class:`AnnDataField`, merged into
            ``datamodule.batch_keys``. Names already present in ``datamodule.batch_keys`` are
            restored to their original field afterward rather than removed.
    """
    dadc = unwrap_collection(datamodule.dadc)  # the cells of a view are read, and validated, by its source
    # only h5ad collections validate the obs columns of each file they read
    h5ad_dadc = dadc if isinstance(dadc, DistributedAnnDataCollection) else None

    original_fields = {name: datamodule.batch_keys.get(name) for name in extra_batch_keys}
    if h5ad_dadc is not None:
        original_obs_columns_to_validate = h5ad_dadc.obs_columns_to_validate
        original_schema_obs_columns_to_validate = h5ad_dadc.schema.obs_columns_to_validate

    obs_columns_to_validate: list[str] = []
    for batch_field in extra_batch_keys.values():
        if not isinstance(batch_field, AnnDataField) or batch_field.attr != "obs" or batch_field.key is None:
            continue
        keys = batch_field.key if isinstance(batch_field.key, list) else [batch_field.key]
        for key in keys:
            if key not in obs_columns_to_validate:
                obs_columns_to_validate.append(key)

    try:
        # a CellValuesField stands in for an AnnDataField: the datasets that know the cells' positions read it
        datamodule.batch_keys.update(cast(Mapping[str, AnnDataField], extra_batch_keys))
        if h5ad_dadc is not None:
            # mutate the schema object in place: LazyAnnData instances hold a reference to this exact
            # object, so reassigning `dadc.schema` (a new object) would not affect already-constructed shards
            h5ad_dadc.obs_columns_to_validate = obs_columns_to_validate
            h5ad_dadc.schema.obs_columns_to_validate = obs_columns_to_validate
        else:
            # e.g. deltacells: make the new obs columns local before any worker needs them
            datamodule.prepare_data()
        yield
    finally:
        for name, original_field in original_fields.items():
            if original_field is None:
                datamodule.batch_keys.pop(name, None)
            else:
                datamodule.batch_keys[name] = original_field
        if h5ad_dadc is not None:
            h5ad_dadc.obs_columns_to_validate = original_obs_columns_to_validate
            h5ad_dadc.schema.obs_columns_to_validate = original_schema_obs_columns_to_validate


@contextmanager
def temporary_val_split(
    datamodule: CellariumAnnDataDataModule,
    val_size: float | int | None,
    train_size: float | int | None = None,
) -> Iterator[None]:
    """
    Temporarily set ``datamodule.n_train``/``datamodule.n_val`` via :func:`train_val_split` for the
    duration of the ``with`` block, restoring the originals on exit, even if the block raises.
    """
    original_n_train = datamodule.n_train
    original_n_val = datamodule.n_val
    try:
        datamodule.n_train, datamodule.n_val = train_val_split(
            len(datamodule.dadc), train_size=train_size, val_size=val_size
        )
        yield
    finally:
        datamodule.n_train = original_n_train
        datamodule.n_val = original_n_val
