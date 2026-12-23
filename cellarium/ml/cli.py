# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

"""
Command line interface for Cellarium ML.
"""

import copy
import io
import os
import sys
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager, redirect_stderr
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache
from operator import attrgetter
from typing import Any, cast

import numpy as np
import pandas as pd
import torch
import yaml
from jsonargparse import Namespace, class_from_function
from jsonargparse._loaders_dumpers import DefaultLoader
from jsonargparse._util import import_object
from lightning.pytorch.cli import ArgsType, LightningArgumentParser, LightningCLI
from torch.utils._pytree import tree_map

from cellarium.ml import CellariumAnnDataDataModule, CellariumModule, CellariumPipeline
from cellarium.ml.utilities.data import AnnDataField, collate_fn

cached_loaders: dict[Callable[[str], Any] | str, Callable[[str], Any]] = {}

# whether the cli of a model runs its subcommand (False: parse and instantiate only, see `check_config`)
_RUN_SUBCOMMAND: ContextVar[bool] = ContextVar("_RUN_SUBCOMMAND", default=True)


def _resolve_loader(loader_fn: Callable[[str], Any] | str) -> Callable[[str], Any]:
    if isinstance(loader_fn, str):
        loader_fn = import_object(loader_fn)
    if loader_fn not in cached_loaders:
        cached_loaders[loader_fn] = cache(loader_fn)  # type: ignore[arg-type]
    return cached_loaders[loader_fn]


def _resolve_value(
    obj: Any,
    attr: str | None = None,
    key: Any = None,
    convert_fn: Callable[[Any], Any] | str | None = None,
) -> Any:
    if attr is not None:
        obj = attrgetter(attr)(obj)
    if key is not None:
        obj = obj[key]
    if isinstance(convert_fn, str):
        convert_fn = import_object(convert_fn)
    if convert_fn is not None:
        obj = convert_fn(obj)  # type: ignore[operator]
    return obj


@dataclass
class FileLoader:
    """
    A YAML constructor for loading a file and accessing its attributes.

    Example:

    .. code-block:: yaml

        model:
          cpu_transforms:
            - class_path: cellarium.ml.transforms.Filter
              init_args:
                filter_list:
                  !FileLoader
                  file_path: gs://dsp-cellarium-cas-public/test-data/filter_list.csv
                  loader_fn: pandas.read_csv
                  attr: index
                  convert_fn: numpy.ndarray.tolist

    Args:
        file_path:
            The file path to load the object from.
        loader_fn:
            A function to load the object from the file path.
        attr:
            An attribute to get from the loaded object. If ``None`` the loaded object is returned.
        convert_fn:
            A function to convert the loaded object. If ``None`` the loaded object is returned.
    """

    file_path: str
    loader_fn: Callable[[str], Any] | str
    attr: str | None = None
    key: str | None = None
    convert_fn: Callable[[Any], Any] | str | None = None

    def __new__(cls, file_path, loader_fn, attr=None, key=None, convert_fn=None):
        obj = _resolve_loader(loader_fn)(file_path)
        return _resolve_value(obj, attr=attr, key=key, convert_fn=convert_fn)


@dataclass
class FileMultiLoader:
    """
    A YAML constructor for loading a file once and extracting multiple fields from it.

    Applied to a ``init_args`` mapping, it returns a dict that is unpacked as keyword
    arguments to the constructor, allowing all fields to be specified in a single block
    instead of repeating the file path and loader for each argument.

    Example:

    .. code-block:: yaml

        model:
          transforms:
            - class_path: cellarium.ml.transforms.ZScore
              init_args:
                !FileMultiLoader
                file_path: /tmp/test_examples/onepass/onepass.csv
                loader_fn: pandas.read_csv
                fields:
                  mean_g:
                    attr: mean_g.values
                    convert_fn: torch.FloatTensor
                  std_g:
                    attr: std_g.values
                    convert_fn: torch.FloatTensor
                  var_names_g:
                    attr: var_names_g
                    convert_fn: pandas.Series.to_numpy

    Args:
        file_path:
            The file path to load the object from.
        loader_fn:
            A function to load the object from the file path.
        fields:
            A mapping from output key names to field specs. Each spec may contain:
            ``attr`` (dotted attribute path), ``key`` (item key), and ``convert_fn``
            (importable callable string or ``None``).
    """

    file_path: str
    loader_fn: Callable[[str], Any] | str
    fields: dict[str, dict]

    def __new__(cls, file_path, loader_fn, fields) -> dict:  # type: ignore[misc]
        obj = _resolve_loader(loader_fn)(file_path)
        return {name: _resolve_value(obj, **spec) for name, spec in fields.items()}


@dataclass
class CheckpointLoader(FileLoader):
    """
    A YAML constructor for loading a :class:`~cellarium.ml.core.CellariumModule` checkpoint and accessing its
    attributes.

    Example:

    .. code-block:: yaml

        model:
          transforms:
            - class_path: cellarium.ml.transforms.DivideByScale
              init_args:
                scale_g:
                  !CheckpointLoader
                  file_path: gs://dsp-cellarium-cas-public/test-data/tdigest.ckpt
                  attr: model.median_g
                  convert_fn: null

    Args:
        file_path:
            The file path to load the object from.
        attr:
            An attribute to get from the loaded object. If ``None`` the loaded object is returned.
        convert_fn:
            A function to convert the loaded object. If ``None`` the loaded object is returned.
    """

    file_path: str
    attr: str | None = None
    key: str | None = None
    convert_fn: Callable[[Any], Any] | str | None = None

    def __new__(cls, file_path, attr=None, key=None, convert_fn=None):
        return super().__new__(cls, file_path, CellariumModule.load_from_checkpoint, attr, key, convert_fn)


def file_loader_constructor(loader: yaml.SafeLoader, node: yaml.nodes.MappingNode) -> FileLoader:
    """Construct an object from a file."""
    return FileLoader(**loader.construct_mapping(node))  # type: ignore[arg-type, misc]


def file_multi_loader_constructor(loader: yaml.SafeLoader, node: yaml.nodes.MappingNode) -> dict:
    """Construct a dict of objects from a file."""
    return FileMultiLoader(**loader.construct_mapping(node, deep=True))  # type: ignore[arg-type, return-value, misc]


def checkpoint_loader_constructor(loader: yaml.SafeLoader, node: yaml.nodes.MappingNode) -> CheckpointLoader:
    """Construct an object from a checkpoint."""
    return CheckpointLoader(**loader.construct_mapping(node))  # type: ignore[arg-type, misc]


loader = DefaultLoader
loader.add_constructor("!FileLoader", file_loader_constructor)
loader.add_constructor("!FileMultiLoader", file_multi_loader_constructor)
loader.add_constructor("!CheckpointLoader", checkpoint_loader_constructor)


REGISTERED_MODELS: dict[str, Callable[[ArgsType], None]] = {}


def register_model(model: Callable[[ArgsType], None]):
    REGISTERED_MODELS[model.__name__] = model
    return model


CellariumModuleLoadFromCheckpoint = class_from_function(CellariumModule.load_from_checkpoint, CellariumModule)


@dataclass
class LinkArguments:
    """
    Arguments for linking the value of a target argument to the values of one or more source arguments.

    Args:
        source:
            Key(s) from which the target value is derived.
        target:
            Key to where the value is set.
        compute_fn:
            Function to compute target value from source.
        apply_on:
            At what point to set target value, ``"parse"`` or ``"instantiate"``.
    """

    source: str | tuple[str, ...]
    target: str
    compute_fn: Callable | None = None
    apply_on: str = "instantiate"


def compute_n_obs(data: CellariumAnnDataDataModule) -> int:
    """
    Compute the number of observations in the data.

    Args:
        data: A :class:`CellariumAnnDataDataModule` instance.

    Returns:
        The number of observations in the data.
    """
    return data.dadc.n_obs


def compute_batch_size(data: CellariumAnnDataDataModule) -> int:
    """
    Compute the batch size from the data.

    Args:
        data: A :class:`CellariumAnnDataDataModule` instance.

    Returns:
        Number of cells in a minibatch.
    """
    return data.batch_size


def compute_n_vars(data: CellariumAnnDataDataModule) -> int:
    """
    Compute the number of observations in the data.

    Args:
        data: A :class:`CellariumAnnDataDataModule` instance.

    Returns:
        The number of variables in the data.
    """
    return data.dadc.n_vars


def compute_y_categories(data: CellariumAnnDataDataModule) -> np.ndarray:
    """
    Compute the categories in the target variable.

    E.g. if the target variable is ``obs["cell_type"]`` then this function
    returns the categories in ``obs["cell_type"]``::

        >>> np.asarray(data.dadc[0].obs["cell_type"].cat.categories)

    Args:
        data: A :class:`CellariumAnnDataDataModule` instance.

    Returns:
        The categories in the target variable.
    """
    adata = data.dadc[0]
    field = data.batch_keys["y_categories"]
    assert isinstance(field, AnnDataField)
    return field(adata)


def compute_n_cats_per_cov(data: CellariumAnnDataDataModule) -> list[int]:
    """Extract the number of unique categories in each covariate in the "categorical_covariate_index_nd" batch_key.

    Example:

        .. code-block:: yaml
            categorical_covariate_index_nd:
                attr: obs
                key:
                    - chemistry
                    - condition
                convert_fn: cellarium.ml.utilities.data.categories_to_codes

        The field "categorical_covariate_index_nd" indicates that we are specifying categorical covariates from
        the columnns ["chemistry", "condition"] from adata.obs.
        We extract those columns from adata.obs and count the number of categories in each.

    Args:
        data: A :class:`CellariumAnnDataDataModule` instance.

    Returns:
        List of length (number of keys) containing the number of categories in each field.
    """
    if "categorical_covariate_index_nd" not in data.batch_keys:
        return []
    field = data.batch_keys["categorical_covariate_index_nd"]
    assert isinstance(field, AnnDataField)
    dataframe = getattr(data.dadc[0], field.attr)
    n_cats_per_cov = []
    if field.key is not None:
        keys = [field.key] if isinstance(field.key, str) else field.key
        for key in keys:
            covariate_series = dataframe[key]
            n_cats_per_cov.append(len(covariate_series.cat.categories))
    return n_cats_per_cov


def compute_var_names_g(
    cpu_transforms: list[torch.nn.Module] | None,
    transforms: list[torch.nn.Module] | None,
    data: CellariumAnnDataDataModule,
) -> np.ndarray:
    """
    Compute variable names from the data by applying the transforms.

    Args:
        cpu_transforms:
            A list of of CPU transforms applied by the dataloader.
        transforms:
            A list of transforms.
        data:
            A :class:`CellariumAnnDataDataModule` instance.

    Returns:
        The variable names.
    """
    import scipy.sparse

    adata = data.dadc[0]
    batch = tree_map(lambda field: field(adata), data.batch_keys)
    # Transforms may have been instantiated under torch.device("meta") by Lightning CLI
    # (see CellariumModule.configure_model).  Deep-copy each transform and materialise
    # any meta-device parameters to uninitialised CPU tensors so the pipeline can run
    # with real tensor inputs without calling reset_parameters.
    all_transforms: list[torch.nn.Module] = []
    for t in list(cpu_transforms or []) + list(transforms or []):
        t_copy = copy.deepcopy(t)
        if any(p.device.type == "meta" for p in t_copy.parameters()) or any(
            b.device.type == "meta" for b in t_copy.buffers()
        ):
            t_copy.to_empty(device="cpu")
        all_transforms.append(t_copy)

    # Pre-flight sparse configuration checks: inspect x_ng before running the
    # pipeline to give actionable errors instead of confusing mid-pipeline failures.
    # These checks also fire when compute_var_names_g is called directly from Python
    # (without going through the CLI config validator in before_instantiate_classes).
    collated = collate_fn([batch])
    x_ng = collated.get("x_ng")
    if x_ng is not None:
        if scipy.sparse.issparse(x_ng):
            # scipy sparse x_ng is valid only if Filter is in the transform pipeline
            # (Filter converts scipy sparse → torch.sparse_csr_tensor).
            # If there's no Filter, keep_sparse was used without a required cpu_transform.
            has_filter = any(type(t).__name__ == "Filter" for t in all_transforms)
            if not has_filter:
                raise ValueError(
                    "Configuration Error: x_ng is a scipy sparse matrix in compute_var_names_g. "
                    "The `keep_sparse` convert_fn requires a Filter in `model.cpu_transforms` to convert "
                    "scipy sparse to torch.sparse_csr_tensor before this point.\n\n"
                    "Either:\n"
                    "  (1) Add Filter to `model.cpu_transforms` with your gene filter_list, OR\n"
                    "  (2) Switch to `convert_fn: cellarium.ml.utilities.data.to_torch_sparse_csr` and add "
                    "`Densify` as the first entry in `model.transforms`.\n"
                )
        # (a torch sparse x_ng without Densify is checked against the model by _validate_sparse_config: some
        # models take it as it is)

    pipeline = CellariumPipeline(all_transforms)
    try:
        output = pipeline(collated)
    except (RuntimeError, ValueError, TypeError) as e:
        error_msg = str(e)
        if "stride" in error_msg or "sparse" in error_msg.lower() or "csr_matrix" in error_msg:
            raise ValueError(
                f"compute_var_names_g pipeline failed: {error_msg}\n\n"
                "This typically occurs when using the sparse data path (keep_sparse or to_torch_sparse_csr) "
                "and Filter is incorrectly placed in model.transforms (GPU transforms) instead of "
                "model.cpu_transforms (CPU transforms). When using sparse data, Filter MUST be in "
                "model.cpu_transforms to filter and convert to torch.sparse_csr_tensor before GPU transfer. "
                "Can also occur if Densify is not included as the first transform.\n"
                "\n\nCorrect configuration:\n"
                "  model:\n"
                "    cpu_transforms:\n"
                "      - class_path: cellarium.ml.transforms.Filter\n"
                "        init_args:\n"
                "          filter_list: [...]\n"
                "    transforms:\n"
                "      - cellarium.ml.transforms.Densify\n"
                "      - cellarium.ml.transforms.NormalizeTotal\n"
                "      - ...\n"
                "  data:\n"
                "    batch_keys:\n"
                "      x_ng:\n"
                "        attr: X\n"
                "        convert_fn: cellarium.ml.utilities.data.keep_sparse"
            ) from e
        raise
    return output["var_names_g"]


def compute_n_targets(data: CellariumAnnDataDataModule) -> int:
    """
    Compute the number of target columns in the ``y_nk`` batch key.

    Reads the ``y_nk`` field from the first shard (including its ``convert_fn``) and returns
    ``shape[1]`` for 2D arrays (e.g. an ``obsm`` embedding) or ``1`` for 1D arrays
    (e.g. a single ``obs`` column converted with :func:`~cellarium.ml.utilities.data.to_float_column`).

    Args:
        data: A :class:`CellariumAnnDataDataModule` instance.

    Returns:
        The number of target columns.
    """
    return _n_columns(data, "y_nk")


def compute_n_log_covariates(data: CellariumAnnDataDataModule) -> int:
    """The number of columns of the ``log_covariates_nc`` batch key, or 0 without it (see :func:`compute_n_targets`)."""
    return _n_columns(data, "log_covariates_nc") if "log_covariates_nc" in data.batch_keys else 0


def compute_n_covariates(data: CellariumAnnDataDataModule) -> int:
    """The number of columns of the ``covariates_nc`` batch key, or 0 without it (see :func:`compute_n_targets`)."""
    return _n_columns(data, "covariates_nc") if "covariates_nc" in data.batch_keys else 0


def _n_columns(data: CellariumAnnDataDataModule, key: str) -> int:
    """The number of columns of the batch key ``key``, read from the first cell: 1 for a single column."""
    field = data.batch_keys[key]
    assert isinstance(field, AnnDataField)
    value = field(data.dadc[0])
    return 1 if value.ndim == 1 else value.shape[1]


def compute_batch_index_n_categories(data: CellariumAnnDataDataModule) -> int:
    """
    Compute the number of categories in batch_index_n.

    .. note::

            If batch_index_n is comprised of multiple keys, the number of categories is computed
            as the product of the number of categories in each key.

    Args:
        data: A :class:`CellariumAnnDataDataModule` instance.

    Returns:
        The number of categories in batch_index_n.
    """
    if "batch_index_n" not in data.batch_keys:
        return 1  # for hvg selection when no batch key is given, treat all cells as a single batch
    field = data.batch_keys["batch_index_n"]
    assert isinstance(field, AnnDataField)
    obs = getattr(data.dadc[0], field.attr)
    x = obs[field.key]
    if isinstance(x, pd.DataFrame):
        return int(x.apply(lambda col: len(col.cat.categories)).product())
    else:
        return len(x.cat.categories)


def _get_transform_name(transform_spec: Any) -> str | None:
    """
    Extract a canonical transform class name from a transform specification.
    Handles both string paths, short names, class_path dicts, and instantiated modules.
    Returns None if unable to extract.
    """
    if isinstance(transform_spec, str):
        # Already a string path like "cellarium.ml.transforms.Filter" or short name like "Filter"
        return transform_spec.split(".")[-1] if "." in transform_spec else transform_spec
    elif isinstance(transform_spec, dict):
        # YAML class_path format: {"class_path": "cellarium.ml.transforms.Filter", "init_args": {...}}
        if "class_path" in transform_spec:
            class_path = transform_spec["class_path"]
            return class_path.split(".")[-1]
    elif isinstance(transform_spec, torch.nn.Module):
        # Instantiated module
        return transform_spec.__class__.__name__
    return None


def _accepts_sparse_x_ng(model_class_path: str | None) -> bool:
    """Whether the model class at ``model_class_path`` takes a sparse ``x_ng`` (see ``CellariumModel``)."""
    if not model_class_path:
        return False
    try:
        model_class = import_object(model_class_path)
    except (ImportError, AttributeError, ValueError):
        return False
    return bool(getattr(model_class, "accepts_sparse_x_ng", False))


def _validate_sparse_config(config: dict[Any, Any] | Namespace, model_class_path: str | None = None) -> list[str]:
    """
    Validate sparse data path configuration.
    Raises ValueError for fatal misconfigurations, returns list of advisory warnings.
    Checks for common misconfigurations like Filter in wrong transform list. A sparse ``x_ng`` may reach the model
    without ``Densify`` if the model takes it (``model_class_path``, or the ``model.model.class_path`` of the config).
    """
    warnings_list: list[str] = []

    try:
        # Convert Namespace to dict if needed
        if isinstance(config, Namespace):
            config = vars(config)

        # Try to access model and data config; skip if not present (e.g., during --help)
        if "model" not in config or "data" not in config:
            return warnings_list

        model_config = config.get("model", {})
        data_config = config.get("data", {})

        # Extract batch_keys and x_ng convert_fn
        batch_keys = data_config.get("batch_keys", {})
        x_ng_config = batch_keys.get("x_ng", {})
        convert_fn = x_ng_config.get("convert_fn", "")
        if isinstance(convert_fn, str):
            convert_fn_name = convert_fn.split(".")[-1]
        else:
            convert_fn_name = ""

        # Only validate if using sparse convert_fn
        if convert_fn_name not in ("keep_sparse", "to_torch_sparse_csr"):
            return warnings_list

        # Extract cpu_transforms and transforms
        cpu_transforms = model_config.get("cpu_transforms", [])
        if cpu_transforms is None:
            cpu_transforms = []
        transforms = model_config.get("transforms", [])
        if transforms is None:
            transforms = []

        # Extract transform names from both lists
        cpu_transform_names = [_get_transform_name(t) for t in cpu_transforms]
        cpu_transform_names = [n for n in cpu_transform_names if n]  # filter None
        transform_names = [_get_transform_name(t) for t in transforms]
        transform_names = [n for n in transform_names if n]  # filter None

        # error: keep_sparse without Filter in cpu_transforms
        if convert_fn_name == "keep_sparse" and "Filter" not in cpu_transform_names:
            raise ValueError(
                "Configuration Error: Using `keep_sparse` but Filter not found in `model.cpu_transforms`.\n"
                "The `keep_sparse` convert_fn requires a Filter cpu_transform to filter sparse data and convert to "
                "torch.sparse_csr_tensor BEFORE GPU transfer.\n\n"
                "Either:\n"
                "  (1) Add Filter to `model.cpu_transforms` with your gene filter_list, OR\n"
                "  (2) Switch to `convert_fn: cellarium.ml.utilities.data.to_torch_sparse_csr` and ensure "
                "`Densify` is the first entry in `model.transforms`.\n"
            )

        # error: Sparse path without Densify (unless the model takes sparse counts)
        model_spec = model_config.get("model") or {}
        if isinstance(model_spec, (dict, Namespace)) and model_spec.get("class_path"):
            model_class_path = model_spec.get("class_path")
        if (
            convert_fn_name in ("keep_sparse", "to_torch_sparse_csr")
            and "Densify" not in transform_names
            and not _accepts_sparse_x_ng(model_class_path)
        ):
            raise ValueError(
                f"Configuration Error: Using sparse data path ({convert_fn_name}) but `Densify` not found in "
                f"`model.transforms`.\n"
                f"`Densify` must be the first entry in `model.transforms` to convert torch.sparse_csr_tensor to dense "
                f"on GPU before any dense-only transforms run.\n\n"
                f"Add to model.transforms (as first item):\n"
                f"  - cellarium.ml.transforms.Densify\n"
            )

        # warning: keep_sparse with Filter in wrong transform list
        if convert_fn_name == "keep_sparse":
            if "Filter" in transform_names and "Filter" not in cpu_transform_names:
                warnings_list.append(
                    "Configuration Issue: Using `keep_sparse` with Filter in `model.transforms` (GPU transforms) "
                    "instead of `model.cpu_transforms` (CPU transforms). \n"
                    "When using `keep_sparse`, Filter MUST be in `model.cpu_transforms` to filter and convert to "
                    "torch.sparse_csr_tensor BEFORE GPU transfer. Placing Filter in GPU transforms defeats the "
                    "purpose of sparse transfer.\n\n"
                    "Correct configuration:\n"
                    "  model:\n"
                    "    cpu_transforms:\n"
                    "      - class_path: cellarium.ml.transforms.Filter\n"
                    "        init_args:\n"
                    "          filter_list: [...]\n"
                    "    transforms:\n"
                    "      - cellarium.ml.transforms.Densify\n"
                    "      - ...\n"
                )

        # warning: Densify not first in transforms
        if convert_fn_name in ("keep_sparse", "to_torch_sparse_csr"):
            if transform_names and transform_names[0] != "Densify" and "Densify" in transform_names:
                densify_idx = transform_names.index("Densify")
                warnings_list.append(
                    f"Configuration Issue: `Densify` found at position {densify_idx} in `model.transforms` but should "
                    f"be first (position 0). Dense-only transforms must run AFTER densification.\n"
                    f"Move `Densify` to the first entry in `model.transforms`.\n"
                )

    except ValueError:
        # Re-raise ValueError (fatal configuration errors)
        raise
    except Exception:
        # Silently skip validation if config structure is unexpected
        pass

    return warnings_list


def compute_cl_name_subset(data: CellariumAnnDataDataModule) -> list[str]:
    """
    Compute the list of category names in cl_names_n.

    Args:
        data: A :class:`CellariumAnnDataDataModule` instance.

    Returns:
        The sorted list of unique category names in the ``cl_names_n`` batch key.
    """
    field = data.batch_keys["cl_names_n"]
    assert isinstance(field, AnnDataField)
    obs = getattr(data.dadc[0], field.attr)
    return list(obs[field.key].cat.categories)


def compute_cell_type_categories(data: CellariumAnnDataDataModule) -> list[str] | None:
    """Derive ``cell_type_categories`` from a cell-type label batch key.

    Reads the pandas Categorical from the first shard and returns its categories as a plain
    list of strings, in the same order as ``.cat.categories`` (which matches ``.cat.codes``).
    Prefers the ``cell_type_labels_n`` key (SCANVI string labels) and falls back to
    ``validation_cell_type_index_n`` (scVI validation metrics). Returns ``None`` when neither
    key is configured so that the value can be supplied explicitly or metrics simply skipped.

    Args:
        data: A :class:`CellariumAnnDataDataModule` instance.

    Returns:
        Ordered list of category strings, or ``None`` if no label key is configured.
    """
    key = next((k for k in ("cell_type_labels_n", "validation_cell_type_index_n") if k in data.batch_keys), None)
    if key is None:
        return None
    field = data.batch_keys[key]
    assert isinstance(field, AnnDataField)
    obs = getattr(data.dadc[0], field.attr)
    return list(obs[field.key].cat.categories)


def lightning_cli_factory(
    model_class_path: str,
    link_arguments: list[LinkArguments] | None = None,
    trainer_defaults: dict[str, Any] | None = None,
) -> type[LightningCLI]:
    """
    Factory function for creating a :class:`LightningCLI` with a preset model and custom argument linking.

    Example::

        cli = lightning_cli_factory(
            "cellarium.ml.models.IncrementalPCA",
            link_arguments=[
                LinkArguments(
                    ("model.cpu_transforms", "model.transforms", "data"),
                    "model.model.init_args.var_names_g",
                    compute_var_names_g,
                )
            ],
            trainer_defaults={
                "max_epochs": 1,  # one pass
                "strategy": {
                    "class_path": "lightning.pytorch.strategies.DDPStrategy",
                    "dict_kwargs": {"broadcast_buffers": False},
                },
            },
        )

    Args:
        model_class_path:
            A string representation of the model class path (e.g., ``"cellarium.ml.models.IncrementalPCA"``).
        link_arguments:
            A list of :class:`LinkArguments` that specify how to derive the value of a target
            argument from the values of one or more source arguments. If ``None`` then no
            arguments are linked.
        trainer_defaults:
            Default values for the trainer.

    Returns:
        A :class:`LightningCLI` class with the given model and argument linking.
    """

    class NewLightningCLI(LightningCLI):
        def __init__(self, args: ArgsType = None) -> None:
            super().__init__(
                CellariumModule,
                CellariumAnnDataDataModule,
                trainer_defaults=trainer_defaults,
                args=args,
                run=_RUN_SUBCOMMAND.get(),
            )

        def _add_instantiators(self) -> None:
            # disable breaking dependency injection support change introduced in PyTorch Lightning 2.3
            # https://github.com/Lightning-AI/pytorch-lightning/pull/18105
            pass

        def before_instantiate_classes(self):
            # issue a UserWarning if the subcommand is predict and return_predictions is not set to False
            if self.subcommand == "predict":
                return_predictions: bool = self.config["predict"]["return_predictions"]
                if return_predictions:
                    warnings.warn(
                        "The `return_predictions` argument should be set to 'false' when running predict to avoid OOM. "
                        "This can be set at indent level 0 in the config file. Example:\n"
                        "model:  ...\ndata:  ...\ntrainer:  ...\nreturn_predictions: false",
                        UserWarning,
                    )
            # Validate sparse data path configuration (pass subcommand-scoped config)
            subcommand_config = self.config.get(cast(str, self.subcommand), {})
            sparse_config_warnings = _validate_sparse_config(subcommand_config, model_class_path)
            for warning_msg in sparse_config_warnings:
                warnings.warn(warning_msg, UserWarning)
            return super().before_instantiate_classes()

        def instantiate_classes(self) -> None:
            with torch.device("meta"):
                # skip the initialization of model parameters
                # parameters are later initialized by the  `CellariumModule.configure_model` method
                return super().instantiate_classes()

        def add_arguments_to_parser(self, parser: LightningArgumentParser) -> None:
            if link_arguments is not None:
                for link in link_arguments:
                    parser.link_arguments(link.source, link.target, link.compute_fn, link.apply_on)
            # this is helpful for generating a default config file with --print_config
            parser.set_defaults(
                {
                    "model.model": model_class_path,
                    "data.dadc": "cellarium.ml.data.DistributedAnnDataCollection",
                }
            )

        def predict(self, *args, **kwargs):
            """Not well documented, but defining this here overrides the default predict subcommand.
            This method injects return_predictions=False into the kwargs to prevent the predictions from
            being returned, which prevents memory overflow when writing predictions to a file."""
            kwargs["return_predictions"] = False
            self.trainer.predict(*args, **kwargs)

    return NewLightningCLI


@register_model
def cellarium_gpt(args: ArgsType = None) -> None:
    r"""
    CLI to run the :class:`cellarium.ml.models.CellariumGPT` model.

    Args:
        args: Arguments to parse. If ``None`` the arguments are taken from ``sys.argv``.
    """
    cli = lightning_cli_factory("cellarium.ml.models.CellariumGPT")
    cli(args=args)


@register_model
def geneformer(args: ArgsType = None) -> None:
    r"""
    CLI to run the :class:`cellarium.ml.models.Geneformer` model.

    This example shows how to fit feature count data to the Geneformer model [1].

    Example run::

        cellarium-ml geneformer fit \
            --data.filenames "gs://dsp-cellarium-cas-public/test-data/test_{0..3}.h5ad" \
            --data.shard_size 100 \
            --data.max_cache_size 2 \
            --data.batch_size 5 \
            --data.num_workers 1 \
            --trainer.accelerator gpu \
            --trainer.devices 1 \
            --trainer.default_root_dir runs/geneformer \
            --trainer.max_steps 10

    **References:**

    1. `Transfer learning enables predictions in network biology (Theodoris et al.)
       <https://www.nature.com/articles/s41586-023-06139-9>`_.

    Args:
        args: Arguments to parse. If ``None`` the arguments are taken from ``sys.argv``.
    """
    cli = lightning_cli_factory(
        "cellarium.ml.models.Geneformer",
        link_arguments=[
            LinkArguments(
                ("model.cpu_transforms", "model.transforms", "data"),
                "model.model.init_args.var_names_g",
                compute_var_names_g,
            )
        ],
    )
    cli(args=args)


@register_model
def geometric_sketch(args: ArgsType = None) -> None:
    r"""
    CLI to run the :class:`cellarium.ml.models.StreamingPlaidGeometricSketch` model.

    Streams cells in a single pass and retains a geometrically diverse sketch by
    partitioning the (embedding) space with a plaid grid that is coarsened whenever more than
    ``target_voxels`` voxels are occupied.  At most ``max_cells_per_bucket`` cells are kept per
    voxel via reservoir sampling, and if ``target_n_cells`` is given the sketch stored in
    ``sketch_obs_names`` at the end has exactly that many cells.  The sketch is kept in tensors on the
    trainer's device.  Training stops after one epoch regardless of ``max_epochs``.

    The ``obs_names_n`` batch key is required so that cell IDs are stored alongside
    expression data.  ``var_names_g`` is derived automatically from the data
    configuration.

    Example run::

        cellarium-ml geometric_sketch fit \
            --data.filenames "gs://my-bucket/cells_{0..9}.h5ad" \
            --data.shard_size 10000 \
            --data.max_cache_size 2 \
            --data.batch_keys.x_ng.attr X \
            --data.batch_keys.x_ng.convert_fn cellarium.ml.utilities.data.densify \
            --data.batch_keys.var_names_g.attr var_names \
            --data.batch_keys.obs_names_n.attr obs_names \
            --data.batch_size 512 \
            --data.num_workers 4 \
            --model.model.init_args.target_voxels 200000 \
            --model.model.init_args.max_cells_per_bucket 2 \
            --model.model.init_args.target_n_cells 100000 \
            --trainer.accelerator gpu \
            --trainer.devices 1 \
            --trainer.default_root_dir runs/sketch

    Args:
        args: Arguments to parse. If ``None`` the arguments are taken from ``sys.argv``.
    """
    cli = lightning_cli_factory(
        "cellarium.ml.models.StreamingPlaidGeometricSketch",
        link_arguments=[
            LinkArguments(
                ("model.cpu_transforms", "model.transforms", "data"),
                "model.model.init_args.var_names_g",
                compute_var_names_g,
            )
        ],
        trainer_defaults={
            "max_epochs": 1,  # one pass; the model also enforces this via trainer.should_stop
        },
    )
    cli(args=args)


@register_model
def hvg_seurat_v3(args: ArgsType = None) -> None:
    r"""
    CLI to run the :class:`cellarium.ml.models.HVGSeuratV3` model.

    Computes highly variable genes using the Seurat v3 method over two Lightning
    epochs.  Raw-count data (no log-normalisation) is expected.

    The number of batches (``n_batch``) is inferred automatically from the
    ``batch_index_n`` batch key in ``data.batch_keys``::

        batch_index_n:
          attr: obs
          key: <your_batch_obs_column>
          convert_fn: cellarium.ml.utilities.data.get_categories

    Example run::

        cellarium-ml hvg_seurat_v3 fit \
            --model.model.init_args.n_top_genes 2000 \
            --model.model.init_args.batch_key batch_index_n \
            --model.model.init_args.output_path hvg.csv \
            --data.filenames "gs://dsp-cellarium-cas-public/test-data/counts_{0..3}.h5ad" \
            --data.shard_size 10000 \
            --data.max_cache_size 2 \
            --data.batch_size 512 \
            --data.num_workers 4 \
            --trainer.accelerator gpu \
            --trainer.devices 1

    If a ``onepass_mean_var_std`` run has already computed the mean and variance of the same raw counts (with no
    transforms but ``Densify``, and the same ``batch_index_n``, or any batches if this run has none), pass its
    checkpoint to skip the first epoch::

        --model.model.init_args.onepass_checkpoint runs/onepass/checkpoints/epoch=0-step=100.ckpt

    Args:
        args: Arguments to parse. If ``None`` the arguments are taken from ``sys.argv``.
    """
    cli = lightning_cli_factory(
        "cellarium.ml.models.HVGSeuratV3",
        link_arguments=[
            LinkArguments(
                ("model.cpu_transforms", "model.transforms", "data"),
                "model.model.init_args.var_names_g",
                compute_var_names_g,
            ),
            LinkArguments("data", "model.model.init_args.n_batch", compute_batch_index_n_categories),
        ],
        trainer_defaults={
            "max_epochs": 2,
            "strategy": {
                "class_path": "lightning.pytorch.strategies.DDPStrategy",
                "dict_kwargs": {"broadcast_buffers": False},
            },
        },
    )
    cli(args=args)


@register_model
def incremental_pca(args: ArgsType = None) -> None:
    r"""
    CLI to run the :class:`cellarium.ml.models.IncrementalPCA` model.

    This example shows how to fit feature count data to incremental PCA
    model [1, 2].

    Example run::

        cellarium-ml incremental_pca fit \
            --model.model.init_args.n_components 50 \
            --data.filenames "gs://dsp-cellarium-cas-public/test-data/test_{0..3}.h5ad" \
            --data.shard_size 100 \
            --data.max_cache_size 2 \
            --data.batch_size 100 \
            --data.num_workers 4 \
            --trainer.accelerator gpu \
            --trainer.devices 1 \
            --trainer.default_root_dir runs/ipca \

    **References:**

    1. `A Distributed and Incremental SVD Algorithm for Agglomerative Data Analysis on Large Networks (Iwen et al.)
       <https://users.math.msu.edu/users/iwenmark/Papers/distrib_inc_svd.pdf>`_.
    2. `Incremental Learning for Robust Visual Tracking (Ross et al.)
       <https://www.cs.toronto.edu/~dross/ivt/RossLimLinYang_ijcv.pdf>`_.

    Args:
        args: Arguments to parse. If ``None`` the arguments are taken from ``sys.argv``.
    """
    cli = lightning_cli_factory(
        "cellarium.ml.models.IncrementalPCA",
        link_arguments=[
            LinkArguments(
                ("model.cpu_transforms", "model.transforms", "data"),
                "model.model.init_args.var_names_g",
                compute_var_names_g,
            )
        ],
        trainer_defaults={
            "max_epochs": 1,  # one pass
            "strategy": {
                "class_path": "lightning.pytorch.strategies.DDPStrategy",
                "dict_kwargs": {"broadcast_buffers": False},
            },
        },
    )
    cli(args=args)


@register_model
def logistic_regression(args: ArgsType = None) -> None:
    r"""
    CLI to run the :class:`cellarium.ml.models.LogisticRegression` model.

    Example run::

        cellarium-ml logistic_regression fit \
            --data.filenames "gs://dsp-cellarium-cas-public/test-data/test_{0..3}.h5ad" \
            --data.shard_size 100 \
            --data.max_cache_size 2 \
            --data.batch_keys.x_ng.attr X \
            --data.batch_keys.x_ng.convert_fn cellarium.ml.utilities.data.densify \
            --data.batch_keys.var_names_g.attr var_names \
            --data.batch_keys.y_n.attr obs \
            --data.batch_keys.y_n.key cell_type \
            --data.batch_keys.y_n.convert_fn cellarium.ml.utilities.data.categories_to_codes \
            --data.batch_size 100 \
            --data.num_workers 4 \
            --trainer.accelerator gpu \
            --trainer.devices 1 \
            --trainer.max_steps 1000

    Args:
        args: Arguments to parse. If ``None`` the arguments are taken from ``sys.argv``.
    """

    cli = lightning_cli_factory(
        "cellarium.ml.models.LogisticRegression",
        link_arguments=[
            LinkArguments(
                ("model.cpu_transforms", "model.transforms", "data"),
                "model.model.init_args.var_names_g",
                compute_var_names_g,
            ),
            LinkArguments("data", "model.model.init_args.n_obs", compute_n_obs),
            LinkArguments("data", "model.model.init_args.y_categories", compute_y_categories),
        ],
    )
    cli(args=args)


@register_model
def negative_binomial_regression(args: ArgsType = None) -> None:
    r"""
    CLI to run the :class:`cellarium.ml.models.NegativeBinomialRegression` model.

    Fits a negative binomial regression of each gene's raw counts on the cells' batch and covariates, one epoch per
    iteration, and stops by itself once every gene has converged (so ``max_epochs`` is unlimited by default). The
    covariates are ``obs`` columns: ``log_covariates_nc`` enter the model logged (e.g. the total UMI count), and
    ``covariates_nc`` as they are. ``var_names_g``, ``n_batch``, ``n_log_covariates`` and ``n_covariates`` are
    derived from the data configuration.

    Example run::

        cellarium-ml negative_binomial_regression fit \
            --data.filenames "gs://dsp-cellarium-cas-public/test-data/test_{0..3}.h5ad" \
            --data.shard_size 100 \
            --data.max_cache_size 2 \
            --data.batch_keys.x_ng.attr X \
            --data.batch_keys.x_ng.convert_fn cellarium.ml.utilities.data.densify \
            --data.batch_keys.var_names_g.attr var_names \
            --data.batch_keys.batch_index_n.attr obs \
            --data.batch_keys.batch_index_n.key batch \
            --data.batch_keys.batch_index_n.convert_fn cellarium.ml.utilities.data.categories_to_codes \
            --data.batch_keys.log_covariates_nc.attr obs \
            --data.batch_keys.log_covariates_nc.key total_mrna_umis \
            --data.batch_size 512 \
            --trainer.accelerator cpu \
            --trainer.devices 1

    Args:
        args: Arguments to parse. If ``None`` the arguments are taken from ``sys.argv``.
    """
    cli = lightning_cli_factory(
        "cellarium.ml.models.NegativeBinomialRegression",
        link_arguments=[
            LinkArguments(
                ("model.cpu_transforms", "model.transforms", "data"),
                "model.model.init_args.var_names_g",
                compute_var_names_g,
            ),
            LinkArguments("data", "model.model.init_args.n_batch", compute_batch_index_n_categories),
            LinkArguments("data", "model.model.init_args.n_log_covariates", compute_n_log_covariates),
            LinkArguments("data", "model.model.init_args.n_covariates", compute_n_covariates),
        ],
        trainer_defaults={
            "max_epochs": -1,  # the model stops by itself, after at most its own max_epochs
            "strategy": {
                "class_path": "lightning.pytorch.strategies.DDPStrategy",
                "dict_kwargs": {"broadcast_buffers": False},
            },
        },
    )
    cli(args=args)


@register_model
def nmf(args: ArgsType = None) -> None:
    r"""
    CLI to run the :class:`cellarium.ml.models.OnlineNonNegativeMatrixFactorization` model.

    Args:
        args: Arguments to parse. If ``None`` the arguments are taken from ``sys.argv``.
    """

    cli = lightning_cli_factory(
        "cellarium.ml.models.OnlineNonNegativeMatrixFactorization",
        link_arguments=[
            LinkArguments(
                ("model.cpu_transforms", "model.transforms", "data"),
                "model.model.init_args.var_names_g",
                compute_var_names_g,
            )
        ],
    )
    cli(args=args)


@register_model
def amortized_nmf(args: ArgsType = None) -> None:
    r"""
    CLI to run the :class:`cellarium.ml.models.AmortizedOnlineNonNegativeMatrixFactorization` model.

    Args:
        args: Arguments to parse. If ``None`` the arguments are taken from ``sys.argv``.
    """

    cli = lightning_cli_factory(
        "cellarium.ml.models.AmortizedOnlineNonNegativeMatrixFactorization",
        link_arguments=[
            LinkArguments(
                ("model.cpu_transforms", "model.transforms", "data"),
                "model.model.init_args.var_names_g",
                compute_var_names_g,
            ),
            LinkArguments("data", "model.model.init_args.total_n_cells", compute_n_obs),
            LinkArguments("data", "model.model.init_args.batch_size", compute_batch_size),
        ],
    )
    cli(args=args)


@register_model
def onepass_mean_var_std(args: ArgsType = None) -> None:
    r"""
    CLI to run the :class:`cellarium.ml.models.OnePassMeanVarStd` model.

    This example shows how to calculate mean, variance, and standard deviation of log normalized
    feature count data in one pass [1].

    Example run::

        cellarium-ml onepass_mean_var_std fit \
            --data.filenames "gs://dsp-cellarium-cas-public/test-data/test_{0..3}.h5ad" \
            --data.shard_size 100 \
            --data.max_cache_size 2 \
            --data.batch_size 100 \
            --data.num_workers 4 \
            --trainer.accelerator gpu \
            --trainer.devices 1 \
            --trainer.default_root_dir runs/onepass \

    **References:**

    1. `Algorithms for calculating variance
       <https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance>`_.

    Args:
        args: Arguments to parse. If ``None`` the arguments are taken from ``sys.argv``.
    """
    cli = lightning_cli_factory(
        "cellarium.ml.models.OnePassMeanVarStd",
        link_arguments=[
            LinkArguments(
                ("model.cpu_transforms", "model.transforms", "data"),
                "model.model.init_args.var_names_g",
                compute_var_names_g,
            )
        ],
        trainer_defaults={
            "max_epochs": 1,  # one pass
            "strategy": {
                "class_path": "lightning.pytorch.strategies.DDPStrategy",
                "dict_kwargs": {"broadcast_buffers": False},
            },
        },
    )
    cli(args=args)


@register_model
def probabilistic_pca(args: ArgsType = None) -> None:
    r"""
    CLI to run the :class:`cellarium.ml.models.ProbabilisticPCA` model.

    This example shows how to fit feature count data to probabilistic PCA
    model [1].

    There are two flavors of probabilistic PCA model that are available:

    1. ``marginalized`` - latent variable ``z`` is marginalized out [1]. Marginalized
       model provides a closed-form solution for the marginal log-likelihood.
       Closed-form solution for the marginal log-likelihood has reduced
       variance compared to the ``linear_vae`` model.
    2. ``linear_vae`` - latent variable ``z`` has a diagonal Gaussian distribution [2].
       Training a linear VAE with variational inference recovers a uniquely identifiable
       global maximum  corresponding to the principal component directions.
       The global maximum of the ELBO objective for the linear VAE  is identical
       to the global maximum for the marginal log-likelihood of probabilistic PCA.

    Example run::

        cellarium-ml probabilistic_pca fit \
            --model.model.init_args.n_components 256 \
            --model.model.init_args.ppca_flavor marginalized \
            --data.filenames "gs://dsp-cellarium-cas-public/test-data/test_{0..3}.h5ad" \
            --data.shard_size 100 \
            --data.max_cache_size 2 \
            --data.batch_size 100 \
            --data.shuffle true \
            --data.num_workers 4 \
            --trainer.accelerator gpu \
            --trainer.devices 1 \
            --trainer.max_steps 1000 \
            --trainer.default_root_dir runs/ppca \

    **References:**

    1. `Probabilistic Principal Component Analysis (Tipping et al.)
       <https://www.robots.ox.ac.uk/~cvrg/hilary2006/ppca.pdf>`_.
    2. `Understanding Posterior Collapse in Generative Latent Variable Models (Lucas et al.)
       <https://openreview.net/pdf?id=r1xaVLUYuE>`_.

    Args:
        args: Arguments to parse. If ``None`` the arguments are taken from ``sys.argv``.
    """
    cli = lightning_cli_factory(
        "cellarium.ml.models.ProbabilisticPCA",
        link_arguments=[
            LinkArguments(
                ("model.cpu_transforms", "model.transforms", "data"),
                "model.model.init_args.var_names_g",
                compute_var_names_g,
            ),
            LinkArguments("data", "model.model.init_args.n_obs", compute_n_obs),
        ],
    )
    cli(args=args)


@register_model
def scvi(args: ArgsType = None) -> None:
    r"""
    CLI to run the :class:`cellarium.ml.models.SingleCellVariationalInference` model.

    This example shows how to fit feature count data to the scVI model [1].

    Example run::

        cellarium-ml scvi fit \
            --data.filenames "gs://dsp-cellarium-cas-public/test-data/test_{0..3}.h5ad" \
            --data.shard_size 100 \
            --data.max_cache_size 2 \
            --data.batch_size 5 \
            --data.num_workers 1 \
            --trainer.accelerator gpu \
            --trainer.devices 1 \
            --trainer.default_root_dir runs/scvi \
            --trainer.max_steps 10

    **References:**

    1. `Deep generative modeling for single-cell transcriptomics (Lopez et al.)
       <https://www.nature.com/articles/s41592-018-0229-2>`_.

    Args:
        args: Arguments to parse. If ``None`` the arguments are taken from ``sys.argv``.
    """
    link_arguments = [
        LinkArguments(
            ("model.cpu_transforms", "model.transforms", "data"),
            "model.model.init_args.var_names_g",
            compute_var_names_g,
        ),
    ]
    if not os.environ.get("SCVI_PREDICT_SKIP_ARG_LINKING"):
        link_arguments.extend(
            [
                LinkArguments("data", "model.model.init_args.n_batch", compute_batch_index_n_categories),
                LinkArguments("data", "model.model.init_args.n_cats_per_cov", compute_n_cats_per_cov),
                LinkArguments("data", "model.model.init_args.cell_type_categories", compute_cell_type_categories),
            ]
        )
    else:
        # todo: add linking of the above from the checkpoint config when running predict,
        # so that the user doesn't have to manually specify them
        pass
    cli = lightning_cli_factory(
        "cellarium.ml.models.SingleCellVariationalInference",
        link_arguments=link_arguments,
    )
    cli(args=args)


@register_model
def scanvi(args: ArgsType = None) -> None:
    r"""
    CLI to run the :class:`cellarium.ml.models.SCANVI` model.

    This example shows how to fit semi-supervised scANVI to single-cell RNA-seq data.

    Example run::

        cellarium-ml scanvi fit \
            --data.filenames "gs://dsp-cellarium-cas-public/test-data/test_{0..3}.h5ad" \
            --data.shard_size 100 \
            --data.max_cache_size 2 \
            --data.batch_size 5 \
            --data.num_workers 1 \
            --trainer.accelerator gpu \
            --trainer.devices 1 \
            --trainer.default_root_dir runs/scanvi \
            --trainer.max_steps 10

    Cell-type labels are provided as strings via the ``cell_type_labels_n`` batch key (cells
    equal to ``unlabeled_category``, default ``"unknown"``, are unlabeled). In the default
    ``classifier_type="flat"`` mode, ``cell_type_categories`` (the class partition) is linked
    automatically from that key. For ``classifier_type="ontology"`` provide ``descendant_tensor``,
    ``cl_names``, and ``class_counts`` (e.g. via the OWL helpers in
    :mod:`cellarium.ml.utilities.data`).

    **References:**

    1. `Probabilistic harmonization and annotation of single-cell transcriptomics data
       with deep generative models (Xu et al., 2021)
       <https://doi.org/10.15252/msb.20209620>`_.

    Args:
        args: Arguments to parse. If ``None`` the arguments are taken from ``sys.argv``.
    """
    link_arguments = [
        LinkArguments(
            ("model.cpu_transforms", "model.transforms", "data"),
            "model.model.init_args.var_names_g",
            compute_var_names_g,
        ),
    ]
    if not os.environ.get("SCVI_PREDICT_SKIP_ARG_LINKING"):
        link_arguments.extend(
            [
                LinkArguments("data", "model.model.init_args.n_batch", compute_batch_index_n_categories),
                LinkArguments("data", "model.model.init_args.n_cats_per_cov", compute_n_cats_per_cov),
                LinkArguments("data", "model.model.init_args.cell_type_categories", compute_cell_type_categories),
            ]
        )
    cli = lightning_cli_factory(
        "cellarium.ml.models.SCANVI",
        link_arguments=link_arguments,
    )
    cli(args=args)


@register_model
def scarches(args: ArgsType = None) -> None:
    r"""
    CLI to run the :class:`cellarium.ml.models.ScArches` model.

    Fine-tunes a trained :class:`~cellarium.ml.models.SingleCellVariationalInference` model on
    new-batch cells using scArches (single-cell Architectural Surgery) [1].  All pretrained
    weights are frozen; only the new per-batch bias parameters are trained.

    The pretrained scVI model must be supplied via a ``!CheckpointLoader`` YAML block.  The
    number of new batches (``n_new_batch``) is inferred automatically from the
    ``batch_index_n`` batch key in ``data.batch_keys``.  The new data is assumed to contain
    **only** batches that were not present during scVI training; its batch indices are
    query-local (``0 .. n_new_batch - 1``, as produced by ``categories_to_codes``) and are
    shifted internally past the original batches.  A pretrained scANVI checkpoint can be
    supplied in the same way; ``cell_type_labels_n`` is optional (cells without labels are
    treated as unlabeled).  BatchNorm layers are kept frozen; dropout is unchanged.

    Example config (saved as ``scarches.yaml``)::

        model:
          model:
            class_path: cellarium.ml.models.ScArches
            init_args:
              pretrained_scvi:
                !CheckpointLoader
                file_path: /path/to/scvi.ckpt
                attr: model
          optim_fn: torch.optim.Adam
        data:
          dadc:
            class_path: cellarium.ml.data.DistributedAnnDataCollection
            init_args:
              filenames: /path/to/new_data_{0..N}.h5ad
              shard_size: 100
              max_cache_size: 2
          batch_keys:
            x_ng:
              attr: X
              convert_fn: cellarium.ml.utilities.data.densify
            var_names_g:
              attr: var_names
            batch_index_n:
              attr: obs
              key: <new_batch_column>
              convert_fn: cellarium.ml.utilities.data.categories_to_codes
          batch_size: 50
        trainer:
          max_steps: 1000

    Example run::

        cellarium-ml scarches fit --config scarches.yaml

    **References:**

    1. `Query to reference single-cell integration with transfer learning (Lotfollahi et al.)
       <https://www.nature.com/articles/s41587-021-01001-7>`_.

    Args:
        args: Arguments to parse. If ``None`` the arguments are taken from ``sys.argv``.
    """
    cli = lightning_cli_factory(
        "cellarium.ml.models.ScArches",
        link_arguments=[
            LinkArguments("data", "model.model.init_args.n_new_batch", compute_batch_index_n_categories),
        ],
    )
    cli(args=args)


@register_model
def tdigest(args: ArgsType = None) -> None:
    r"""
    CLI to run the :class:`cellarium.ml.models.TDigest` model.

    This example shows how to calculate non-zero median of normalized feature count
    data in one pass [1].

    Example run::

        cellarium-ml tdigest fit \
            --data.filenames "gs://dsp-cellarium-cas-public/test-data/test_{0..3}.h5ad" \
            --data.shard_size 100 \
            --data.max_cache_size 2 \
            --data.batch_size 100 \
            --data.num_workers 4 \
            --trainer.accelerator cpu \
            --trainer.devices 1 \
            --trainer.default_root_dir runs/tdigest \

    **References:**

    1. `Computing Extremely Accurate Quantiles Using T-Digests (Dunning et al.)
       <https://github.com/tdunning/t-digest/blob/master/docs/t-digest-paper/histo.pdf>`_.

    Args:
        args: Arguments to parse. If ``None`` the arguments are taken from ``sys.argv``.
    """
    cli = lightning_cli_factory(
        "cellarium.ml.models.TDigest",
        link_arguments=[
            LinkArguments(
                ("model.cpu_transforms", "model.transforms", "data"),
                "model.model.init_args.var_names_g",
                compute_var_names_g,
            )
        ],
        trainer_defaults={
            "max_epochs": 1,  # one pass
        },
    )
    cli(args=args)


@register_model
def contrastive_mlp(args: ArgsType = None) -> None:
    r"""
    CLI to run the :class:`cellarium.ml.models.ContrastiveMLP` model.

    This example shows how to perform contrastive learning with a default augmentation
    strategy for omics data.

    Example run::

        cellarium-ml contrastive_mlp fit \
            --model.model.init_args.hidden_size 4096 2048 1024 512 \
            --model.model.init_args.embed_dim 256 \
            --model.model.init_args.temperature 1.0 \
            --model.model.init_args.target_count 10000 \
            --data.filenames "gs://dsp-cellarium-cas-public/test-data/test_{0..3}.h5ad" \
            --data.shard_size 100 \
            --data.max_cache_size 2 \
            --data.batch_size 100 \
            --data.num_workers 4 \
            --trainer.accelerator gpu \
            --trainer.devices 1 \
            --trainer.default_root_dir runs/contrastive \

    Args:
        args: Arguments to parse. If ``None`` the arguments are taken from ``sys.argv``.
    """
    cli = lightning_cli_factory(
        "cellarium.ml.models.ContrastiveMLP",
        link_arguments=[
            LinkArguments("data", "model.model.init_args.n_obs", compute_n_vars),
        ],
        trainer_defaults={
            "max_epochs": 20,
        },
    )
    cli(args=args)


@register_model
def socam(args: ArgsType = None) -> None:
    r"""
    CLI to run the :class:`cellarium.ml.models.SOCAM` model.

    Example run::

        cellarium-ml socam fit \
            --data.filenames "gs://dsp-cellarium-cas-public/test-data/test_{0..3}.h5ad" \
            --data.shard_size 100 \
            --data.max_cache_size 2 \
            --data.batch_keys.x_ng.attr X \
            --data.batch_keys.x_ng.convert_fn cellarium.ml.utilities.data.densify \
            --data.batch_keys.var_names_g.attr var_names \
            --data.batch_keys.y_n.attr obs \
            --data.batch_keys.y_n.key cell_type \
            --data.batch_keys.y_n.convert_fn cellarium.ml.utilities.data.categories_to_codes \
            --data.batch_size 100 \
            --data.num_workers 4 \
            --trainer.accelerator gpu \
            --trainer.devices 1 \
            --trainer.max_steps 1000

    Args:
        args: Arguments to parse. If ``None`` the arguments are taken from ``sys.argv``.
    """

    cli = lightning_cli_factory(
        "cellarium.ml.models.SOCAM",
        link_arguments=[
            LinkArguments(
                ("model.cpu_transforms", "model.transforms", "data"),
                "model.model.init_args.var_names_g",
                compute_var_names_g,
            ),
            LinkArguments("data", "model.model.init_args.n_obs", compute_n_obs),
            LinkArguments("data", "model.model.init_args.cl_name_subset", compute_cl_name_subset),
        ],
    )
    cli(args=args)


@register_model
def ols(args: ArgsType = None) -> None:
    r"""
    CLI to run the :class:`cellarium.ml.models.StreamingOrdinaryLeastSquares` model.

    Accumulates sufficient statistics (X^T X and X^T Y) over minibatches in a single pass and
    solves the normal equations at the end of epoch 1. Training always stops after one epoch
    regardless of ``max_epochs``.

    The model accepts:

    * ``x_ng`` — feature matrix (e.g. log-normalised gene expression)
    * ``y_nk`` — target matrix (e.g. a neighbourhood embedding from ``obsm``, or a single
      continuous ``obs`` column converted with
      :func:`~cellarium.ml.utilities.data.to_float_column`)

    ``var_names_g`` (number of features) and ``n_targets`` (number of target columns) are
    derived automatically from the data configuration.

    Example run (predicting a cell-neighbourhood embedding from gene expression)::

        cellarium-ml ols fit \
            --data.filenames "gs://my-bucket/cells_{0..9}.h5ad" \
            --data.shard_size 10000 \
            --data.max_cache_size 2 \
            --data.batch_keys.x_ng.attr X \
            --data.batch_keys.x_ng.convert_fn cellarium.ml.utilities.data.densify \
            --data.batch_keys.var_names_g.attr var_names \
            --data.batch_keys.y_nk.attr obsm \
            --data.batch_keys.y_nk.key X_neighborhood \
            --data.batch_size 512 \
            --data.num_workers 4 \
            --trainer.accelerator gpu \
            --trainer.devices 1 \
            --trainer.default_root_dir runs/ols

    Args:
        args: Arguments to parse. If ``None`` the arguments are taken from ``sys.argv``.
    """
    cli = lightning_cli_factory(
        "cellarium.ml.models.StreamingOrdinaryLeastSquares",
        link_arguments=[
            LinkArguments(
                ("model.cpu_transforms", "model.transforms", "data"),
                "model.model.init_args.var_names_g",
                compute_var_names_g,
            ),
            LinkArguments("data", "model.model.init_args.n_targets", compute_n_targets),
        ],
        trainer_defaults={
            "max_epochs": 1,  # one pass; the model also enforces this via trainer.should_stop
        },
    )
    cli(args=args)


def main(args: ArgsType = None) -> None:
    """
    CLI that dispatches to the appropriate model cli based on the model name in ``args`` and runs it.

    Args:
        args: Arguments to parse. If ``None`` the arguments are taken from ``sys.argv``.
            The model name is expected to be the first argument if ``args`` is a list
            or the ``model_name`` key if ``args`` is a dictionary or ``Namespace``.
    """
    if isinstance(args, (dict, Namespace)):
        if "model_name" not in args:
            raise ValueError("'model_name' key must be specified in args")
        model_name = args.pop("model_name")
    elif isinstance(args, list):
        if len(args) == 0:
            raise ValueError("'model_name' must be specified as the first argument in args")
        model_name = args.pop(0)
    elif args is None:
        args = sys.argv[1:].copy()
        if len(args) == 0:
            raise ValueError("'model_name' must be specified after cellarium-ml")
        model_name = args.pop(0)

    model_cli = _registered_model_cli(model_name)
    with _cli_warnings_filtered():
        model_cli(args)  # run the model


def _registered_model_cli(model_name: str) -> Callable[[ArgsType], None]:
    if model_name not in REGISTERED_MODELS:
        raise ValueError(f"'model_name' must be one of {list(REGISTERED_MODELS.keys())}. Got '{model_name}'")
    return REGISTERED_MODELS[model_name]


@contextmanager
def _cli_warnings_filtered() -> Iterator[None]:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Transforming to str index.")
        warnings.filterwarnings("ignore", message="LightningCLI's args parameter is intended to run from within Python")
        warnings.filterwarnings("ignore", message="Your `IterableDataset` has `__len__` defined.")
        yield


def check_config(model_name: str, config_path: str) -> None:
    """
    Parse the config file ``config_path`` as ``cellarium-ml <model_name> fit --config <config_path>`` does, and
    instantiate the model, the data and the trainer as it does, but do not train: so that a config that the command
    would reject is found before the command is run. This opens the data and reads one cell of it (to derive the
    genes of the model), and seeds nothing.

    Raises:
        ValueError: If the command would reject the config.
    """
    model_cli = _registered_model_cli(model_name)
    token = _RUN_SUBCOMMAND.set(False)
    errors = io.StringIO()
    try:
        with _cli_warnings_filtered(), redirect_stderr(errors):
            model_cli(["--config", config_path, "--seed_everything", "false"])
    except SystemExit as error:  # how the parser rejects a config, after it writes why to stderr
        raise ValueError(
            f"`cellarium-ml {model_name} fit` rejects the config {config_path}:\n{errors.getvalue().strip()}"
        ) from error
    finally:
        _RUN_SUBCOMMAND.reset(token)
        # the files that configs load may have changed by the time a config is checked again
        cached_loaders.clear()


if __name__ == "__main__":
    main()
