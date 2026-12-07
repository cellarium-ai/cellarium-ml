# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

"""
Training what an api tool trains from the command line instead: a tool describes the module that it trains as a
:class:`TrainingSpec`, from which it either builds the module and trains it in the notebook
(:meth:`TrainingSpec.build_module`), or writes a run directory with a config for ``cellarium-ml <model> fit``
(:func:`write_cli_config`, which the tool's ``cli_config`` calls).

The values that a module takes from a :class:`CellariumData` (the statistics of a pass over the data, the highly
variable genes) are references in the spec (:class:`ModuleValue`, :class:`HighlyVariableGeneNames`). In the notebook
they are the values themselves; in a config they are read from a session (:meth:`CellariumData.save`) that is saved
in the run directory, and so are only ever written to one place.
"""

import importlib
import shutil
import sys
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from operator import attrgetter
from pathlib import Path
from typing import Any, Literal, ParamSpec, Protocol, TypeVar, cast

import numpy as np
import torch
import yaml

from cellarium.ml import CellariumModule
from cellarium.ml.api._session import highly_variable_gene_names, saved_hvg_file, saved_module_checkpoint
from cellarium.ml.api.cellariumdata import CellariumData, CellariumDataView, TrainedModule
from cellarium.ml.data import DistributedAnnDataCollection, DistributedDeltaCellsCollection
from cellarium.ml.utilities.data import AnnDataField

Accelerator = Literal["cpu", "mps", "cuda", "auto"]

_CONFIG_FILE = "config.yaml"
_SESSION_DIR = "session"
_LOGS_DIR = "logs"
# the data fields that a config reads: the counts and the genes (what the models of the api tools take from the data)
_BATCH_KEYS = ("x_ng", "var_names_g")


# ---- what a module takes from the data ----


@dataclass(frozen=True)
class ModuleValue:
    """The value ``attr`` (for example ``"model.std_g"``) of the module of ``cdata.trained_modules[key]``."""

    key: str
    attr: str

    @classmethod
    def of(cls, cdata: CellariumData, trained: TrainedModule, attr: str) -> "ModuleValue":
        """The value ``attr`` of ``trained``, which must be in ``cdata.trained_modules`` (under any key)."""
        key = next((key for key, value in cdata.trained_modules.items() if value is trained), None)
        if key is None:
            raise ValueError("The trained module is not in cdata.trained_modules.")
        return cls(key, attr)

    def resolve(self, cdata: CellariumData) -> Any:
        return attrgetter(self.attr)(cdata.trained_modules[self.key].module)


@dataclass(frozen=True)
class HighlyVariableGeneNames:
    """The names of the highly variable genes of ``cdata.hvg``, in the order of the genes of the data."""

    def resolve(self, cdata: CellariumData) -> list[str]:
        if cdata.hvg is None:
            raise ValueError("cdata.hvg is not set. See highly_variable_genes().")
        return cdata.hvg.index[cdata.hvg.to_numpy(dtype=bool)].astype(str).tolist()


@dataclass
class Component:
    """A class to instantiate and its init args, some of which may be :class:`ModuleValue` or
    :class:`HighlyVariableGeneNames`."""

    cls: type
    init_args: dict[str, Any] = field(default_factory=dict)

    def instantiate(self, cdata: CellariumData, **linked_init_args: Any) -> Any:
        return self.cls(**{name: _resolve(value, cdata) for name, value in self.init_args.items()}, **linked_init_args)


def _resolve(value: Any, cdata: CellariumData) -> Any:
    return value.resolve(cdata) if isinstance(value, (ModuleValue, HighlyVariableGeneNames)) else value


@dataclass
class TrainingSpec:
    """
    What an api tool trains, and how: a :class:`CellariumModule` and the epochs of its training.

    Args:
        subcommand: The model of the command line that trains this module: ``cellarium-ml <subcommand> fit``.
        model: The model.
        linked_init_args: The init args of the model that the command line derives from the data and the transforms
            (its ``LinkArguments``), with their values for ``cdata``. They are left out of a config.
        cpu_transforms: The transforms that run in the dataloader.
        transforms: The transforms that run on the accelerator.
        optim_fn: The optimizer of the parameters of the model, if it has any to optimize.
        optim_kwargs: The keyword arguments of ``optim_fn``.
        max_epochs: The maximum number of epochs of training.
        checkpoint_name: The file that the checkpoint of the trained module is saved to, in the run directory.
        after_training: What to do with the checkpoint (``{checkpoint}``) once training from the command line is done:
            the code that makes from it what the tool returns.
    """

    subcommand: str
    model: Component
    linked_init_args: dict[str, Any]
    cpu_transforms: list[Component]
    transforms: list[Component]
    optim_fn: type[torch.optim.Optimizer] | None
    optim_kwargs: dict[str, Any] | None
    max_epochs: int
    checkpoint_name: str
    after_training: str

    def build_module(self, cdata: CellariumData) -> CellariumModule:
        """The (untrained) module, with the values that it takes from ``cdata``."""
        return CellariumModule(
            cpu_transforms=[t.instantiate(cdata) for t in self.cpu_transforms] or None,
            transforms=[t.instantiate(cdata) for t in self.transforms] or None,
            model=self.model.instantiate(cdata, **self.linked_init_args),
            optim_fn=self.optim_fn,
            optim_kwargs=self.optim_kwargs,
        )


# ---- the tools that can write a config ----

_P = ParamSpec("_P")
_R = TypeVar("_R")
_C = TypeVar("_C", bound=Callable[..., Any])
_R_co = TypeVar("_R_co", covariant=True)
_C_co = TypeVar("_C_co", bound=Callable[..., Any], covariant=True)


class ToolWithCLIConfig(Protocol[_P, _R_co, _C_co]):
    """An api tool (a function) with a ``cli_config`` function, which writes a config for training from the command
    line what the tool trains."""

    @property
    def cli_config(self) -> _C_co: ...

    def __call__(self, *args: _P.args, **kwargs: _P.kwargs) -> _R_co: ...


def with_cli_config(cli_config: _C) -> Callable[[Callable[_P, _R]], ToolWithCLIConfig[_P, _R, _C]]:
    """A decorator that makes ``cli_config`` the ``cli_config`` attribute of the tool that it decorates."""

    def attach(tool: Callable[_P, _R]) -> ToolWithCLIConfig[_P, _R, _C]:
        tool.cli_config = cli_config  # type: ignore[attr-defined]
        return cast(ToolWithCLIConfig[_P, _R, _C], tool)

    return attach


# ---- writing a config ----


@dataclass(frozen=True)
class CLIConfig:
    """
    A run directory written by the ``cli_config`` of an api tool.

    Attributes:
        config_path: The config file.
        command: The command that trains the module.
        checkpoint_path: The checkpoint of the trained module, once the command has finished.
    """

    config_path: str
    command: str
    checkpoint_path: str

    def __repr__(self) -> str:
        return f"CLIConfig(command={self.command!r})"


def write_cli_config(
    cdata: CellariumData,
    output_dir: str,
    make_spec: Callable[[], TrainingSpec],
    accelerator: Accelerator,
    overwrite: bool,
) -> CLIConfig:
    """
    Write the run directory ``output_dir`` for training from the command line the module of the spec that
    ``make_spec`` makes (which computes, in the notebook, what the module takes from the data and is not computed
    yet), print the command that trains it, and return a :class:`CLIConfig`.

    The run directory holds:

    * ``config.yaml``: the config of ``cellarium-ml <subcommand> fit``, checked as the command checks it;
    * ``session/``: ``cdata`` saved with :meth:`CellariumData.save` once the spec is made, from which the config reads
      what the module takes from the data. It is never written again, so what the config reads cannot change;
    * once the command runs: the checkpoint of the trained module, and ``logs/`` (the metrics, and the checkpoint of
      each epoch, to resume training from).

    Raises:
        ValueError: If ``cdata`` is a view, or its data cannot be read by a config, or the command would reject the
            config.
        FileExistsError: If ``output_dir`` is not empty and not ``overwrite``.
    """
    data_config = _data_config(cdata)  # all that can be checked before the spec is made (maybe after a pass)
    run_dir = Path(output_dir).expanduser().resolve()
    _check_run_dir(run_dir, overwrite)
    spec = make_spec()

    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    session_dir = run_dir / _SESSION_DIR
    cdata.save(str(session_dir))

    checkpoint_path = run_dir / spec.checkpoint_name
    config = {
        "trainer": _trainer_config(spec, run_dir, checkpoint_path, accelerator),
        "model": _model_config(spec, session_dir),
        "data": data_config,
    }
    config_path = run_dir / _CONFIG_FILE
    command = f"{_cellarium_ml_executable()} {spec.subcommand} fit --config {config_path}"
    with open(config_path, "w") as config_file:
        config_file.write(_header(command, checkpoint_path, session_dir))
        yaml.dump(config, config_file, Dumper=_ConfigDumper, sort_keys=False)

    from cellarium.ml.cli import check_config  # the cli imports every model

    check_config(spec.subcommand, str(config_path))

    print(
        f"Wrote the config {config_path}\n"
        "(it reads the statistics and genes that the model uses from the session saved next to it).\n\n"
        "To train, run (for example in tmux):\n\n"
        f"    {command}\n\n"
        f"When training is done, the trained module is {checkpoint_path}:\n\n"
        + _indent(spec.after_training.format(checkpoint=str(checkpoint_path)))
    )
    return CLIConfig(config_path=str(config_path), command=command, checkpoint_path=str(checkpoint_path))


def _check_run_dir(run_dir: Path, overwrite: bool) -> None:
    if not run_dir.exists() or not any(run_dir.iterdir()):
        return
    if not overwrite:
        raise FileExistsError(
            f"{run_dir} is not empty. Pass overwrite=True to replace it, or choose another output_dir."
        )
    if not (run_dir / _CONFIG_FILE).exists():
        # overwrite=True removes the directory: only one that was written here
        raise FileExistsError(
            f"{run_dir} is not empty and has no {_CONFIG_FILE}: it is not a run directory to replace."
        )


def _data_config(cdata: CellariumData) -> dict[str, Any]:
    """The ``data`` section of a config that reads the cells of ``cdata`` as its datamodule does."""
    if isinstance(cdata, CellariumDataView):
        raise ValueError(
            "A config cannot read the cells of a view. Write them to a dataset of their own and open that, then use "
            "it in place of the view:\n\n"
            '    view.to_deltacells("gs://bucket/my_cells")  # or a local directory\n'
            '    cells = CellariumData.from_deltacells("gs://bucket/my_cells")\n'
            "    cells.hvg = view.hvg\n"
        )
    datamodule = cdata.datamodule
    dadc = datamodule.dadc
    if isinstance(dadc, DistributedDeltaCellsCollection):
        assert cdata._deltacells_uri is not None
        init_args = {"uri": _absolute(cdata._deltacells_uri), **cdata._deltacells_kwargs}
        if isinstance(init_args.get("cache_dir"), str):
            init_args["cache_dir"] = _absolute(init_args["cache_dir"])
        dadc_config = {"class_path": _import_path(DistributedDeltaCellsCollection), "init_args": init_args}
    elif isinstance(dadc, DistributedAnnDataCollection):
        dadc_config = {
            "class_path": _import_path(DistributedAnnDataCollection),
            "init_args": {
                "filenames": [_absolute(filename) for filename in dadc.filenames],
                "limits": [int(limit) for limit in dadc.limits],  # so the files are not read to find their sizes
                "max_cache_size": dadc.max_cache_size,
                "obs_columns_to_validate": [],  # the config reads no obs column
            },
        }
    else:
        raise ValueError(f"A config cannot read the cells of a {type(dadc).__name__}.")

    batch_keys = {}
    for name in _BATCH_KEYS:
        batch_field = datamodule.batch_keys[name]
        assert isinstance(batch_field, AnnDataField)
        try:
            batch_keys[name] = _field_config(batch_field)
        except ValueError as error:
            hint = (
                " (CellariumData made with var_names_make_unique=True or var_names_strip_ensembl_version=True "
                "converts the gene names with a function that a config cannot name)"
                if name == "var_names_g"
                else ""
            )
            raise ValueError(f"The data field {name!r} cannot be read by a config{hint}: {error}") from error

    # the other arguments of the datamodule, as they are now (the fields read only for prediction are not for a fit)
    arguments = {
        name: getattr(datamodule, name, value)
        for name, value in datamodule.hparams.items()
        if name not in ("dadc", "batch_keys", "predict_batch_keys")
    }
    return {"dadc": dadc_config, "batch_keys": batch_keys, **_render(arguments, None)}


def _field_config(batch_field: AnnDataField) -> dict[str, Any]:
    config: dict[str, Any] = {"attr": batch_field.attr}
    if batch_field.key is not None:
        config["key"] = batch_field.key
    if batch_field.convert_fn is not None:
        config["convert_fn"] = _import_path(batch_field.convert_fn)
    return config


def _trainer_config(spec: TrainingSpec, run_dir: Path, checkpoint_path: Path, accelerator: Accelerator) -> dict:
    return {
        "accelerator": accelerator,
        "devices": 1,
        "max_epochs": spec.max_epochs,
        "log_every_n_steps": 1,
        "default_root_dir": str(run_dir),
        "logger": {
            "class_path": "lightning.pytorch.loggers.CSVLogger",
            "init_args": {"save_dir": str(run_dir), "name": _LOGS_DIR},
        },
        "callbacks": [
            {"class_path": "cellarium.ml.callbacks.SaveFinalCheckpoint", "init_args": {"path": str(checkpoint_path)}}
        ],
    }


def _model_config(spec: TrainingSpec, session_dir: Path) -> dict:
    config: dict[str, Any] = {}
    if spec.cpu_transforms:
        config["cpu_transforms"] = _render(spec.cpu_transforms, session_dir)
    if spec.transforms:
        config["transforms"] = _render(spec.transforms, session_dir)
    config["model"] = _render(spec.model, session_dir)
    if spec.optim_fn is not None:
        config["optim_fn"] = _import_path(spec.optim_fn)
        config["optim_kwargs"] = _render(spec.optim_kwargs or {}, session_dir)
    return config


# ---- rendering values as YAML ----


@dataclass(frozen=True)
class _Tagged:
    """A mapping written with a YAML tag, such as ``!CheckpointLoader``."""

    tag: str
    mapping: dict[str, Any]


class _ConfigDumper(yaml.SafeDumper):
    def ignore_aliases(self, data: Any) -> bool:
        return True  # write every value where it is used, as a person would


_ConfigDumper.add_representer(_Tagged, lambda dumper, value: dumper.represent_mapping(value.tag, value.mapping))


def _render(value: Any, session_dir: Path | None) -> Any:
    """``value`` as the YAML of a config, with the values taken from the data read from the session ``session_dir``."""
    if isinstance(value, (ModuleValue, HighlyVariableGeneNames)):
        if session_dir is None:
            raise ValueError(f"{value} is read from a saved session, but there is none here.")
        if isinstance(value, ModuleValue):
            return _Tagged(
                "!CheckpointLoader",
                {"file_path": str(saved_module_checkpoint(session_dir, value.key)), "attr": value.attr},
            )
        return _Tagged(
            "!FileLoader",
            {
                "file_path": str(saved_hvg_file(session_dir)),
                "loader_fn": "pandas.read_parquet",
                "convert_fn": _import_path(highly_variable_gene_names),
            },
        )
    if isinstance(value, Component):
        config: dict[str, Any] = {"class_path": _import_path(value.cls)}
        if value.init_args:
            config["init_args"] = _render(value.init_args, session_dir)
        return config
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_render(item, session_dir) for item in value]
    if isinstance(value, dict):
        return {str(key): _render(item, session_dir) for key, item in value.items()}
    if isinstance(value, type) or callable(value):
        return _import_path(value)
    raise ValueError(f"{type(value).__name__} values cannot be written to a config: {value!r}")


def _import_path(obj: Any) -> str:
    """The shortest import path of ``obj`` (``"torch.optim.Adam"`` rather than ``"torch.optim.adam.Adam"``)."""
    module, qualname = getattr(obj, "__module__", None), getattr(obj, "__qualname__", None)
    if not module or not qualname or "<" in qualname:
        raise ValueError(f"{obj!r} has no import path (it must be a class or a function defined at module level).")
    parts = module.split(".")
    for end in range(1, len(parts) + 1):
        candidate = ".".join(parts[:end])
        try:
            if attrgetter(qualname)(importlib.import_module(candidate)) is obj:
                return f"{candidate}.{qualname}"
        except (ImportError, AttributeError):
            continue
    raise ValueError(f"{obj!r} has no import path (it is not {module}.{qualname}).")


def _absolute(path: str) -> str:
    """A local ``path`` made absolute, so that the command can run from any directory; a URL is unchanged."""
    return path if "://" in path else str(Path(path).expanduser().resolve())


def _cellarium_ml_executable() -> str:
    """The ``cellarium-ml`` of this Python environment (where the config was checked), if it has one."""
    executable = Path(sys.executable).with_name("cellarium-ml")
    if executable.exists():
        return str(executable)
    warnings.warn(
        "This Python environment has no cellarium-ml executable: run the cellarium-ml of an environment "
        "with the same version of cellarium-ml.",
        stacklevel=3,
    )
    return "cellarium-ml"


def _header(command: str, checkpoint_path: Path, session_dir: Path) -> str:
    lines = [
        f"Written by cellarium.ml.api on {datetime.now():%Y-%m-%d %H:%M}. Train with:",
        "",
        f"  {command}",
        "",
        f"The statistics and genes that the model uses are read from the session saved in {session_dir}",
        "(open it with CellariumData.load to see the data as it was). The trained module is saved to",
        f"{checkpoint_path}; the metrics and the checkpoint of each epoch are in {_LOGS_DIR}/ (resume from",
        "a checkpoint by adding --ckpt_path <checkpoint> to the command).",
    ]
    return "".join(f"# {line}".rstrip() + "\n" for line in lines) + "\n"


def _indent(text: str) -> str:
    return "".join(f"    {line}\n" for line in text.splitlines())
