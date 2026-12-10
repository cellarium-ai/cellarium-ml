# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause


import signal
import warnings
from collections.abc import Callable, Iterator
from functools import partial
from typing import Any, Literal, NamedTuple

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import torch
from anndata import AnnData
from torch.utils.data import DataLoader, Dataset, get_worker_info

from cellarium.ml.data import DistributedCollection, IterableDistributedAnnDataCollectionDataset
from cellarium.ml.transforms.base import Stage
from cellarium.ml.utilities.core import FunctionComposer, train_val_split
from cellarium.ml.utilities.data import AnnDataField, collate_fn


class _SentValue(NamedTuple):
    """A value of a batch that the dataloader worker ``worker`` sends whole, as its version ``version``."""

    worker: int
    version: int
    value: np.ndarray


class _SameValue(NamedTuple):
    """What the dataloader worker ``worker`` sends in place of a value equal to its version ``version``, sent before."""

    worker: int
    version: int


class _SendSharedValuesOnce:
    """
    The ``collate_fn`` of a :func:`make_dataloader` with workers: ``collate_fn``, after which, in a worker, the NumPy
    array of each key ending in ``_g`` (one value for all the cells of the batch, such as the gene names
    ``var_names_g``) is sent whole only when it differs from the one that the worker sent last for the key, and is
    otherwise replaced by a reference to that one. The gene names of ~60k genes are megabytes of Python strings to
    pickle in the worker and to unpickle in the main process, which for a pass over ~100M cells in batches of a few
    thousand cells took a third of the time of the pass. The main process puts the values back
    (:class:`_SharedValuesOnceDataLoader`).
    """

    def __init__(self, collate_fn: Callable) -> None:
        self.collate_fn = collate_fn
        self._sent: dict[str, _SentValue] = {}  # in each worker, the value it sent last for each key

    def __call__(self, batch: Any) -> Any:
        collated = self.collate_fn(batch)
        worker = get_worker_info()
        if worker is None or not isinstance(collated, dict):
            return collated  # in the main process nothing is sent
        out = dict(collated)
        for key, value in collated.items():
            if not (key.endswith("_g") and isinstance(value, np.ndarray)):
                continue
            sent = self._sent.get(key)
            if sent is not None and (sent.value is value or np.array_equal(sent.value, value)):
                out[key] = _SameValue(worker.id, sent.version)
            else:
                out[key] = self._sent[key] = _SentValue(worker.id, 0 if sent is None else sent.version + 1, value)
        return out


def _put_back_shared_values(batch: Any, received: dict[tuple[int, str], _SentValue]) -> Any:
    """
    The ``batch`` from a worker with its values put back in place of the references of :class:`_SendSharedValuesOnce`,
    from ``received``, the values sent whole so far (which this updates). A worker's batches arrive in the order in
    which it made them, so a reference always comes after the value it refers to.
    """
    if not isinstance(batch, dict):
        return batch
    out = {}
    for key, value in batch.items():
        if isinstance(value, _SentValue):
            received[(value.worker, key)] = value
            value = value.value
        elif isinstance(value, _SameValue):
            sent = received.get((value.worker, key))
            if sent is None or sent.version != value.version:
                raise RuntimeError(
                    f"Dataloader worker {value.worker} referred to version {value.version} of {key!r}, which it did "
                    "not send."
                )
            value = sent.value
        out[key] = value
    return out


class _SharedValuesOnceDataLoader(DataLoader):
    """
    A ``DataLoader`` whose workers send the arrays of the keys ending in ``_g`` only when they change (with the
    ``collate_fn`` :class:`_SendSharedValuesOnce`): it puts them back in the batches that it yields, which are those
    of an ordinary ``DataLoader``.
    """

    def __iter__(self) -> Iterator[Any]:  # type: ignore[override]
        # kept with the dataloader: persistent workers keep the record of what they sent from one iteration to the next
        if not hasattr(self, "_received"):
            self._received: dict[tuple[int, str], _SentValue] = {}
            self._unfinished = False
        iterator = getattr(self, "_iterator", None)  # set only with persistent workers
        if self._unfinished and iterator is not None:
            # the last iteration was left before its end (as by Lightning's sanity check, or `limit_train_batches`):
            # the batches that its workers made and that were not taken are dropped as the next iteration starts, and
            # with them, maybe, values that their later batches refer to. So new workers take their place
            iterator._shutdown_workers()
            self._iterator = None
        self._unfinished = True
        for batch in super().__iter__():
            yield _put_back_shared_values(batch, self._received)
        self._unfinished = False


def _share_tensors_by_file_name() -> None:
    """
    Make dataloader workers pass the tensors of a batch to the main process by the name of a shared-memory file,
    rather than by a file descriptor (PyTorch's default on Linux), for which the main process makes a round trip over
    a socket to the worker for every tensor (three for a sparse CSR tensor). For a pass over ~100M cells in batches of
    a few thousand cells, those round trips took half of the time of the main process and kept the workers waiting
    for it, so that the pass took 1.7 times as long.

    This is a setting of the process, which the workers inherit. The shared-memory files are deleted as the tensors
    are freed; those of a process that is killed may be left in ``/dev/shm``.
    """
    if "file_system" in torch.multiprocessing.get_all_sharing_strategies():
        torch.multiprocessing.set_sharing_strategy("file_system")


def _ignore_sigint_in_worker(worker_id: int) -> None:
    """
    The ``worker_init_fn`` of the dataloaders with workers: the worker ignores SIGINT, and so does the
    ``torch_shm_manager`` that it starts for its shared-memory files (an ignored signal stays ignored across
    ``exec``).

    An interruption is for the main process, which stops the workers itself as the iteration ends. But an interrupt
    may reach every process: Jupyter in VS Code sends SIGINT to each descendant of the kernel, and Ctrl-C in a
    terminal to the whole process group. A ``torch_shm_manager`` has no handler of SIGINT, so it would die, and the
    next tensor that is freed whose file it managed, in a worker or in the main process, would make torch abort the
    process (SIGABRT, a crash of the kernel in a notebook), leaving the files in ``/dev/shm``.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def make_dataloader(
    dataset: Dataset,
    *,
    collate_fn: Callable,
    num_workers: int = 0,
    prefetch_factor: int | None = None,
    persistent_workers: bool = False,
    pin_memory: bool = False,
) -> DataLoader:
    """
    A ``DataLoader`` of ``dataset``, whose items (batches) are made by ``collate_fn``. With workers, the batches go
    from the workers to the main process faster than with an ordinary ``DataLoader``, and are the same: the tensors
    go by the names of shared-memory files (see :func:`_share_tensors_by_file_name`), and the arrays of the keys
    ending in ``_g``, such as ``var_names_g``, are sent by each worker only when they change (see
    :class:`_SendSharedValuesOnce`).
    """
    arguments: dict[str, Any] = dict(
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        persistent_workers=persistent_workers,
        pin_memory=pin_memory,
    )
    if num_workers == 0:
        return DataLoader(dataset, collate_fn=collate_fn, **arguments)
    _share_tensors_by_file_name()
    return _SharedValuesOnceDataLoader(
        dataset,
        collate_fn=_SendSharedValuesOnce(collate_fn),
        worker_init_fn=_ignore_sigint_in_worker,
        **arguments,
    )


class CellariumAnnDataDataModule(pl.LightningDataModule):
    """
    DataModule for :class:`~cellarium.ml.data.IterableDistributedAnnDataCollectionDataset`.

    Example::

        >>> from cellarium.ml import CellariumAnnDataDataModule
        >>> from cellarium.ml.data import DistributedAnnDataCollection
        >>> from cellarium.ml.utilities.data import AnnDataField, densify

        >>> dm = CellariumAnnDataDataModule(
        ...     DistributedAnnDataCollection(
        ...         "gs://bucket-name/folder/adata{000..005}.h5ad",
        ...         shard_size=10_000,
        ...     ),
        ...     max_cache_size=2,
        ...     batch_keys={
        ...         "x_ng": AnnDataField(attr="X", convert_fn=densify),
        ...         "var_names_g": AnnDataField(attr="var_names"),
        ...     },
        ...     batch_size=5000,
        ...     iteration_strategy="cache_efficient",
        ...     shuffle=True,
        ...     shuffle_seed=0,
        ...     drop_last_indices=True,
        ...     num_workers=4,
        ... )
        >>> dm.setup()
        >>> for batch in dm.train_dataloader():
        ...     print(batch.keys())  # x_ng, var_names_g

    Args:
        dadc:
            An instance of a :class:`~cellarium.ml.data.DistributedCollection` (for example
            :class:`~cellarium.ml.data.DistributedAnnDataCollection` or
            :class:`~cellarium.ml.data.DistributedDeltaCellsCollection`) or :class:`AnnData`.
        batch_keys:
            Dictionary that specifies which attributes and keys of the :attr:`dadc` to return
            in the batch data and how to convert them. Keys must correspond to
            the input keys of the transforms or the model. Values must be instances of
            :class:`cellarium.ml.utilities.data.AnnDataField`.
        predict_batch_keys:
            Further fields, as in :attr:`batch_keys`, that only the prediction dataloader returns, such as the cell
            names ``obs_names_n`` that predictions are written with: training does not read them.
        batch_size:
            How many samples per batch to load.
        iteration_strategy:
            Strategy to use for iterating through the dataset. Options are ``same_order`` and ``cache_efficient``.
            ``same_order`` will iterate through the dataset in the same order independent of the number of replicas
            and workers. ``cache_efficient`` will try to minimize the amount of anndata files fetched by each worker.
        val_iteration_strategy:
            Strategy to use for iterating through the validation dataset. Options are ``same_order`` and
            ``cache_efficient``. ``same_order`` will iterate through the dataset in the same order independent of
            the number of replicas and workers. ``cache_efficient`` will try to minimize the amount of anndata files
            fetched by each worker.
        shuffle:
            If ``True``, the data is reshuffled at every epoch.
        shuffle_seed:
            Random seed used to shuffle the sampler if :attr:`shuffle=True`.
        drop_last_indices:
            If ``True``, then the sampler will drop the tail of the data
            to make it evenly divisible across the number of replicas. If ``False``,
            the sampler will add extra indices to make the data evenly divisible across
            the replicas.
        drop_incomplete_batch:
            If ``True``, the dataloader will drop the incomplete batch if the dataset size is not divisible by
            the batch size.
        train_size:
            Size of the train split. If :class:`float`, should be between ``0.0`` and ``1.0`` and represent
            the proportion of the dataset to include in the train split. If :class:`int`, represents
            the absolute number of train samples. If ``None``, the value is automatically set to the complement
            of the ``val_size``.
        val_size:
            Size of the validation split. If :class:`float`, should be between ``0.0`` and ``1.0`` and represent
            the proportion of the dataset to include in the validation split. If :class:`int`, represents
            the absolute number of validation samples. If ``None``, the value is set to the complement of
            the ``train_size``. If ``train_size`` is also ``None``, it will be set to ``0``.
        worker_seed:
            Random seed used to seed the workers. If ``None``, then the workers will not be seeded.
            The seed of the individual worker is computed based on the ``worker_seed``, global worker id,
            and the epoch. Note that the this seed affects ``cpu_transforms`` when they are used.
            When resuming training, the seed should be set to a different value to ensure that the
            workers are not seeded with the same seed as the previous run.
        test_mode:
            If ``True`` enables tracking of cache and worker informations.
        prefetch_lookahead:
            For collections that can prefetch (for example
            :class:`~cellarium.ml.data.DistributedDeltaCellsCollection`), the number of upcoming shards that each
            worker announces ahead of time so they are fetched in the background. Ignored by other collections.
        num_workers:
            How many subprocesses to use for data loading. ``0`` means that the data will be loaded in the main process.
        prefetch_factor:
            Number of batches loaded in advance by each worker. 2 means there will be a total of 2 * num_workers batches
            prefetched across all workers. (default value depends on the set value for num_workers. If value of
            ``num_workers=0`` default is ``None``. Otherwise, if value of ``num_workers > 0`` default is ``2``)
        persistent_workers:
            If ``True``, the data loader will not shut down the worker processes after a dataset has been consumed once.
            This allows to maintain the workers ``Dataset`` instances alive.
        pin_memory:
            If ``True``, the data loader will copy Tensors into device/CUDA pinned memory before returning them.
            This enables faster host-to-device transfers when training on GPU.
    """

    def __init__(
        self,
        dadc: DistributedCollection | AnnData,
        # IterableDistributedAnnDataCollectionDataset args
        batch_keys: dict[str, dict[str, AnnDataField] | AnnDataField] | None = None,
        predict_batch_keys: dict[str, dict[str, AnnDataField] | AnnDataField] | None = None,
        batch_size: int = 1,
        iteration_strategy: Literal["same_order", "cache_efficient"] = "cache_efficient",
        val_iteration_strategy: Literal["same_order", "cache_efficient"] = "same_order",
        shuffle: bool = False,
        shuffle_seed: int = 0,
        drop_last_indices: bool = False,
        drop_incomplete_batch: bool = False,
        train_size: float | int | None = None,
        val_size: float | int | None = None,
        pred_size: float | int | None = None,
        worker_seed: int | None = None,
        test_mode: bool = False,
        prefetch_lookahead: int = 2,
        # DataLoader args
        num_workers: int = 0,
        prefetch_factor: int | None = None,
        persistent_workers: bool = False,
        pin_memory: bool = False,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)
        # Don't save dadc to the checkpoint
        self.hparams["dadc"] = None

        self.dadc = dadc
        # IterableDistributedAnnDataCollectionDataset args
        self.batch_keys = batch_keys or {}
        self.predict_batch_keys = predict_batch_keys or {}
        self.batch_size = batch_size
        self.iteration_strategy = iteration_strategy
        self.shuffle = shuffle
        self.shuffle_seed = shuffle_seed
        self.val_iteration_strategy = val_iteration_strategy
        self.drop_last_indices = drop_last_indices
        self.n_train, self.n_val = train_val_split(len(dadc), train_size, val_size)
        if pred_size is not None:
            _, self.n_pred = train_val_split(len(dadc), None, pred_size)
        else:
            self.n_pred = len(dadc)
        self.worker_seed = worker_seed
        self.test_mode = test_mode
        self.prefetch_lookahead = prefetch_lookahead
        # DataLoader args
        self.num_workers = num_workers
        self.collate_fn = collate_fn
        self.drop_incomplete_batch = drop_incomplete_batch
        self.prefetch_factor = prefetch_factor
        self.persistent_workers = persistent_workers
        self.pin_memory = pin_memory

    def prepare_data(self) -> None:
        """
        Prepare the data collection for reading the fields in :attr:`batch_keys` and :attr:`predict_batch_keys` (for
        example, make the needed metadata columns local). Lightning calls this once per node before any worker starts,
        so that concurrent processes do not all fetch the same data.
        """
        if isinstance(self.dadc, DistributedCollection):
            self.dadc.prepare(self.batch_keys_of("predict"))

    def batch_keys_of(self, stage: str) -> dict[str, dict[str, AnnDataField] | AnnDataField]:
        """
        The fields that the dataloader of ``stage`` returns: :attr:`batch_keys`, and for ``"predict"`` also
        :attr:`predict_batch_keys` (those of :attr:`batch_keys` take precedence).
        """
        if stage != "predict":
            return dict(self.batch_keys)
        return {**self.predict_batch_keys, **self.batch_keys}

    def setup(self, stage: str | None = None) -> None:
        """
        .. note::
           setup is called from every process across all the nodes. Setting state here is recommended.

        .. note::
            :attr:`val_dataset` is not shuffled and uses the ``same_order`` iteration strategy.

        """
        if stage == "fit":
            self.train_dataset = IterableDistributedAnnDataCollectionDataset(
                dadc=self.dadc,
                batch_keys=self.batch_keys,
                batch_size=self.batch_size,
                iteration_strategy=self.iteration_strategy,
                shuffle=self.shuffle,
                shuffle_seed=self.shuffle_seed,
                drop_last_indices=self.drop_last_indices,
                drop_incomplete_batch=self.drop_incomplete_batch,
                worker_seed=self.worker_seed,
                test_mode=self.test_mode,
                prefetch_lookahead=self.prefetch_lookahead,
                start_idx=0,
                end_idx=self.n_train,
            )

        if stage in {"fit", "validate"}:
            self.val_dataset = IterableDistributedAnnDataCollectionDataset(
                dadc=self.dadc,
                batch_keys=self.batch_keys,
                batch_size=self.batch_size,
                iteration_strategy=self.val_iteration_strategy,
                shuffle=False,
                shuffle_seed=self.shuffle_seed,
                drop_last_indices=self.drop_last_indices,
                drop_incomplete_batch=self.drop_incomplete_batch,
                worker_seed=self.worker_seed,
                test_mode=self.test_mode,
                prefetch_lookahead=self.prefetch_lookahead,
                start_idx=self.n_train,
                end_idx=self.n_train + self.n_val,
            )

        if stage == "predict":
            self.predict_dataset = IterableDistributedAnnDataCollectionDataset(
                dadc=self.dadc,
                batch_keys=self.batch_keys_of("predict"),
                batch_size=self.batch_size,
                iteration_strategy=self.iteration_strategy,
                shuffle=self.shuffle,
                shuffle_seed=self.shuffle_seed,
                drop_last_indices=self.drop_last_indices,
                drop_incomplete_batch=self.drop_incomplete_batch,
                worker_seed=self.worker_seed,
                test_mode=self.test_mode,
                prefetch_lookahead=self.prefetch_lookahead,
                start_idx=len(self.dadc) - self.n_pred,
                end_idx=len(self.dadc),
            )

        if stage == "test":
            self.test_dataset = IterableDistributedAnnDataCollectionDataset(
                dadc=self.dadc,
                batch_keys=self.batch_keys,
                batch_size=self.batch_size,
                iteration_strategy=self.iteration_strategy,
                shuffle=self.shuffle,
                shuffle_seed=self.shuffle_seed,
                drop_last_indices=self.drop_last_indices,
                drop_incomplete_batch=self.drop_incomplete_batch,
                worker_seed=self.worker_seed,
                test_mode=self.test_mode,
                prefetch_lookahead=self.prefetch_lookahead,
            )

    def _effective_collate_fn(self, stage: Stage) -> Callable:
        """
        The ``collate_fn`` to use for a dataloader of the given ``stage`` constructed right now.

        If a :class:`~cellarium.ml.core.CellariumModule` with ``cpu_transforms`` is attached to this
        datamodule's trainer *and* a trainer stage (fit/validate/test/predict/sanity-check) is actively
        running, the CPU transforms that are active in ``stage`` are composed onto :attr:`collate_fn`
        for this dataloader only. The ``stage`` is the one of the dataloader being built (not of the
        trainer), so that e.g. the validation dataloader of a ``fit`` skips the transforms that are
        not active in ``"validate"``.

        This is computed fresh on every call rather than mutating :attr:`collate_fn` in place, so that:

        * a dataloader requested outside of an active trainer run (e.g. this datamodule reused directly,
          or after the previous run raised an exception or was interrupted) never picks up CPU transforms
          it didn't ask for, and
        * nothing needs to be undone -- there is no persisted state to leave stale.
        """
        trainer = getattr(self, "trainer", None)
        if trainer is not None and trainer.state.stage is not None:
            module = getattr(trainer, "lightning_module", None)
            if module is not None:
                if getattr(module, "pipeline", None) is not None:
                    cpu_transforms = module.cpu_transforms
                    if len(cpu_transforms) > 0:
                        return FunctionComposer(
                            first_applied=self.collate_fn,
                            second_applied=partial(cpu_transforms.transform, stage=stage),
                        )
        return self.collate_fn

    def _dataloader(self, dataset: Dataset, stage: Stage) -> DataLoader:
        """The dataloader of ``dataset``, for the ``stage``, with the dataloader settings of this datamodule."""
        return make_dataloader(
            dataset,
            collate_fn=self._effective_collate_fn(stage),
            num_workers=self.num_workers,
            prefetch_factor=self.prefetch_factor,
            persistent_workers=self.persistent_workers,
            pin_memory=self.pin_memory,
        )

    def train_dataloader(self) -> DataLoader:
        """Training dataloader."""
        return self._dataloader(self.train_dataset, "train")

    def val_dataloader(self) -> DataLoader:
        """Validation dataloader."""
        return self._dataloader(self.val_dataset, "validate")

    def predict_dataloader(self) -> DataLoader:
        """Prediction dataloader."""
        return self._dataloader(self.predict_dataset, "predict")

    def test_dataloader(self) -> DataLoader:
        """Test dataloader."""
        return self._dataloader(self.test_dataset, "test")

    def state_dict(self) -> dict[str, Any]:
        assert self.trainer is not None
        state = {
            "iteration_strategy": self.iteration_strategy,
            "num_workers": self.num_workers,
            "num_replicas": self.trainer.num_devices,
            "num_nodes": self.trainer.num_nodes,
            "batch_size": self.batch_size,
            "accumulate_grad_batches": self.trainer.accumulate_grad_batches,
            "shuffle": self.shuffle,
            "shuffle_seed": self.shuffle_seed,
            "drop_last_indices": self.drop_last_indices,
            "drop_incomplete_batch": self.drop_incomplete_batch,
            "n_train": self.n_train,
            "worker_seed": self.worker_seed,
            "epoch": self.trainer.current_epoch,
            "resume_step": self.trainer.global_step,
        }
        return state

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if hasattr(self, "train_dataset"):
            assert self.trainer is not None
            if state_dict["iteration_strategy"] != self.iteration_strategy:
                raise ValueError(
                    "Cannot resume training with a different iteration strategy. "
                    f"Expected {self.iteration_strategy}, got {state_dict['iteration_strategy']}."
                )
            if state_dict["num_workers"] != self.num_workers:
                raise ValueError(
                    "Cannot resume training with a different number of workers. "
                    f"Expected {self.num_workers}, got {state_dict['num_workers']}."
                )
            if state_dict["num_replicas"] != self.trainer.num_devices:
                raise ValueError(
                    "Cannot resume training with a different number of replicas. "
                    f"Expected {self.trainer.num_devices}, got {state_dict['num_replicas']}."
                )
            if state_dict["num_nodes"] != self.trainer.num_nodes:
                raise ValueError(
                    "Cannot resume training with a different number of nodes. "
                    f"Expected {self.trainer.num_nodes}, got {state_dict['num_nodes']}."
                )
            if state_dict["batch_size"] != self.batch_size:
                raise ValueError(
                    "Cannot resume training with a different batch size. "
                    f"Expected {self.batch_size}, got {state_dict['batch_size']}."
                )
            if state_dict["accumulate_grad_batches"] != self.trainer.accumulate_grad_batches:
                raise ValueError(
                    "Cannot resume training with a different accumulate grad batches. "
                    f"Expected {self.trainer.accumulate_grad_batches}, got {state_dict['accumulate_grad_batches']}."
                )
            if state_dict["shuffle"] != self.shuffle:
                raise ValueError(
                    "Cannot resume training with a different shuffle value. "
                    f"Expected {self.shuffle}, got {state_dict['shuffle']}."
                )
            if state_dict["shuffle_seed"] != self.shuffle_seed:
                raise ValueError(
                    "Cannot resume training with a different shuffle seed. "
                    f"Expected {self.shuffle_seed}, got {state_dict['shuffle_seed']}."
                )
            if state_dict["drop_last_indices"] != self.drop_last_indices:
                raise ValueError(
                    "Cannot resume training with a different drop_last_indices value. "
                    f"Expected {self.drop_last_indices}, got {state_dict['drop_last_indices']}."
                )
            if state_dict["drop_incomplete_batch"] != self.drop_incomplete_batch:
                raise ValueError(
                    "Cannot resume training with a different drop_incomplete_batch value. "
                    f"Expected {self.drop_incomplete_batch}, got {state_dict['drop_incomplete_batch']}."
                )
            if state_dict["n_train"] != self.n_train:
                raise ValueError(
                    "Cannot resume training with a different train size. "
                    f"Expected {self.n_train}, got {state_dict['n_train']}."
                )
            if (self.worker_seed is not None) and (state_dict["worker_seed"] == self.worker_seed):
                warnings.warn(
                    "Resuming training with the same worker seed as the previous run. "
                    "This may lead to repeated behavior in the workers upon resuming training."
                )

            self.train_dataset.load_state_dict(state_dict)

    @property
    def var_names_g(self):
        if "var_names_g" not in self.batch_keys:
            raise ValueError("var_names_g is not available in the batch keys.")
        anndata_field = self.batch_keys["var_names_g"]
        assert isinstance(anndata_field, AnnDataField)
        return anndata_field(self.dadc.reference_adata if isinstance(self.dadc, DistributedCollection) else self.dadc)

    def obs_key_nunique(self, key: str):
        if isinstance(self.dadc, DistributedCollection):
            return self.dadc.obs_key_nunique(key)
        if key not in self.dadc.obs:
            raise ValueError(f"Key '{key}' not found in obs columns: {list(self.dadc.obs.columns)}")
        return self.dadc.obs[key].nunique()

    def obs_is_categorical(self, key: str) -> bool:
        """Whether the ``obs`` column ``key`` is categorical (from the schema of the data, without reading values)."""
        if isinstance(self.dadc, DistributedCollection):
            return self.dadc.obs_is_categorical(key)
        if key not in self.dadc.obs:
            raise ValueError(f"Key '{key}' not found in obs columns: {list(self.dadc.obs.columns)}")
        return isinstance(self.dadc.obs[key].dtype, pd.CategoricalDtype)
