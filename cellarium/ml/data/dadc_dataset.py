# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

import math
import random
from collections import Counter
from collections.abc import Iterable, Iterator
from typing import Any, Literal

import numpy as np
import torch
from anndata import AnnData
from torch.utils._pytree import tree_map
from torch.utils.data import IterableDataset

from cellarium.ml.data.distributed_collection import DistributedCollection
from cellarium.ml.utilities.data import AnnDataField
from cellarium.ml.utilities.distributed import get_rank_and_num_replicas, get_worker_info


class IterableDistributedAnnDataCollectionDataset(IterableDataset):
    r"""
    Iterable DistributedAnnDataCollection Dataset.

    When :attr:`shuffle` is set to ``True`` then the iterator yields datapoints that are
    uniformly sampled from the entire dataset. Typical use cases include training variational
    models using the stochastic gradient descent algorithm.

    In order to maximize buffer usage, we only shuffle shards and datapoints within individual
    shards (and not across shards). Therefore, to achieve unbiased pseudo-random uniform sampling,
    it is imperative that the shards themselves contain datapoints that are uniformly sampled
    from the entire dataset. If correlations exist between datapoints in a given shard (e.g. all
    cells coming from the same tissue or experiment), then this assumption is violated. It is
    the user's responsibility to prepare appropriately shuffled data shards.

    Example::

        >>> from cellarium.ml.data import (
        ...     DistributedAnnDataCollection,
        ...     IterableDistributedAnnDataCollectionDataset,
        ... )
        >>> from cellarium.ml.utilities.data import AnnDataField, densify

        >>> dadc = DistributedAnnDataCollection(
        ...     "gs://bucket-name/folder/adata{000..005}.h5ad",
        ...     shard_size=10_000,
        ...     max_cache_size=2)

        >>> dataset = IterableDistributedAnnDataCollectionDataset(
        ...     dadc,
        ...     batch_keys={
        ...         "x_ng": AnnDataField(attr="X", convert_fn=densify),
        ...         "var_names_g": AnnDataField(attr="var_names"),
        ...     },
        ...     batch_size=5000,
        ...     iteration_strategy="cache_efficient",
        ...     shuffle=True,
        ...     shuffle_seed=0,
        ...     drop_last_indices=True,
        ... )

    Args:
        dadc:
            :class:`~cellarium.ml.data.DistributedCollection` (for example a
            :class:`~cellarium.ml.data.DistributedAnnDataCollection`) or :class:`AnnData` from which to load the data.
        batch_keys:
            Dictionary that specifies which attributes and keys of the :attr:`dadc` to return
            in the batch data and how to convert them. Keys must correspond to
            the input keys of the transforms or the model. Values must be instances of
            :class:`cellarium.ml.utilities.data.AnnDataField`.
        batch_size:
            How many samples per batch to load.
        iteration_strategy:
            Strategy to use for iterating through the dataset. Options are ``same_order`` and ``cache_efficient``.
            ``same_order`` will iterate through the dataset in the same order independent of the number of replicas
            and workers. ``cache_efficient`` will try to minimize the amount of anndata files fetched by each worker.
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
        start_idx:
            The starting index of the dataset. If ``None``, then the dataset will start from the first index.
        end_idx:
            The ending index (exclusive) of the dataset. If ``None``, then the dataset will end at
            the last index (inclusive).
        worker_seed:
            Random seed used to seed the workers. If ``None``, then the workers will not be seeded.
            The seed of the individual worker is computed based on the ``worker_seed``, global worker id,
            and the epoch. Note that the this seed affects ``cpu_transforms`` when they are used.
            When resuming training, the seed should be set to a different value to ensure that the
            workers are not seeded with the same seed as the previous run.
        test_mode:
            If ``True``, then tracking of cache and worker informations will be enabled.
        prefetch_lookahead:
            For collections that can prefetch (``dadc.supports_prefetch``), the number of upcoming shards, beyond those
            of the current batch, that the dataset announces to ``dadc.prefetch`` while it iterates. It has no effect on
            the order of the data or on collections that cannot prefetch.
        drop_padding_indices:
            If ``True`` (and :attr:`drop_last_indices` is ``False``), the extra indices that would make the data evenly
            divisible across the replicas are left out, so that every cell is read exactly once in an epoch (some
            replicas then read one cell fewer than others, and a batch that would only have extra indices is not
            yielded). For passes that compute something of every cell, such as per-cell metrics.
    """

    def __init__(
        self,
        dadc: DistributedCollection | AnnData,
        batch_keys: dict[str, dict[str, AnnDataField] | AnnDataField],
        batch_size: int = 1,
        iteration_strategy: Literal["same_order", "cache_efficient"] = "cache_efficient",
        shuffle: bool = False,
        shuffle_seed: int = 0,
        drop_last_indices: bool = False,
        drop_incomplete_batch: bool = False,
        start_idx: int | None = None,
        end_idx: int | None = None,
        worker_seed: int | None = None,
        test_mode: bool = False,
        prefetch_lookahead: int = 2,
        drop_padding_indices: bool = False,
    ) -> None:
        self.dadc = dadc
        if isinstance(dadc, AnnData):
            # mimic a DistributedAnnDataCollection
            self.dadc.limits = [dadc.n_obs]
        self.batch_keys = batch_keys
        self.batch_size = batch_size
        self.iteration_strategy = iteration_strategy
        self.shuffle = shuffle
        self.shuffle_seed = shuffle_seed
        self.drop_last_indices = drop_last_indices
        self.drop_incomplete_batch = drop_incomplete_batch
        self.start_idx = 0 if start_idx is None else start_idx
        self.end_idx = dadc.n_obs if end_idx is None else end_idx
        self.worker_seed = worker_seed
        self.epoch = 0
        self.resume_step: int | None = None
        self.test_mode = test_mode
        self.prefetch_lookahead = prefetch_lookahead
        self.drop_padding_indices = drop_padding_indices

    def __len__(self) -> int:
        """
        Returns the number of batches per replica.
        """
        _, num_replicas = get_rank_and_num_replicas()
        return self._batches_per_replica(num_replicas)

    def _per_replica(self, num_replicas: int) -> int:
        """The number of cells of each of ``num_replicas`` replicas."""
        n_obs = self.end_idx - self.start_idx
        if self.drop_last_indices and n_obs % num_replicas != 0:
            # Split to nearest available length that is evenly divisible.
            # This is to ensure each rank receives the same amount of data.
            return n_obs // num_replicas
        return math.ceil(n_obs / num_replicas)

    def _batches_per_replica(self, num_replicas: int) -> int:
        """The number of batches of each of ``num_replicas`` replicas."""
        per_replica = self._per_replica(num_replicas)
        if self.drop_incomplete_batch:
            return per_replica // self.batch_size
        return math.ceil(per_replica / float(self.batch_size))

    def set_epoch(self, epoch: int) -> None:
        r"""
        Sets the epoch for the iterator. When :attr:`shuffle=True`, this ensures all replicas
        use a different random ordering for each epoch.
        """
        self.epoch = epoch

    def set_resume_step(self, resume_step: int | None) -> None:
        r"""
        Sets the resume step for the iterator. When resuming from a checkpoint, this ensures
        that the iterator skips the batches that have already been processed.
        """
        self.resume_step = resume_step

    def __getitem__(self, idx: int | list[int] | slice) -> dict[str, dict[str, np.ndarray] | np.ndarray]:
        r"""
        Returns a dictionary containing the data from the :attr:`dadc` with keys specified by the :attr:`batch_keys`
        at the given index ``idx``.
        """

        data = {}
        adata = self.dadc[idx]
        data = tree_map(lambda field: field(adata), self.batch_keys)

        # for testing purposes
        if self.test_mode:
            rank, num_replicas = get_rank_and_num_replicas()
            worker_id, num_workers = get_worker_info()
            data["rank"] = np.array([rank])
            data["num_replicas"] = np.array([num_replicas])
            data["worker_id"] = np.array([worker_id])
            data["num_workers"] = np.array([num_workers])
            data["miss_count"] = np.array([getattr(self.dadc, "cache_miss_count", 0)])
            data["epoch"] = np.array([self.epoch])

        return data

    def __iter__(self):
        r"""
        Iterate through the dataset by trying to minimize the amount of anndata files fetched by each worker.
        Iterated indices are evenly divided between replicas (see :attr:`drop_last_indices`).

        .. note::

            1. For both strategies the amount of anndata files fetched is reduced by
               shuffling the shards first and then the datapoints within the shards.
            2. ``same_order`` strategy will iterate through the dataset in the same order independent
               of the number of replicas and workers.
            3. For ``cache_efficient`` strategy the amount of anndata files fetched is further
               reduced by assigning to each worker a contiguous chunk of the dataset.
               The returned iterator is determined by the ``torch.utils.data.get_worker_info()``
               and ``torch.distributed`` contexts.

        **Example 1**::

            indices=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
            num_replicas=1
            batch_size=2
            num_workers=3

        Same order:

        +------------+-------+-------+-------+-------+-------+---------+
        | batch idx  | 0     | 1     | 2     | 3     | 4     | 5       |
        +============+=======+=======+=======+=======+=======+=========+
        | indices    | (0,1) | (2,3) | (4,5) | (6,7) | (8,9) | (10,11) |
        +------------+-------+-------+-------+-------+-------+---------+
        | worker id  | 0     | 1     | 2     | 0     | 1     | 2       |
        +------------+-------+-------+-------+-------+-------+---------+

        Cache efficient:

        +------------+-------+-------+-------+-------+-------+---------+
        | batch idx  | 0     | 1     | 2     | 3     | 4     | 5       |
        +============+=======+=======+=======+=======+=======+=========+
        | indices    | (0,1) | (4,5) | (8,9) | (2,3) | (6,7) | (10,11) |
        +------------+-------+-------+-------+-------+-------+---------+
        | worker id  | 0     | 1     | 2     | 0     | 1     | 2       |
        +------------+-------+-------+-------+-------+-------+---------+


        **Example 2**::

            indices=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
            num_replicas=1
            batch_size=2
            num_workers=2

        Same order:

        +------------+-------+-------+-------+-------+-------+---------+
        | batch idx  | 0     | 1     | 2     | 3     | 4     | 5       |
        +============+=======+=======+=======+=======+=======+=========+
        | indices    | (0,1) | (2,3) | (4,5) | (6,7) | (8,9) | (10,)   |
        +------------+-------+-------+-------+-------+-------+---------+
        | worker id  | 0     | 1     | 0     | 1     | 0     | 1       |
        +------------+-------+-------+-------+-------+-------+---------+

        Cache efficient:

        +------------+-------+-------+-------+-------+-------+---------+
        | batch idx  | 0     | 1     | 2     | 3     | 4     | 5       |
        +============+=======+=======+=======+=======+=======+=========+
        | indices    | (0,1) | (6,7) | (2,3) | (8,9) | (4,5) | (10,)   |
        +------------+-------+-------+-------+-------+-------+---------+
        | worker id  | 0     | 1     | 0     | 1     | 0     | 1       |
        +------------+-------+-------+-------+-------+-------+---------+

        **Example 3**::

            indices=[0, 1, 2, 3, 4, 5, 6, 7]
            num_replicas=1
            batch_size=3
            num_workers=2

        Same order:

        +------------+---------+---------+-------+
        | batch idx  | 0       | 1       | 2     |
        +============+=========+=========+=======+
        | indices    | (0,1,2) | (3,4,5) | (6,7) |
        +------------+---------+---------+-------+
        | worker id  | 0       | 1       | 0     |
        +------------+---------+---------+-------+

        Cache efficient:

        +------------+---------+-------+---------+
        | batch idx  | 0       | 1     | 2       |
        +============+=========+=======+=========+
        | indices    | (0,1,2) | (6,7) | (3,4,5) |
        +------------+---------+-------+---------+
        | worker id  | 0       | 1     | 0       |
        +------------+---------+-------+---------+

        **Example 4**::

            indices=[0, 1, 2, 3, 4, 5, 6, 7]
            num_replicas=1
            batch_size=3
            drop_incomplete_batch=True
            num_workers=2

        Same order:

        +------------+---------+---------+
        | batch idx  | 0       | 1       |
        +============+=========+=========+
        | indices    | (0,1,2) | (3,4,5) |
        +------------+---------+---------+
        | worker id  | 0       | 1       |
        +------------+---------+---------+

        Cache efficient:

        +------------+---------+---------+
        | batch idx  | 0       | 1       |
        +============+=========+=========+
        | indices    | (0,1,2) | (3,4,5) |
        +------------+---------+---------+
        | worker id  | 0       | 1       |
        +------------+---------+---------+

        **Example 5**::

            indices=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
            num_replicas=2
            drop_last_indices=True
            batch_size=2
            num_workers=1

        Same order:

        *Replica 1*

        +------------+-------+-------+------+
        | batch idx  | 0     | 1     | 2    |
        +============+=======+=======+======+
        | indices    | (0,2) | (4,6) | (8,) |
        +------------+-------+-------+------+
        | worker id  | 0     | 0     | 0    |
        +------------+-------+-------+------+

        *Replica 2*

        +------------+-------+-------+------+
        | batch idx  | 0     | 1     | 2    |
        +============+=======+=======+======+
        | indices    | (1,3) | (5,7) | (9,) |
        +------------+-------+-------+------+
        | worker id  | 0     | 0     | 0    |
        +------------+-------+-------+------+

        Cache efficient:

        *Replica 1*

        +------------+-------+-------+------+
        | batch idx  | 0     | 1     | 2    |
        +============+=======+=======+======+
        | indices    | (0,1) | (2,3) | (4,) |
        +------------+-------+-------+------+
        | worker id  | 0     | 0     | 0    |
        +------------+-------+-------+------+

        *Replica 2*

        +------------+-------+-------+------+
        | batch idx  | 0     | 1     | 2    |
        +============+=======+=======+======+
        | indices    | (5,6) | (7,8) | (9,) |
        +------------+-------+-------+------+
        | worker id  | 0     | 0     | 0    |
        +------------+-------+-------+------+


        **Example 6**::

            indices=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
            num_replicas=2
            drop_last_indices=False
            batch_size=2
            num_workers=1

        Same order:

        *Replica 1*

        +------------+-------+-------+--------+
        | batch idx  | 0     | 1     | 2      |
        +============+=======+=======+========+
        | indices    | (0,2) | (4,6) | (8,10) |
        +------------+-------+-------+--------+
        | worker id  | 0     | 0     | 0      |
        +------------+-------+-------+--------+

        *Replica 2*

        +------------+-------+-------+-------+
        | batch idx  | 0     | 1     | 2     |
        +============+=======+=======+=======+
        | indices    | (1,3) | (5,7) | (9,0) |
        +------------+-------+-------+-------+
        | worker id  | 0     | 0     | 0     |
        +------------+-------+-------+-------+

        Cache efficient:

        *Replica 1*

        +------------+-------+-------+-------+
        | batch idx  | 0     | 1     | 2     |
        +============+=======+=======+=======+
        | indices    | (0,1) | (2,3) | (4,5) |
        +------------+-------+-------+-------+
        | worker id  | 0     | 0     | 0     |
        +------------+-------+-------+-------+

        *Replica 2*

        +------------+-------+-------+--------+
        | batch idx  | 0     | 1     | 2      |
        +============+=======+=======+========+
        | indices    | (6,7) | (8,9) | (10,0) |
        +------------+-------+-------+--------+
        | worker id  | 0     | 0     | 0      |
        +------------+-------+-------+--------+


        **Resuming from a checkpoint:**

        1. For persistent workers the state (:attr:`epoch` and :attr:`resume_step`) is initially set by
           the :meth:`load_state_dict` method. At the end of the iteration, the :attr:`epoch` is incremented and
           the :attr:`resume_step` is set to ``None``.
        2. For non-persistent workers the state is initially set by the :meth:`load_state_dict` method. The
           :attr:`epoch` is updated by the ``on_train_epoch_start`` hook and the :attr:`resume_step` is set to
           ``None`` by the ``on_train_epoch_end`` hook.
        3. If the :attr:`resume_step` is not ``None``, then the worker will skip the batches that have already
           been processed. The workers are shifted based on the global step.
        """
        if self.test_mode and isinstance(self.dadc, DistributedCollection):
            # clear lru cache
            self.dadc.reset_cache()

        # replicas
        rank, num_replicas = get_rank_and_num_replicas()
        batches_per_replica = self._batches_per_replica(num_replicas)

        # workers
        worker_id, num_workers = get_worker_info()

        if self.resume_step is not None:
            num_epochs_that_stepped, num_batches_that_stepped = divmod(
                self.resume_step * self.accumulate_grad_batches, batches_per_replica
            )

            # self.epoch can be inconsistent with the global step if checkpointed mid-epoch and not adjusted
            if self.epoch < num_epochs_that_stepped:
                raise ValueError(
                    f"Epoch {self.epoch} is less than the number of epochs"
                    f"that have been processed {num_epochs_that_stepped}."
                )
            # shift worker_id based on the global step
            worker_id = (worker_id - num_batches_that_stepped) % num_workers
        else:
            num_batches_that_stepped = 0

        # seed workers
        if self.worker_seed is not None:
            global_worker_id = self.epoch * (num_replicas * num_workers) + rank * num_workers + worker_id
            current_worker_seed = self.worker_seed + global_worker_id
            random.seed(current_worker_seed)
            np.random.seed(current_worker_seed)
            torch.manual_seed(current_worker_seed)

        yield from self._read_batches(
            self._batch_indices(rank, num_replicas, worker_id, num_workers, num_batches_that_stepped)
        )

        # Sets epoch and resume_step for persistent workers
        self.set_epoch(self.epoch + 1)
        self.set_resume_step(None)

    def _batch_indices(
        self,
        rank: int,
        num_replicas: int,
        worker_id: int,
        num_workers: int,
        num_batches_that_stepped: int = 0,
    ) -> Iterator[list[int]]:
        """
        The cell indices of each batch that the worker ``worker_id`` of the replica ``rank`` reads in this epoch, in
        order, leaving out the first ``num_batches_that_stepped`` batches of the replica (see :meth:`__iter__`).

        The cells of the epoch are the cells ``[start_idx, end_idx)`` in order (or, with :attr:`shuffle`, the shards in
        a random order and the cells of each shard in a random order), made evenly divisible among the replicas by
        starting over from the first cell (or, with :attr:`drop_last_indices`, by leaving out the last cells): the
        epoch's place ``i`` is the cell at place ``i % n_obs`` of the order. Each worker of each replica computes the
        order for itself, so it is not a list of Python ints (about 36 bytes a cell, which for ~100M cells is ~4 GB in
        every worker at once): the shuffled order is an int64 array (8 bytes a cell), the order without shuffling is
        not stored at all, and only the worker's own cells are made into lists.
        """
        n_obs = self.end_idx - self.start_idx
        per_replica = self._per_replica(num_replicas)

        order_n: np.ndarray | None = None  # None: the cells in order
        if self.shuffle:
            rng = torch.Generator()
            rng.manual_seed(self.shuffle_seed + self.epoch)
            limits = [idx for idx in self.dadc.limits if idx > self.start_idx and idx < self.end_idx]
            iter_limits = list(zip([self.start_idx] + limits, limits + [self.end_idx]))
            order = torch.empty(n_obs, dtype=torch.int64)
            offset = 0
            # shuffle shards
            for limit_idx in torch.randperm(len(iter_limits), generator=rng).tolist():
                lower, upper = iter_limits[limit_idx]
                # shuffle cells within shards
                order[offset : offset + upper - lower] = torch.randperm(upper - lower, generator=rng) + lower
                offset += upper - lower
            order_n = order.numpy()

        def cells(start: int, stop: int, step: int = 1) -> list[int]:
            """The cells at the places ``start:stop:step`` of the epoch."""
            places_n = np.arange(start, stop, step, dtype=np.int64)
            if getattr(self, "drop_padding_indices", False):
                # the places past the last cell would start over from the first cell: leave them out
                places_n = places_n[places_n < n_obs]
            places_n %= n_obs
            return (places_n + self.start_idx if order_n is None else order_n[places_n]).tolist()

        if self.iteration_strategy == "same_order":
            # the replica's place p is the epoch's place rank + p * num_replicas; its batches are batch_size places at
            # a time, and the worker reads every num_workers-th of them
            n_batches = math.ceil(per_replica / self.batch_size)
            for batch_idx in range(worker_id, n_batches, num_workers):
                first = batch_idx * self.batch_size
                last = min(first + self.batch_size, per_replica)
                if self.drop_incomplete_batch and last - first < self.batch_size:
                    continue
                if batch_idx < num_batches_that_stepped:
                    continue
                batch = cells(rank + first * num_replicas, rank + last * num_replicas, num_replicas)
                if batch:
                    yield batch

        elif self.iteration_strategy == "cache_efficient":
            # the replica's place p is the epoch's place rank * per_replica + p; the worker reads a contiguous run of
            # the replica's places
            batches_per_worker = math.ceil(self._batches_per_replica(num_replicas) / float(num_workers))
            per_worker = batches_per_worker * self.batch_size
            iter_start = worker_id * per_worker
            iter_end = min(iter_start + per_worker, per_replica)
            replica_start = rank * per_replica
            for worker_batch_idx, first in enumerate(range(iter_start, iter_end, self.batch_size)):
                last = min(first + self.batch_size, iter_end)
                if self.drop_incomplete_batch and last - first < self.batch_size:
                    continue
                current_batch_idx = worker_batch_idx * num_workers + worker_id
                if current_batch_idx < num_batches_that_stepped:
                    continue
                batch = cells(replica_start + first, replica_start + last)
                if batch:
                    yield batch

    def _read_batches(self, batches: Iterable[list[int]]) -> Iterator[dict[str, dict[str, np.ndarray] | np.ndarray]]:
        """
        Read the batches (lists of cell indices) in order. If the collection can prefetch, announce the shards of
        upcoming batches to ``dadc.prefetch`` ahead of time: whenever fewer than ``prefetch_lookahead`` shards
        (other than those of the current batch) are announced, the next batch is announced. Each batch is
        announced once.
        """
        if not getattr(self.dadc, "supports_prefetch", False) or self.prefetch_lookahead < 1:
            for batch_indices in batches:
                yield self[batch_indices]
            return

        batch_list = list(batches)
        limits = np.asarray(self.dadc.limits)
        touched: dict[int, set[int]] = {}

        def shards_of(k: int) -> set[int]:
            if k not in touched:
                touched[k] = set(np.unique(np.searchsorted(limits, np.asarray(batch_list[k]), side="right")).tolist())
            return touched[k]

        window: Counter[int] = Counter()  # shard -> number of announced batches after the current one that touch it
        announced = -1  # index of the last announced batch
        for k, batch_indices in enumerate(batch_list):
            if announced >= k:  # this batch was announced earlier: it leaves the look-ahead window
                for shard in shards_of(k):
                    window[shard] -= 1
                    if window[shard] == 0:
                        del window[shard]
            else:
                announced = k
            current = shards_of(k)
            while announced + 1 < len(batch_list) and len(set(window) - current) < self.prefetch_lookahead:
                announced += 1
                for shard in shards_of(announced):
                    window[shard] += 1
                self.dadc.prefetch(np.asarray(batch_list[announced]))
            touched.pop(k, None)
            yield self[batch_indices]

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        r"""
        Loads the state of the dataset from the given state dictionary.

        Args:
            state_dict:
                State dictionary containing the state of the dataset.
        """
        # trainer.fit_loop.epoch_progress.current.completed
        self.epoch = state_dict["epoch"]
        # trainer.fit_loop.epoch_loop.automatic_optimization.optim_progress.optimizer_steps
        self.resume_step = state_dict["resume_step"]
        # trainer.accumulate_grad_batches
        self.accumulate_grad_batches = state_dict["accumulate_grad_batches"]
