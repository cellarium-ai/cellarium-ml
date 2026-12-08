# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

import glob
import multiprocessing as mp
import os
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
from deltacells.convert import convert_h5ad
from deltacells.obs import ObsSchema
from deltacells.staging import BYTES_PER_NNZ
from deltacells.writer import DatasetWriter, write_tile_file
from tqdm import tqdm

from cellarium.ml.api._cell_ids import CELL_ID_COLUMN
from cellarium.ml.api._view_collections import _obs_frame, available_memory_bytes, read_blocks, shard_blocks

_REMOTE_PREFIXES = ("gs://", "s3://")
_MAX_COUNT = 2**31 - 1  # the largest count that deltacells can store
_MIN_SHARDS_PER_TASK = 8  # a task of the workers is cut off inside a shard only once it reads this many (see `_tasks`)
_WORKER_BASE_BYTES = 400 * 2**20  # a worker's memory, besides about BYTES_PER_NNZ bytes per nonzero of its tile
_MEMORY_FRACTION = 0.7  # of the available memory, that the workers may use


def _check_h5ad_paths(h5ad_paths: Sequence[str]) -> list[str]:
    """Check that ``h5ad_paths`` are local files that exist or ``gs://`` or ``s3://`` paths (those are checked when they
    are read, in parallel: checking thousands of them one by one here would be slow)."""
    if isinstance(h5ad_paths, str) or len(h5ad_paths) == 0:
        raise ValueError("h5ad_paths must be a non-empty list of paths")
    for path in h5ad_paths:
        if "://" in path:
            if not path.startswith(_REMOTE_PREFIXES):
                raise ValueError(
                    f"{path!r} is not supported: h5ad files must be local paths, gs:// paths or s3:// paths"
                )
        elif not os.path.isfile(path):
            raise FileNotFoundError(path)
    return list(h5ad_paths)


def create_deltacells_dataset(
    h5ad_paths: Sequence[str],
    output: str,
    tile_size: int = 10_000,
    obs_exclude: Sequence[str] = (),
    sort_genes: bool = True,
    overwrite: bool = False,
    threads: int | None = None,
    workers: int | None = None,
    sort_genes_max_files: int | None = 10,
    staging_dir: str | None = None,
    log: Callable[[str], None] | None = print,
    filesystem: Any = None,
    **convert_kwargs: Any,
) -> str:
    """
    Create a `deltacells <https://github.com/cellarium-ai/cellarium-ml/tree/main/deltacells>`_ dataset from h5ad files,
    for fast training with :meth:`~cellarium.ml.api.CellariumData.from_deltacells`.

    The cells are stored in the order of ``h5ad_paths`` (and the order within each file), so
    ``CellariumData(h5ad_paths)`` and ``CellariumData.from_deltacells(output)`` see the same cells in the same order.
    All files must have the same ``var_names`` and ``X`` must hold non-negative integer counts (up to 2**31 - 1; counts
    above 65535 are stored exactly, but a tile in which more than about 0.5% of the nonzeros are that large is an error:
    it is not raw counts). The genes are stored in a
    different order (most expressed first, which compresses much better); the ``obs`` columns, ``obs_names`` and ``var``
    are stored too (``CellariumData`` needs the ``obs_names``, so ``obs`` and ``obs_names`` cannot be turned off).

    The files can be larger than memory (a single file of tens of GB is fine): ``X`` is read from disk a tile at a time,
    in parallel worker processes, so it should be stored as CSR (dense ``X`` works but is much slower and heavier).
    The cells are **not shuffled**: a tile holds consecutive cells, so if the files are sorted by something (donor,
    tissue, ...) shuffle the cells across the files first, for example with a backed shuffling tool such as
    ``annslicer``.

    The h5ad files and ``output`` can be local, in Google Cloud Storage (``gs://...``; needs ``cellarium-ml[gcs]``) or
    in AWS S3 (``s3://...``; needs ``cellarium-ml[s3]``). Credentials are never passed in:

    * For ``gs://`` they are the Google *Application Default Credentials*, not the login of ``gcloud`` / ``gsutil``:
      on a Compute Engine VM run ``gcloud auth application-default login`` if the VM's service account cannot write
      to ``output`` (a permission problem is reported before the files are read).
    * For ``s3://`` they are those of the default AWS credential chain, as for the ``aws`` command (the ``AWS_*``
      environment variables, the profile ``AWS_PROFILE`` of ``~/.aws/config``, or the machine's role). If they
      expire, renew them (for example ``aws sso login``) and run again, without restarting Python. With no
      credentials at all, public buckets are read anonymously. For a requester-pays bucket, set
      ``FSSPEC_S3_REQUESTER_PAYS=true`` (see :func:`~cellarium.ml.data.get_s3_fs`), or pass
      ``storage_options={"requester_pays": True}`` (the options of the fsspec filesystems, as for
      :func:`deltacells.convert.convert_h5ad`).

    The dataset never has to fit on the local disk. Each remote h5ad file is downloaded to
    ``staging_dir`` just before it is needed and deleted when it is done, and each tile of a remote output is
    uploaded as soon as it is written (the manifest last) and then deleted. So ``staging_dir`` needs room for the h5ad
    files that are in use at the same time, roughly ``5 * workers`` of them, plus a few tiles. List the remote files
    one by one (they are not expanded; :func:`~cellarium.ml.api.h5ad_paths_from_google_bucket` and
    :func:`~cellarium.ml.api.h5ad_paths_from_s3_bucket` list the h5ad files of a bucket). The remote h5ad files are
    only ever read, never changed or deleted.

    ``overwrite`` deletes the dataset at ``output`` first (also an incomplete one left by a failed run); if ``output``
    has anything else in it, or an input file is inside it, this raises instead and nothing is deleted. If the
    conversion fails part way, what was uploaded stays in a remote ``output`` (without a manifest, so it is not a
    usable dataset): run again with ``overwrite=True``, or delete it yourself.

    Args:
        h5ad_paths: h5ad files (local paths, ``gs://`` paths or ``s3://`` paths), in cell order.
        output: Local directory, ``gs://bucket/prefix`` or ``s3://bucket/prefix`` to create. It must be empty or not
            exist unless ``overwrite``.
        tile_size: Cells per tile (the unit of reading and of shuffling); ``10_000`` is a good default.
        obs_exclude: ``obs`` columns not to store.
        sort_genes: Store the genes by decreasing total counts. The counts are summed over up to
            ``sort_genes_max_files`` files.
        overwrite: Replace an existing dataset at ``output`` (see above).
        threads: Compression threads in each worker (default: the cores divided by ``workers``).
        workers: Worker processes that read, encode and write tiles (default: the number of cores, limited so that the
            tiles being written fit in about 70% of the available memory; a worker needs roughly 50 bytes per nonzero
            of a tile).
        sort_genes_max_files: Files, spread evenly over ``h5ad_paths``, that the gene order is computed from (all of
            them if there are no more, or if ``None``). One pass over ``X`` of the files used, so with thousands of
            (shuffled) files a few are enough.
        staging_dir: Scratch directory for the remote h5ad files being read and the tiles waiting to be uploaded
            (default: the system temp directory). It is not used if everything is local.
        log: Called with progress messages (``None`` to be silent).
        filesystem: An fsspec filesystem to use for remote paths instead of ``gcsfs`` / ``s3fs`` (for testing).
        **convert_kwargs: Further arguments of :func:`deltacells.convert.convert_h5ad`, for example ``level`` (the zstd
            level, ``19`` by default: the smallest files, but slow to write; ``12`` is about four times faster and 6%
            larger), ``max_categories`` or ``var=False``, ``progress_interval`` (seconds between the progress lines
            with the speed and the time left, 60 by default) and ``scan_workers`` (the processes that read the
            metadata of the files first; they are started with ``spawn``, so a script that calls this needs an
            ``if __name__ == "__main__":`` guard).

    Returns:
        ``output``.
    """
    files = _check_h5ad_paths(h5ad_paths)
    convert = dict(
        obs=True,  # the api reads the obs_names of every batch
        obs_names=True,
        tile_size=tile_size,
        obs_exclude=obs_exclude,
        sort_genes=sort_genes,
        threads=threads,
        workers=workers,
        sort_genes_max_files=sort_genes_max_files,
        overwrite=overwrite,
        staging_dir=staging_dir,
        filesystem=filesystem,
        log=log,
        **convert_kwargs,
    )
    # a local path is a literal here, not a glob pattern (a remote path never is, and is passed as it is); the order of
    # the list is the order of the cells
    patterns = [f if f.startswith(_REMOTE_PREFIXES) else glob.escape(f) for f in files]
    convert_h5ad(patterns, output, sort_files=False, **convert)
    return output


def _cells_to_write(batch: Any, start: int, cell_ids: np.ndarray | None) -> tuple[sp.csr_matrix, pd.DataFrame]:
    """The counts and the ``obs`` (with the obs names, and the cell IDs if any) of a batch of the cells ``start``,
    ``start + 1``, ... of a collection, as they are written. Raises if the counts are not integers that deltacells can
    store."""
    x = sp.csr_matrix(batch.X)
    if x.nnz and (x.data.min() < 0 or x.data.max() > _MAX_COUNT or np.any(x.data != np.round(x.data))):
        raise ValueError(
            f"The cells {start} to {start + x.shape[0]} do not hold integer counts from 0 to "
            f"{_MAX_COUNT}, which deltacells requires."
        )
    obs = _obs_frame(batch)
    obs["obs_names"] = np.asarray(obs.index, dtype=str)
    if cell_ids is not None:
        obs[CELL_ID_COLUMN] = cell_ids[start : start + x.shape[0]]
    return x, obs.reset_index(drop=True)


def _tiles(
    collection: Any, blocks: list[tuple[int, int]], tile_size: int, cell_ids: np.ndarray | None
) -> Iterator[tuple[sp.csr_matrix, pd.DataFrame]]:
    """The cells of the consecutive ``blocks`` of ``collection`` (each in one shard; see
    :func:`~cellarium.ml.api._view_collections.shard_blocks`), read block by block, in tiles of ``tile_size`` cells
    (the last one may have fewer), with their ``obs`` (see :func:`_cells_to_write`)."""
    xs: list[sp.csr_matrix] = []
    frames: list[pd.DataFrame] = []
    n_pending = 0
    for start, _, batch in read_blocks(collection, blocks, progress=False):
        x, obs = _cells_to_write(batch, start, cell_ids)
        xs.append(x)
        frames.append(obs)
        n_pending += x.shape[0]
        if n_pending < tile_size:
            continue
        all_x = sp.vstack(xs, format="csr")
        all_obs = pd.concat(frames, ignore_index=True)
        lower = 0
        while n_pending - lower >= tile_size:
            yield all_x[lower : lower + tile_size], all_obs.iloc[lower : lower + tile_size].reset_index(drop=True)
            lower += tile_size
        n_pending -= lower
        xs, frames = ([all_x[lower:]], [all_obs.iloc[lower:]]) if n_pending else ([], [])
    if n_pending:
        yield sp.vstack(xs, format="csr"), pd.concat(frames, ignore_index=True)


def _tasks(limits: Sequence[int], n: int, tile_size: int) -> list[tuple[int, int]]:
    """
    The tiles of ``tile_size`` of the ``n`` cells of a collection whose shards end at ``limits``, as the tasks of the
    workers that write them: runs of consecutive tiles ``(first, stop)``. A shard that holds cells of two tasks is read
    by both, so a task is cut off inside a shard only once it reads at least ``_MIN_SHARDS_PER_TASK`` shards, which
    keeps the extra reading to about ``1 / _MIN_SHARDS_PER_TASK``; it is cut off at the end of a shard in any case.
    So a view of cells scattered over many shards is written one tile per task, and the tiles of a file of many tiles
    are written by one task.
    """
    ends = np.asarray(limits, dtype=np.int64)
    shard_ends = set(ends.tolist())
    n_tiles = -(-n // tile_size)
    tasks = []
    first = 0
    for k in range(1, n_tiles):
        boundary = k * tile_size
        # the shards that the cells `first * tile_size` to `boundary - 1` lie in
        n_shards = (
            1
            + np.searchsorted(ends, boundary - 1, side="right")
            - np.searchsorted(ends, first * tile_size, side="right")
        )
        if boundary in shard_ends or n_shards >= _MIN_SHARDS_PER_TASK:
            tasks.append((first, k))
            first = k
    tasks.append((first, n_tiles))
    return tasks


@dataclass
class _WriteJob:
    """What the tasks of writing the tiles of a dataset need (see :func:`_write_tiles`)."""

    collection: Any
    blocks: np.ndarray  # (start, stop) of the runs of cells that are read, each in one shard (`shard_blocks`)
    tile_size: int
    cell_ids: np.ndarray | None
    schema: ObsSchema
    root: str  # where the tile files are written (the dataset's directory, or its scratch directory)
    gene_order: np.ndarray | None
    n_chunks: int
    level: int
    threads: int


_job: _WriteJob | None = None  # the job of a worker process (see `_tile_writers`)


def _set_job(job: _WriteJob | None) -> None:
    global _job
    _job = job


def _write_tiles(task: tuple[int, int]) -> list[tuple[int, int, int, Any]]:
    """Write the tiles ``first`` to ``stop - 1`` (``task``) of the job of this process: read their cells shard by shard,
    and write each tile's file. Returns, for each tile, what :meth:`deltacells.DatasetWriter.commit_tile` takes:
    ``(n_cells, nnz, n_bytes, obs)``, with ``obs`` an Arrow table of the job's schema."""
    job = _job
    assert job is not None, "no job was set in this process"
    first, stop = task
    lower, upper = first * job.tile_size, min(stop * job.tile_size, len(job.collection))
    # the blocks that hold cells of these tiles, cut at their first and last cells
    blocks = job.blocks[
        np.searchsorted(job.blocks[:, 1], lower, side="right") : np.searchsorted(job.blocks[:, 0], upper, side="left")
    ]
    blocks = np.clip(blocks, lower, upper)
    written = []
    tiles = _tiles(job.collection, [(int(a), int(b)) for a, b in blocks], job.tile_size, job.cell_ids)
    for index, (x, obs) in enumerate(tiles, start=first):
        n_cells, nnz, n_bytes = write_tile_file(
            job.root,
            index,
            x,
            gene_order=job.gene_order,
            n_chunks=job.n_chunks,
            level=job.level,
            threads=job.threads,
        )
        written.append((n_cells, nnz, n_bytes, job.schema.encode(obs)))
    return written


@contextmanager
def _tile_writers(
    job: _WriteJob, num_workers: int
) -> Iterator[Callable[[list[tuple[int, int]]], Iterator[list[tuple[int, int, int, Any]]]]]:
    """
    A ``map`` of :func:`_write_tiles` over tasks, in order, with ``job``: in ``num_workers`` processes (forked where
    the system can, so that they start at once with the job and the collection as they are here), or in this process
    if ``num_workers`` is at most 1. The processes are ended when the context is left.
    """
    if num_workers <= 1:
        _set_job(job)
        try:
            yield lambda tasks: map(_write_tiles, tasks)
        finally:
            _set_job(None)
        return
    context = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else None)
    with context.Pool(num_workers, initializer=_set_job, initargs=(job,)) as pool:  # leaving it ends the processes
        yield lambda tasks: pool.imap(_write_tiles, tasks)


def _cpu_count() -> int:
    if hasattr(os, "sched_getaffinity"):  # not on macOS
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def _default_workers(n_tasks: int, worker_bytes: float) -> int:
    """Worker processes for ``n_tasks`` tasks: the cores, limited by how many workers of ``worker_bytes`` fit in
    ``_MEMORY_FRACTION`` of the available memory."""
    workers = min(_cpu_count(), n_tasks)
    try:
        workers = min(workers, int(_MEMORY_FRACTION * available_memory_bytes() // worker_bytes))
    except ValueError:  # the available memory is not known on this system
        pass
    return max(1, workers)


def write_collection_to_deltacells(
    collection: Any,
    output: str,
    tile_size: int = 10_000,
    sort_genes: bool = True,
    sort_genes_max_tiles: int = 10,
    overwrite: bool = False,
    staging_dir: str | None = None,
    filesystem: Any = None,
    cell_ids: np.ndarray | None = None,
    level: int = 9,
    num_workers: int | None = None,
    **writer_kwargs: Any,
) -> str:
    """
    Write all the cells of ``collection`` (a :class:`~cellarium.ml.data.DistributedCollection`), in order, as a
    deltacells dataset at ``output`` (a local directory, ``gs://bucket/prefix`` or ``s3://bucket/prefix``; see
    :func:`create_deltacells_dataset` for the credentials), in tiles of ``tile_size`` cells with
    their ``obs`` (every column, and the ``obs_names``) and ``var``. If ``cell_ids`` (one integer per cell) is given, it
    is stored as the ``obs`` column ``cellarium_cell_id`` (replacing one that the cells have), which is what
    :attr:`~cellarium.ml.api.CellariumData.cell_ids` reads when the dataset is opened. This is one pass over the cells,
    plus one over up
    to ``sort_genes_max_tiles`` tiles spread over them, to sort the genes by decreasing total counts (better
    compression). ``X`` must hold integer counts from 0 to 2**31 - 1. If it does not, or the writing fails otherwise,
    nothing is left at a local ``output``, and a remote ``output`` has no manifest. A remote ``output`` is
    uploaded tile by tile as it is written (the manifest last), through a small scratch directory in ``staging_dir``;
    ``overwrite`` deletes only the files of a deltacells dataset that are at ``output`` (and raises if there is
    anything else). ``writer_kwargs`` are passed to :class:`deltacells.DatasetWriter`.

    The tiles are read, compressed and written by ``num_workers`` processes, while this process only records them, in
    order. A worker writes one tile at a time for a view of cells scattered over many shards, and all the tiles of a
    shard (a file) that holds several. Compression takes most of the time at high zstd levels: ``level`` 9 makes files
    about 7% larger than deltacells' default of 19, in a fifth of the time.

    Args:
        num_workers: Worker processes (default: the cores, limited so that the tiles being written fit in about 70% of
            the available memory). With 1 (or 0), everything is done in this process.
        level: The zstd level of the tiles.

    Returns:
        ``output``.
    """
    n = len(collection)
    n_tiles = -(-n // tile_size)
    if cell_ids is not None:
        cell_ids = np.asarray(cell_ids, dtype=np.int64)
        if cell_ids.shape != (n,):
            raise ValueError(f"cell_ids must have one entry per cell, shape ({n},), got {cell_ids.shape}.")

    # The cells are read one shard at a time (a file, or a tile of the dataset that a view is taken from: for a view
    # of scattered cells a read of ``tile_size`` cells in a row would touch nearly every shard), and put together into
    # the tiles that are written
    blocks = shard_blocks(collection, tile_size)
    first_x, first_obs = _cells_to_write(collection.read(np.arange(*blocks[0])), blocks[0][0], cell_ids)
    schema = ObsSchema.infer([first_obs])
    nnz, n_read = first_x.nnz, first_x.shape[0]
    gene_order = None
    if sort_genes:
        # the total counts of the genes in about ``sort_genes_max_tiles`` tiles of cells, from shards spread over them
        mean_block = n / len(blocks)
        n_picks = min(
            len(blocks), int(np.ceil(sort_genes_max_tiles * tile_size / mean_block)), max(sort_genes_max_tiles, 32)
        )
        totals = np.zeros(collection.n_vars)
        picks = np.unique(np.linspace(0, len(blocks) - 1, n_picks).round().astype(np.int64))
        for i in tqdm(picks, desc="Sorting genes by total counts", unit="block"):
            start, stop = blocks[i]
            x = _cells_to_write(collection.read(np.arange(start, stop)), start, cell_ids)[0]
            totals += np.asarray(x.sum(axis=0)).ravel()
            nnz, n_read = nnz + x.nnz, n_read + x.shape[0]
        gene_order = np.argsort(-totals, kind="stable")

    tasks = _tasks(collection.limits, n, tile_size)
    if num_workers is None:
        tile_nnz = nnz / n_read * min(tile_size, n)
        num_workers = _default_workers(len(tasks), _WORKER_BASE_BYTES + BYTES_PER_NNZ * tile_nnz)
    # refuses (FileExistsError) to write into an output that has something in it unless `overwrite`, and deletes only
    # the files of a deltacells dataset, so that a failure before this leaves what was there alone
    with DatasetWriter(
        output,
        n_genes=collection.n_vars,
        tile_size=tile_size,
        gene_order=gene_order,
        var_names=[str(name) for name in collection.var_names],
        var=collection.var,
        obs_schema=schema,
        overwrite=overwrite,
        scratch_dir=staging_dir,
        filesystem=filesystem,
        level=level,
        **writer_kwargs,
    ) as writer:  # on an error this leaves nothing at a local output (and no manifest at a remote one)
        job = _WriteJob(
            collection=collection,
            blocks=np.asarray(blocks, dtype=np.int64),
            tile_size=tile_size,
            cell_ids=cell_ids,
            schema=schema,
            root=writer.root,
            gene_order=writer.gene_order,
            n_chunks=writer.n_chunks,
            level=writer.level,
            threads=writer.threads or max(1, _cpu_count() // max(1, num_workers)),
        )
        # the workers are stopped (leaving `_tile_writers`) before the writer is closed, or aborted on an error
        with tqdm(total=n_tiles, desc="Writing tiles", unit="tile") as bar, _tile_writers(job, num_workers) as write:
            for (first, _), written in zip(tasks, write(tasks)):
                for i, (n_cells, n_nonzero, n_bytes, obs_table) in enumerate(written):
                    writer.commit_tile(first + i, n_cells, n_nonzero, n_bytes, obs=obs_table)
                bar.update(len(written))
    return output
