# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause


import copy
import warnings
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from typing import Any, Literal

import anndata
import lightning.pytorch as pl
import numpy as np
import pandas as pd
import torch
from lightning.fabric.utilities.apply_func import move_data_to_device
from torch.utils._pytree import tree_map

from cellarium.ml import CellariumAnnDataDataModule, CellariumModule, CellariumPipeline
from cellarium.ml.api._cell_ids import CELL_ID_COLUMN
from cellarium.ml.api._datamodule_context import temporary_batch_keys
from cellarium.ml.api._obsm_storage import ObsmWriter
from cellarium.ml.api._sparse_rows import SparseRowCollector
from cellarium.ml.api._view_collections import ViewCollection, _estimate, available_memory_bytes, shard_blocks
from cellarium.ml.api.cellariumdata import CellariumData, TrainedModule, _device_of
from cellarium.ml.api.utils import resolve_device, shutdown_trainer_workers
from cellarium.ml.models import IncrementalPCA, StreamingPlaidGeometricSketch
from cellarium.ml.models.model import CellariumModel, PredictMixin, TransformPrediction
from cellarium.ml.transforms import Densify, Filter, Log1p, NormalizeTotal
from cellarium.ml.transforms.base import STAGES, CellariumTransform
from cellarium.ml.utilities.core import call_func_with_batch
from cellarium.ml.utilities.data import AnnDataField, collate_fn, sparse_tensor_to_scipy_csr
from cellarium.ml.utilities.testing import assert_arrays_equal, assert_columns_and_array_lengths_equal


def _as_in_predict(transform: torch.nn.Module) -> torch.nn.Module:
    """
    A copy of ``transform`` that does in every stage what ``transform`` does in the ``"predict"`` stage: it is active
    in every stage if ``transform`` is active in ``"predict"``, and in none if it is not (as a
    :class:`~cellarium.ml.transforms.CellFilter` is not). The dataloader of the training pass of the sketch runs the
    ``cpu_transforms`` of the sketch module as in training, but this is inference: every cell is in play. A module
    that is not a :class:`~cellarium.ml.transforms.base.CellariumTransform` is active in every stage already, and is
    returned as it is.
    """
    if not isinstance(transform, CellariumTransform):
        return transform
    clone = copy.copy(transform)  # a new object (with its own settings) that shares the tensors of the original
    clone._stages = frozenset(STAGES) if transform.is_active("predict") else frozenset()
    return clone


class RandomMatrixProjection(CellariumModel, PredictMixin):
    """
    Embeds ``x_ng`` via a fixed, untrained random matrix projection (i.e. a linear layer that is
    never trained). Used as :func:`geometric_sketch`'s default embedding when no
    ``embedding_module_key`` is provided, so that geometric sketching has some (arbitrary) notion of
    cell-to-cell distance to work with even without a trained embedding model like PCA or scVI.

    Args:
        var_names_g:
            The variable names schema for the input data validation.
        out_features:
            The dimensionality of the output random projection.
    """

    def __init__(self, var_names_g: np.ndarray, out_features: int = 128) -> None:
        super().__init__()
        self.var_names_g = var_names_g
        self.n_vars = len(var_names_g)
        self.out_features = out_features
        self.linear = torch.nn.Linear(in_features=self.n_vars, out_features=out_features, bias=False)
        self.linear.requires_grad_(False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.linear.reset_parameters()

    def forward(self, x_ng: torch.Tensor, var_names_g: np.ndarray) -> dict[str, torch.Tensor | None]:
        # no-op: this model is never trained, so there is nothing to accumulate across batches
        return {}

    def predict(self, x_ng: torch.Tensor, var_names_g: np.ndarray) -> TransformPrediction:
        """
        Randomly project the input data ``x_ng`` into a lower-dimensional space.

        Args:
            x_ng:
                Gene counts matrix.
            var_names_g:
                The list of the variable names in the input data.

        Returns:
            A dictionary with the following keys:

            - ``x_ng``: (misnomer) Random projection of the input data.
            - ``var_names_g``: The list of variable names for the output data.
        """
        assert_columns_and_array_lengths_equal("x_ng", x_ng, "var_names_g", var_names_g)
        assert_arrays_equal("var_names_g", var_names_g, "var_names_g", self.var_names_g)

        z_nk = self.linear(x_ng)
        var_names_k = np.array([f"random_dim{i}" for i in range(self.out_features)])
        return {"x_ng": z_nk, "var_names_g": var_names_k}


def compute_output_var_names_g(module: CellariumModule, datamodule: CellariumAnnDataDataModule) -> np.ndarray:
    # Run the embedding pipeline's `predict` (rather than `forward`, which is the training
    # step and doesn't update `var_names_g`) so that models like PCA report their actual
    # output var names (e.g. "PC1", "PC2", ...) instead of the input gene names.
    # Use a slice of up to one batch, not a single cell (`dadc[0]`), since models with BatchNorm (e.g. scVI)
    # need more than one cell per batch. Slicing works the same for h5ad and deltacells collections.
    adata = datamodule.dadc[: min(datamodule.batch_size, datamodule.dadc.n_obs)]
    batch = tree_map(lambda field: field(adata), datamodule.batch_keys)
    collated = collate_fn([batch])
    pipeline = CellariumPipeline(list(module.cpu_transforms or []) + list(module.transforms) + [module.model])
    # inference only: eval mode so BatchNorm uses (and doesn't update) its running stats
    was_training = module.training
    module.eval()
    try:
        with torch.no_grad():
            var_names_g = pipeline.predict(collated)["var_names_g"]
    finally:
        module.train(was_training)
    assert isinstance(var_names_g, np.ndarray)
    return var_names_g


@contextmanager
def _batch_embedder(module: CellariumModule, device: torch.device) -> Iterator[Callable[[dict[str, Any]], np.ndarray]]:
    """
    A function that embeds a batch that :meth:`CellariumData.predict_batches` yields without a module (so, with the raw
    counts) with ``module``, a trained embedding model, on ``device``: the module's ``cpu_transforms``, then the rest of
    its transforms and its model's ``predict``. The batch is left as it was. The module is in ``eval`` mode, and on
    ``device``, for the duration of the ``with`` block.
    """
    module.configure_model()  # idempotent; makes its transforms and model accessible
    was_training = module.training
    transforms_device, model_device = _device_of(module.transforms), _device_of(module.model)
    module.eval()
    module.transforms.to(device)
    module.model.to(device)

    @torch.no_grad()
    def embed_batch(batch: dict[str, Any]) -> np.ndarray:
        batch = dict(batch)  # the transforms put their results in the dictionary: not in the caller's
        # this is inference: every cell gets an embedding, so the transforms are those of the "predict" stage (which
        # leave out the ones that drop cells, such as a CellFilter)
        if len(module.cpu_transforms) > 0:
            batch = module.cpu_transforms.transform(batch, "predict")
        batch = module.transforms.transform(move_data_to_device(batch, device), "predict")
        prediction = call_func_with_batch(module.model.predict, batch)
        return torch.as_tensor(prediction["x_ng"]).detach().cpu().numpy()

    try:
        yield embed_batch
    finally:
        module.train(was_training)
        if transforms_device is not None:
            module.transforms.to(transforms_device)
        if model_device is not None:
            module.model.to(model_device)


# the sketch warns if the memory that it is expected to use is more than this fraction of the available memory
_MEMORY_WARNING_FRACTION = 0.8


def _warn_if_counts_may_not_fit(cdata: CellariumData, target_n_cells: int) -> None:
    """
    Warn if the memory that the collection of the counts of the sketch cells is expected to need is close to (or more
    than) the memory that is available: the counts of the cells of the sketch (about ``target_n_cells`` of them, in the
    AnnData that is made) are the bulk of it, and the cells that the dataloader workers have read and not yet handed on
    (up to ``prefetch_factor`` items of one shard, or batch, each) come on top. The number of nonzero counts of a cell
    is estimated from the cells of a few shards. Nothing is checked if the available memory cannot be determined.
    """
    try:
        available = available_memory_bytes()
    except ValueError:
        return
    datamodule = cdata.datamodule
    collection = datamodule.dadc
    nnz_per_cell, _ = _estimate(collection, shard_blocks(collection, 10_000), n_samples=5, sample_size=1_000)
    n_cells = min(target_n_cells, cdata.n_obs)
    counts = n_cells * (nnz_per_cell * 8 + 4)  # float32 value and int32 column index per count, an int32 row pointer
    in_flight = 0.0
    if datamodule.num_workers > 0:
        # a view is read a shard at a time (the cells of the view in it), other data a batch at a time
        if isinstance(collection, ViewCollection):
            per_item = int(np.diff([0, *collection.limits]).max())
        else:
            per_item = datamodule.batch_size
        in_flight = datamodule.num_workers * (datamodule.prefetch_factor or 2) * per_item * nnz_per_cell * 8
    needed = counts + in_flight
    if needed > _MEMORY_WARNING_FRACTION * available:
        warnings.warn(
            f"Collecting the counts of the {n_cells} cells of the sketch is expected to need about "
            f"{needed / 2**30:.0f} GiB of memory ({counts / 2**30:.0f} GiB for the counts, and about "
            f"{in_flight / 2**30:.0f} GiB for the cells that the {datamodule.num_workers} dataloader workers have read "
            f"and not yet handed on), and {available / 2**30:.0f} GiB is available. The machine may run out of memory: "
            "ask for fewer cells (target_n_cells), or use fewer dataloader workers, or return no AnnData "
            "(return_new_adata=False).",
            stacklevel=3,
        )


def geometric_sketch(
    cdata: CellariumData,
    target_n_cells: int = 1_000_000,
    embedding_module_key: str | None = None,
    n_pcs: int | None = None,
    return_new_adata: bool = True,
    accelerator: Literal["cpu", "mps", "cuda", "auto"] = "auto",
    seed: int = 0,
    store_embedding: bool = True,
) -> dict[str, anndata.AnnData | CellariumModule | pd.Series]:
    """
    Train a plaid geometric sketching model on the data in the datamodule,
    given a trained embedding model such as PCA or scVI.

    Args:
        cdata: :class:`CellariumData` instance containing the data.
        target_n_cells: The number of cells to select using geometric sketching. The sketch is exactly this
            size, unless the data has fewer cells than this (after pruning), in which case all of them are
            selected. The sketch is built as a grid over the embedding that is coarsened whenever it exceeds
            twice this many occupied voxels, keeping two random cells per voxel, and is brought to exactly this
            size at the end, as in the geometric sketching paper (see
            :class:`~cellarium.ml.models.StreamingPlaidGeometricSketch`).
        embedding_module_key: The key in ``cdata.trained_modules`` of a trained embedding model such as PCA
            (``"pca"``) or scVI (``"scvi"``), populated by training it with the api functions. Any data the model
            needs to run (such as scVI's batch column) is provided for you, see :meth:`CellariumData.using`.
            If not provided, the embedding will be a random matrix projection, after NormalizeTotal and Log1p.
            Raises ValueError if there is no trained module under this key.
        n_pcs: Number of principal components to use for the embedding if the embedding module is PCA.
            If None, all components are used. Raises ValueError if module is not PCA.
        return_new_adata: Whether to return a new AnnData object with the selected geometric sketch cells.
        accelerator: The accelerator to use for the pass over the data, in ["cpu", "mps", "cuda", "auto"]. The
            sketch itself is kept in tensors on the accelerator (except for "mps", where it is kept on the CPU),
            which is what makes it fast for millions of cells.
        seed: The random seed of the sketch: of the reservoir sampling and the final selection of cells, of the random
            projection (if there is no ``embedding_module_key``) and of the order in which the cells are streamed
            (``datamodule.shuffle_seed`` is set to it for the pass). The same seed on the same data gives the same
            sketch, up to floating point differences between devices. The cells are shuffled, not read in order,
            because the grid is set up from the first minibatch, which should be representative of the data.
        store_embedding: Whether to also embed every cell of ``cdata`` with the ``embedding_module_key`` module, in the
            second pass over the data (the one that collects the counts of the sketch cells), and store the embedding
            as ``cdata.obsm[f"X_{embedding_module_key}"]``, as :func:`~cellarium.ml.api.tools.embed` does, so that
            later steps (such as :func:`~cellarium.ml.api.tools.propagate_labels`) need no further pass over the counts
            to have the embedding of all the cells. It costs one embedding of each cell on the accelerator, and
            disk for the embedding: about ``4 * n_dimensions`` bytes per cell, in a memory-mapped file in the
            temporary directory (see :func:`~cellarium.ml.api.tools.embed`).
            It is the whole embedding of the module, also if ``n_pcs`` limits the dimensions that the sketch is made in.
            Nothing is stored (and nothing is embedded) if there is no ``embedding_module_key`` (a random
            projection is not an embedding to keep), if ``obsm`` already has the embedding of this module from
            :func:`~cellarium.ml.api.tools.embed`, or, with a warning, if it has an entry of that name that was not
            made by it. Pass ``False`` to leave this out.

    Returns:
        Dict with keys:
            "obs_names_in_sketch": Pandas series boolean mask over all the cells, indexed by
                :attr:`~cellarium.ml.api.CellariumData.cell_ids` (the key's name is historical).
            "adata": The new AnnData object containing only the selected geometric sketch cells
                (if `return_new_adata` is True), with the embedding in ``obsm[f"X_{embedding_module_key}"]``
                (``obsm["X_embedding"]`` if there is no ``embedding_module_key``), and the cell IDs of the cells in
                ``obs["cellarium_cell_id"]``. Its rows are in the order of the cells in the data.
            "module": The trained StreamingPlaidGeometricSketch module (if `return_new_adata` is False).
        Note: stores the same boolean mask in ``cdata.obs_computed['in_sketch']``.
    """
    if embedding_module_key is None:
        return _geometric_sketch(cdata, target_n_cells, None, n_pcs, return_new_adata, accelerator, seed)

    with cdata.using(embedding_module_key) as trained:
        stored_key = f"X_{embedding_module_key}"
        store: tuple[str, TrainedModule] | None = None
        if store_embedding:
            state = cdata._cached_embedding_state(embedding_module_key)
            if stored_key in cdata.obsm and state is None:
                warnings.warn(
                    f"obsm['{stored_key}'] exists and was not made by cml.tl.embed from the module "
                    f"'{embedding_module_key}', so it is not replaced by the embedding of all the cells.",
                    stacklevel=3,
                )
            elif state != "current":  # (if it is current, the embedding of all the cells is there already)
                store = (stored_key, trained)
        return _geometric_sketch(
            cdata,
            target_n_cells,
            trained.module,
            n_pcs,
            return_new_adata,
            accelerator,
            seed,
            embedding_key=stored_key,
            store=store,
        )


def _geometric_sketch(
    cdata: CellariumData,
    target_n_cells: int,
    embedding_module: CellariumModule | None,
    n_pcs: int | None,
    return_new_adata: bool,
    accelerator: Literal["cpu", "mps", "cuda", "auto"],
    seed: int,
    embedding_key: str = "X_embedding",
    store: tuple[str, TrainedModule] | None = None,
) -> dict[str, anndata.AnnData | CellariumModule | pd.Series]:
    datamodule: CellariumAnnDataDataModule = cdata.datamodule
    # the sketch is of cell names, so its pass reads them (as prediction does, but training otherwise does not)
    obs_names_field = datamodule.batch_keys_of("predict").get("obs_names_n")
    if not isinstance(obs_names_field, AnnDataField):
        raise ValueError(
            "The datamodule needs the field 'obs_names_n' (in its batch_keys or predict_batch_keys) for "
            "geometric_sketch."
        )

    if n_pcs is not None:
        if embedding_module is None:
            raise ValueError("n_pcs can only be specified if an embedding_module_key is provided.")
        else:
            if not isinstance(embedding_module.model, IncrementalPCA):
                raise ValueError("n_pcs can only be specified if the embedding module's model is IncrementalPCA.")

    if embedding_module is None:
        # the highly variable genes, or else the gene features (all the features, unless the data has others too)
        if cdata.hvg is not None:
            embedding_var_names_g = np.asarray(cdata.hvg.index[cdata.hvg])
        elif cdata.has_non_gene_features:
            embedding_var_names_g = np.asarray(cdata.gene_feature_names)
        else:
            embedding_var_names_g = datamodule.var_names_g
        restrict = cdata.hvg is not None or cdata.has_non_gene_features
        # the projection is drawn from the global torch RNG: seed it for this, and leave the RNG as it was
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            embedding_module = CellariumModule(
                cpu_transforms=(
                    [Filter(filter_list=embedding_var_names_g.tolist(), ordering=True)] if restrict else []
                ),
                transforms=[
                    Densify(),
                    NormalizeTotal(),
                    Log1p(),
                ],
                model=RandomMatrixProjection(var_names_g=embedding_var_names_g, out_features=128),
            )
            # this module is used directly below (not via `trainer.fit`), so it must be configured manually
            embedding_module.configure_model()
    var_names_g = compute_output_var_names_g(embedding_module, datamodule)

    # The embedding module's own cpu_transforms (for example the library size normalization of sparse counts
    # in front of PCA) are made those of the sketch module, so that the dataloader runs them on the CPU, just as
    # when the embedding module was trained. The rest of the embedding module runs on the accelerator.
    embedding_module.configure_model()  # idempotent; makes its transforms and model accessible
    embedding_on_accelerator = CellariumModule(
        transforms=list(embedding_module.transforms),
        model=embedding_module.model,
        is_initialized=True,  # it is trained: do not reset its parameters
    )
    embedding_on_accelerator.configure_model()

    # The grid is allowed twice as many occupied voxels as there are cells in the sketch, and each voxel keeps
    # two cells: a coarsening event leaves between target_voxels / 2 and target_voxels voxels (more than
    # target_n_cells), and the model brings the sketch to exactly target_n_cells at the end by coarsening
    # a copy of the grid a little further, as in the geometric sketching paper.
    # Every cell is in play for the sketch, as every cell gets an embedding: this is inference, so the transforms that
    # drop cells are off. (`embedding_on_accelerator` is a module, whose forward is its pipeline's predict, and the
    # cpu transforms are made to do what they do in predict whatever the stage of the dataloader that runs them.)
    module = CellariumModule(
        cpu_transforms=[_as_in_predict(transform) for transform in embedding_module.cpu_transforms],
        transforms=[embedding_on_accelerator],
        model=StreamingPlaidGeometricSketch(
            var_names_g=var_names_g,
            target_voxels=2 * target_n_cells,
            target_n_cells=target_n_cells,
            min_cells_per_bucket=1,
            max_cells_per_bucket=2,
            projector=None,
            limit_input_to_top_pcs=n_pcs,
            store_cell_data=return_new_adata,
            seed=seed,
        ),
    )

    trainer = pl.Trainer(
        accelerator=accelerator,
        devices=1,
        logger=False,
        enable_checkpointing=False,
    )
    if return_new_adata:
        _warn_if_counts_may_not_fit(cdata, target_n_cells)
    cdata._warn_if_read_amplified("The geometric sketch")
    # the retained cells are drawn as the cells stream by, so the order of the stream is part of the seed
    datamodule_shuffle_seed = datamodule.shuffle_seed
    datamodule.shuffle_seed = seed
    try:
        with temporary_batch_keys(datamodule, {"obs_names_n": obs_names_field}):
            trainer.fit(module, datamodule)
    finally:
        datamodule.shuffle_seed = datamodule_shuffle_seed
        # the trainer and the module refer to each other, which would keep the module (and the sketch it holds, on
        # the accelerator) alive until the cyclic garbage collector ran; the module no longer needs the trainer
        module.trainer = None
        # the workers of the training pass would otherwise stay (with what they hold) next to those of the next pass
        shutdown_trainer_workers(trainer)

    reservoir = module.model.get_reservoir(return_cell_data=return_new_adata, max_cells=target_n_cells)
    sketch_obs_names = reservoir["obs_names"]

    sketch_index = pd.Index(sketch_obs_names)

    # One more pass, to find the sketch cells in the data (by their position, which `predict_batches` gives for every
    # cell) and to collect their counts. Only the names of one batch at a time are looked up in the sketch, and the
    # mask of the sketch is one boolean per cell: nothing is kept for every cell but that (except the embedding of
    # every cell, if it is to be stored, which goes to `obsm`: to a file).
    in_sketch = np.zeros(cdata.n_obs, dtype=bool)
    raw_counts = SparseRowCollector()  # the counts of the sketch cells, which are the bulk of the memory used here
    raw_obs_names_list = []
    writer: ObsmWriter | None = None
    with ExitStack() as stack:
        # if the pass fails, the files of the counts collected so far are deleted at once
        stack.push(lambda exc_type, exc, traceback: raw_counts.close() if exc_type is not None else None)
        embed_batch = None
        if store is not None:
            assert embedding_module is not None
            embed_batch = stack.enter_context(_batch_embedder(embedding_module, resolve_device(accelerator)))
        for batch in cdata.predict_batches(desc="Collecting raw data for sketch cells"):
            positions = np.asarray(batch["row_indices_n"])
            if embed_batch is not None:
                values = embed_batch(batch)
                if writer is None:
                    writer = stack.enter_context(ObsmWriter(cdata.n_obs, values.shape[1], dtype=np.float32))
                writer.write(positions, values)
            batch_obs_names = np.asarray(batch["obs_names_n"])
            mask = sketch_index.get_indexer(batch_obs_names) >= 0
            if mask.any():
                in_sketch[positions[mask]] = True
                if return_new_adata:
                    raw_counts.append(sparse_tensor_to_scipy_csr(batch["x_ng"])[mask], positions[mask])
                    raw_obs_names_list.append(batch_obs_names[mask])
    if store is not None:
        assert writer is not None, "predict_batches yielded no batches"
        cdata.obsm[store[0]] = writer.result
        cdata._embedding_sources[store[0]] = (store[1], writer.result)

    sketch_series = pd.Series(in_sketch, index=cdata.cell_ids)
    cdata.obs_computed["in_sketch"] = sketch_series

    adata = None
    if return_new_adata:
        # The rows of the AnnData are in the order of the cells in the data, not reservoir order: obs and X just need
        # to agree with each other, not with `sketch_obs_names`. Only the (small) embedding needs to be reindexed to
        # match.
        collected_obs_names = np.concatenate(raw_obs_names_list)
        coverage = pd.Index(collected_obs_names).get_indexer(sketch_obs_names)
        if (coverage == -1).any():
            missing = np.asarray(sketch_obs_names)[coverage == -1]
            raise ValueError(f"Could not find raw data for sketch obs_names, e.g. {missing[:5].tolist()}")
        del raw_obs_names_list
        # the counts are assembled directly in the order of the data, freeing the collected pieces as they are used
        raw_x_ng, order = raw_counts.finish()
        raw_obs_names = collected_obs_names[order]
        raw_positions = np.flatnonzero(in_sketch)  # the positions of the sketch cells, in the order of the data
        if len(raw_positions) != raw_x_ng.shape[0]:
            raise RuntimeError("The cells collected for the sketch do not match the cells that are in the sketch.")

        embedding_pos = sketch_index.get_indexer(raw_obs_names)
        embedding = reservoir["x_ng"].to_dense().cpu().numpy()[embedding_pos]

        var = cdata.var.copy()
        if cdata.hvg is None:
            var["highly_variable"] = False
        else:
            var["highly_variable"] = cdata.hvg.reindex(var.index).fillna(False).astype(bool)

        adata = anndata.AnnData(
            X=raw_x_ng,
            obs=pd.DataFrame({CELL_ID_COLUMN: cdata.cell_ids.to_numpy()[raw_positions]}, index=raw_obs_names),
            var=var,
            obsm={embedding_key: embedding},
        )

    return {
        "obs_names_in_sketch": sketch_series,
        "adata": adata,
        "module": module,
    }
