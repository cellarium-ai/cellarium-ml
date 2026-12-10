# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

import builtins
import signal
import warnings
import weakref
from types import SimpleNamespace
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
import torch

from cellarium.ml import CellariumModule
from cellarium.ml.api import CellariumData, cellariumdata
from cellarium.ml.api._data_transforms import OnePassRecipe
from cellarium.ml.api.cellariumdata import TrainingInterrupted, _ends_an_interrupted_fit
from cellarium.ml.api.preprocessing import highly_variable_genes
from cellarium.ml.api.tools import geometric_sketch, pca, scvi
from cellarium.ml.api.utils import PreciseProgressBar
from cellarium.ml.models import IncrementalPCA, SingleCellVariationalInference
from cellarium.ml.utilities.data import to_torch_sparse_csr


@pytest.fixture
def hvg_computed(cdata):
    """
    Runs the seurat HVG on `cdata`: sets `cdata.hvg` and registers the onepass module as "onepass_norm1e4" (and the
    other default statistics, which the same pass computes).
    """
    highly_variable_genes(cdata, n_top_genes=10, flavor="seurat", accelerator="cpu")


# --- pca() -----------------------------------------------------------------------------------


def test_pca_without_hvg_warns_and_uses_all_genes(cdata):
    assert cdata.hvg is None
    with pytest.warns(UserWarning, match="all genes"):
        pca(cdata, n_components=3, zscore=True, accelerator="cpu")

    module = cdata.trained_modules["pca"].module
    assert module.model.var_names_g.tolist() == cdata.datamodule.var_names_g.tolist()


def test_pca_with_hvg_does_not_warn(cdata, hvg_computed):
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*all genes")
        pca(cdata, n_components=3, zscore=True, accelerator="cpu")


def test_pca_trains_module_with_expected_shape(cdata, hvg_computed):
    pca(cdata, n_components=3, zscore=True, accelerator="cpu")

    module = cdata.trained_modules["pca"].module
    assert isinstance(module, CellariumModule)
    assert isinstance(module.model, IncrementalPCA)
    assert module.model.n_components == 3
    expected_genes = sorted(cdata.hvg.index[cdata.hvg].tolist())
    assert sorted(module.model.var_names_g.tolist()) == expected_genes


def test_pca_registers_trained_module(cdata, hvg_computed):
    pca(cdata, n_components=3, zscore=True, accelerator="cpu")

    trained = cdata.trained_modules["pca"]
    assert isinstance(trained.module.model, IncrementalPCA)
    assert trained.complete
    assert trained.history.empty
    assert "n_components=3" in repr(cdata)

    pca(cdata, n_components=3, accelerator="cpu", key_added="other_pca")
    assert {"pca", "other_pca"} | DEFAULT_STATISTICS == set(cdata.trained_modules)


DEFAULT_STATISTICS = {"onepass_raw", "onepass_norm1e4", "onepass_norm1e4_log1p", "qc_metrics_var"}


def test_pca_statistics_do_not_replace_the_hvg_onepass(cdata, hvg_computed):
    onepass = cdata.trained_modules["onepass_norm1e4"]

    pca(cdata, n_components=3, zscore=True, accelerator="cpu")

    assert cdata.trained_modules["onepass_norm1e4"] is onepass
    assert onepass.config["recipe"].log1p is False
    assert set(cdata.trained_modules) == {"pca"} | DEFAULT_STATISTICS


def test_pca_reuses_the_zscore_statistics(cdata, fits):
    pca(cdata, n_components=3, accelerator="cpu")
    pca(cdata, n_components=2, accelerator="cpu", key_added="other_pca")  # another n_components: same statistics

    assert len(fits) == 1
    assert fits[0][0] == OnePassRecipe(log1p=True)


def test_pca_without_zscore_fits_no_statistics(cdata, hvg_computed, fits):
    n_fits_by_hvg = len(fits)

    pca(cdata, n_components=3, zscore=False, accelerator="cpu")

    assert len(fits) == n_fits_by_hvg


def test_pca_after_hvg_reads_the_data_only_for_the_pca(cdata, fits):
    """
    The HVG statistics are of the normalized counts and the z-score needs those of the log1p transformed ones: the
    pass of the HVG computes both.
    """
    highly_variable_genes(cdata, n_top_genes=10, flavor="seurat", accelerator="cpu")

    pca(cdata, n_components=3, accelerator="cpu")

    assert len(fits) == 1
    assert OnePassRecipe(log1p=True) in fits[0]
    assert cdata.trained_modules["pca"].config["zscore_statistics"] == OnePassRecipe(log1p=True).fingerprint()


# --- pca() against the preprocessing and the PCA computed by hand ----------------------------------------


N_CELLS_PER_FILE, N_GENES = 100, 24


@pytest.fixture
def counts_and_cdata(make_h5ad_files):
    """The dense counts of some larger synthetic h5ad files and a CellariumData over them."""
    h5ad_paths = make_h5ad_files(n_files=2, cells_per_file=N_CELLS_PER_FILE, n_genes=N_GENES, seed=3)
    adatas = [ad.read_h5ad(path) for path in h5ad_paths]
    counts_ng = np.vstack([adata.X.toarray() for adata in adatas]).astype(np.float64)
    assert (counts_ng.std(axis=0) > 0).all()  # no gene is constant, so no singular value is zero
    return counts_ng, CellariumData(h5ad_paths=h5ad_paths)


def preprocess_with_scanpy(counts_ng: np.ndarray, var_names_g: np.ndarray, keep_g: np.ndarray) -> np.ndarray:
    """Normalize over all genes and log1p transform, then keep the genes in `keep_g`, as scanpy does."""
    adata = ad.AnnData(X=counts_ng.copy(), var=pd.DataFrame(index=var_names_g))
    sc.pp.normalize_total(adata, target_sum=10_000)
    sc.pp.log1p(adata)
    return adata.X[:, keep_g]


def zscore_with_sample_std(x_ng: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """With the sample standard deviation, as scanpy's ``pp.scale`` and the api's statistics compute it."""
    return (x_ng - x_ng.mean(axis=0)) / (x_ng.std(axis=0, ddof=1) + eps)


@pytest.mark.parametrize("zscore", [True, False])
@pytest.mark.parametrize("use_hvg", [True, False])
def test_pca_matches_pca_computed_by_hand(counts_and_cdata, zscore, use_hvg):
    counts_ng, cdata = counts_and_cdata
    var_names_g = cdata.datamodule.var_names_g
    # the genes with the most counts, so that the preprocessing before the subsetting matters
    keep_g = np.sort(np.argsort(-counts_ng.sum(axis=0))[:10]) if use_hvg else np.arange(N_GENES)
    if use_hvg:
        cdata.hvg = var_names_g[keep_g]
    n_components = len(keep_g)  # all of them: the randomized svd is then exact

    x_ng = preprocess_with_scanpy(counts_ng, var_names_g, keep_g)
    x_ng = zscore_with_sample_std(x_ng) if zscore else x_ng - x_ng.mean(axis=0)
    _, singular_values_k, components_kg = np.linalg.svd(x_ng, full_matrices=False)

    torch.manual_seed(0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*all genes")
        pca(cdata, n_components=n_components, zscore=zscore, accelerator="cpu")

    model = cdata.trained_modules["pca"].module.model
    assert model.var_names_g.tolist() == var_names_g[keep_g].tolist()
    np.testing.assert_allclose(model.explained_variance_k.numpy(), singular_values_k**2 / len(x_ng), rtol=1e-3)
    # the components are those of the data, up to their signs
    cosines_k = np.sum(model.components_kg.numpy() * components_kg, axis=1)
    np.testing.assert_allclose(np.abs(cosines_k), 1.0, atol=1e-3)


def test_pca_embedding_matches_projection_computed_by_hand(counts_and_cdata):
    counts_ng, cdata = counts_and_cdata
    var_names_g = cdata.datamodule.var_names_g
    keep_g = np.sort(np.argsort(-counts_ng.sum(axis=0))[:10])
    cdata.hvg = var_names_g[keep_g]

    x_ng = zscore_with_sample_std(preprocess_with_scanpy(counts_ng, var_names_g, keep_g))

    torch.manual_seed(0)
    pca(cdata, n_components=len(keep_g), zscore=True, accelerator="cpu")
    module = cdata.trained_modules["pca"].module

    # the embedding of the cells of the first file, through the trained pipeline from the raw counts
    first_file = cdata.datamodule.dadc[:N_CELLS_PER_FILE]
    batch = {"x_ng": to_torch_sparse_csr(first_file.X), "var_names_g": np.array(first_file.var_names)}
    prediction = module(batch)["x_ng"]
    assert isinstance(prediction, torch.Tensor)
    embedding_nk = prediction.detach().numpy()

    expected_nk = x_ng[:N_CELLS_PER_FILE] @ module.model.components_kg.numpy().T
    np.testing.assert_allclose(embedding_nk, expected_nk, rtol=1e-3, atol=1e-3)


# --- geometric_sketch() -----------------------------------------------------------------------


def test_geometric_sketch_raises_without_obs_names_key(cdata):
    del cdata.datamodule.predict_batch_keys["obs_names_n"]
    with pytest.raises(ValueError):
        geometric_sketch(cdata, target_n_cells=10)


def test_geometric_sketch_raises_n_pcs_without_embedding_module_key(cdata):
    with pytest.raises(ValueError):
        geometric_sketch(cdata, target_n_cells=10, n_pcs=2)


def test_geometric_sketch_raises_n_pcs_with_non_pca_embedding_module(cdata, hvg_computed):
    # the hvg_computed fixture trains through the api, so the onepass module is registered as "onepass_norm1e4"
    with pytest.raises(ValueError):
        geometric_sketch(cdata, target_n_cells=10, n_pcs=2, embedding_module_key="onepass_norm1e4")


def test_geometric_sketch_raises_for_unknown_embedding_module_key_and_lists_available(cdata, hvg_computed):
    with pytest.raises(ValueError, match=r"No trained module 'scvi'.*Available: \['onepass_norm1e4'"):
        geometric_sketch(cdata, target_n_cells=10, embedding_module_key="scvi")


def test_geometric_sketch_with_pca_embedding_module_key(cdata, hvg_computed):
    pca(cdata, n_components=3, zscore=True, accelerator="cpu")

    result = geometric_sketch(cdata, target_n_cells=10, embedding_module_key="pca", n_pcs=2)

    adata = result["adata"]
    assert isinstance(adata, ad.AnnData)
    assert adata.obsm["X_pca"].shape[1] == 2
    assert "X_embedding" not in adata.obsm


def test_geometric_sketch_with_scvi_embedding_module_key_provides_batch_keys_itself(cdata):
    scvi(cdata, batch_key="cell_type", n_latent=3, max_epochs=1, accelerator="cpu")
    assert "batch_index_n" not in cdata.datamodule.batch_keys  # scvi() restored the datamodule

    # no `temporary_batch_keys` needed: the key brings what the scVI module needs along
    result = geometric_sketch(cdata, target_n_cells=10, embedding_module_key="scvi")

    adata = result["adata"]
    assert isinstance(adata, ad.AnnData)
    assert adata.obsm["X_scvi"].shape[1] == 3
    assert "batch_index_n" not in cdata.datamodule.batch_keys  # and put it back


def test_geometric_sketch_default_embedding_returns_expected_keys(cdata):
    n_obs = len(cdata.datamodule.dadc)
    result = geometric_sketch(cdata, target_n_cells=10, return_new_adata=True)

    assert set(result.keys()) == {"obs_names_in_sketch", "adata", "module"}

    sketch_mask = result["obs_names_in_sketch"]
    assert isinstance(sketch_mask, pd.Series)
    assert sketch_mask.dtype == bool
    assert len(sketch_mask) == n_obs
    assert n_obs > 10
    assert sketch_mask.sum() == 10  # exactly the target

    adata = result["adata"]
    assert isinstance(adata, ad.AnnData)
    assert "X_embedding" in adata.obsm
    assert adata.n_obs == int(sketch_mask.sum())
    assert isinstance(result["module"], CellariumModule)

    # side effect: the sketch mask is also recorded in cdata.obs_computed
    pd.testing.assert_series_equal(cdata.obs_computed["in_sketch"], sketch_mask)


def test_geometric_sketch_with_sparse_coo_batches(make_h5ad_files, monkeypatch):
    # the mps accelerator gets sparse COO instead of CSR batches; force that layout on any platform
    monkeypatch.setattr(torch.mps, "is_available", lambda: True)
    cdata = CellariumData(h5ad_paths=make_h5ad_files(n_files=2, cells_per_file=20, n_genes=30))
    assert next(iter(cdata.datamodule.train_dataloader()))["x_ng"].layout == torch.sparse_coo

    result = geometric_sketch(cdata, target_n_cells=10, return_new_adata=True)

    adata = result["adata"]
    assert isinstance(adata, ad.AnnData)
    sketch_mask = result["obs_names_in_sketch"]
    assert isinstance(sketch_mask, pd.Series)
    assert adata.n_obs == int(sketch_mask.sum())


def test_geometric_sketch_returns_exactly_the_target_after_coarsening(make_h5ad_files):
    cdata = CellariumData(h5ad_paths=make_h5ad_files(n_files=2, cells_per_file=100, n_genes=30))

    # 200 cells and room for only 2 * 25 voxels: the grid coarsens on the way, and the result is still 25 cells
    result = geometric_sketch(cdata, target_n_cells=25, accelerator="cpu")

    sketch_mask = result["obs_names_in_sketch"]
    assert isinstance(sketch_mask, pd.Series)
    assert sketch_mask.sum() == 25
    adata = result["adata"]
    assert isinstance(adata, ad.AnnData)
    assert adata.n_obs == 25 and adata.obsm["X_embedding"].shape[0] == 25
    assert isinstance(result["module"], CellariumModule)
    assert len(result["module"].model.sketch_obs_names) == 25  # type: ignore[union-attr]

    # a target beyond the number of cells keeps them all
    result = geometric_sketch(cdata, target_n_cells=1000, accelerator="cpu")
    assert result["obs_names_in_sketch"].sum() == 200  # type: ignore[operator]


def test_geometric_sketch_is_reproducible_given_the_seed(make_h5ad_files):
    cdata = CellariumData(h5ad_paths=make_h5ad_files(n_files=2, cells_per_file=100, n_genes=30))
    shuffle_seed = cdata.datamodule.shuffle_seed

    def sketch(seed):
        result = geometric_sketch(cdata, target_n_cells=25, accelerator="cpu", seed=seed)
        assert isinstance(result["obs_names_in_sketch"], pd.Series)
        return result["obs_names_in_sketch"].to_numpy()

    first = sketch(seed=3)
    assert np.array_equal(first, sketch(seed=3))
    assert not np.array_equal(first, sketch(seed=4))
    assert cdata.datamodule.shuffle_seed == shuffle_seed  # put back


def test_geometric_sketch_return_new_adata_false_gives_no_adata(cdata):
    result = geometric_sketch(cdata, target_n_cells=10, return_new_adata=False)
    assert result["adata"] is None
    assert isinstance(result["module"], CellariumModule)


# --- scvi() ------------------------------------------------------------------------------------


def test_scvi_raises_without_batch_key(cdata):
    with pytest.raises(ValueError):
        scvi(cdata, batch_key=None, max_epochs=1, accelerator="cpu")  # type: ignore[arg-type]


def test_scvi_trains_module_and_restores_datamodule_state(cdata):
    datamodule = cdata.datamodule
    original_batch_keys = set(datamodule.batch_keys.keys())
    original_n_train, original_n_val = datamodule.n_train, datamodule.n_val
    original_obs_columns_to_validate = getattr(datamodule.dadc, "obs_columns_to_validate", None)  # h5ad only

    scvi(
        cdata,
        batch_key="cell_type",
        n_latent=3,
        max_epochs=2,
        val_size=0.2,
        early_stopping_patience=1,
        accelerator="cpu",
    )

    module = cdata.trained_modules["scvi"].module
    assert isinstance(module, CellariumModule)
    assert isinstance(module.model, SingleCellVariationalInference)
    assert module.model.n_latent == 3
    assert module.model.n_batch == 3  # "cell_type" has 3 categories in the synthetic fixture

    # side-effect-free: datamodule state restored to what it was before scvi() ran
    assert set(datamodule.batch_keys.keys()) == original_batch_keys
    assert datamodule.n_train == original_n_train
    assert datamodule.n_val == original_n_val
    assert getattr(datamodule.dadc, "obs_columns_to_validate", None) == original_obs_columns_to_validate


def test_scvi_registers_trained_module_with_history(cdata):
    scvi(
        cdata,
        batch_key="cell_type",
        n_latent=3,
        max_epochs=3,
        val_size=0.2,
        early_stopping_patience=100,
        log_every_n_steps=1,
        accelerator="cpu",
    )

    trained = cdata.trained_modules["scvi"]
    assert isinstance(trained.module.model, SingleCellVariationalInference)
    assert trained.complete
    assert trained.n_epochs == 3
    assert list(trained.history.columns) == ["step", "epoch", "metric", "value"]
    assert {"train_loss", "val_loss"} <= set(trained.history["metric"])
    # one validation per epoch, and the sanity check is not recorded
    assert len(trained.metric("val_loss")) == 3
    assert "scvi" in repr(cdata) and "n_latent=3" in repr(cdata)

    scvi(cdata, batch_key="cell_type", n_latent=3, max_epochs=1, accelerator="cpu", key_added="other")
    assert set(cdata.trained_modules) == {"scvi", "other"}


def test_using_provides_and_restores_the_batch_keys_a_trained_module_needs(cdata, hvg_computed):
    scvi(cdata, batch_key="cell_type", n_latent=3, max_epochs=1, accelerator="cpu")
    original_batch_keys = set(cdata.datamodule.batch_keys)

    with cdata.using("scvi") as trained:
        assert trained is cdata.trained_modules["scvi"]
        assert "batch_index_n" in cdata.datamodule.batch_keys
        assert "batch_index_n" in next(iter(cdata.datamodule.train_dataloader()))
    assert set(cdata.datamodule.batch_keys) == original_batch_keys

    # restored even if the block raises
    with pytest.raises(RuntimeError):
        with cdata.using("scvi"):
            raise RuntimeError
    assert set(cdata.datamodule.batch_keys) == original_batch_keys

    # a module that needs nothing extra leaves the datamodule alone
    with cdata.using("onepass_norm1e4"):
        assert set(cdata.datamodule.batch_keys) == original_batch_keys


def test_using_raises_for_unknown_key(cdata):
    with pytest.raises(ValueError, match="None have been trained yet"):
        with cdata.using("scvi"):
            pass


@pytest.mark.parametrize(
    "batch_size, val_check_interval, expected_val_steps",
    [
        # logged steps are 0-based (the index of the last batch before the check)
        (8, 500, [3, 7]),  # 4 batches per epoch, interval longer than an epoch: once per epoch (no error)
        (8, 2, [1, 3, 5, 7]),  # every 2 steps
        (5, 3, [2, 5, 8, 11]),  # 7 batches per epoch: every 3 steps, ignoring epoch boundaries
    ],
)
def test_scvi_val_check_interval_is_a_global_step_cadence_capped_at_once_per_epoch(
    cdata, batch_size, val_check_interval, expected_val_steps
):
    cdata.datamodule.batch_size = batch_size  # 32 training cells
    scvi(
        cdata,
        batch_key="cell_type",
        n_latent=3,
        max_epochs=2,
        val_size=0.2,
        early_stopping_patience=100,
        val_check_interval=val_check_interval,
        accelerator="cpu",
    )
    val_loss = cdata.trained_modules["scvi"].metric("val_loss")
    assert list(val_loss.index) == expected_val_steps


@pytest.mark.parametrize(
    "scvi_kwargs, expected_steps, expected_epochs",
    [
        (None, 1000, None),  # default: 1000 step warmup
        ({}, 1000, None),
        ({"kl_warmup_steps": 5}, 5, None),
        ({"kl_warmup_epochs": 7}, None, 7),  # the default step warmup must not also be applied
        ({"kl_warmup_steps": None, "kl_warmup_epochs": None}, None, None),  # no warmup
    ],
)
def test_scvi_kl_warmup_defaults_do_not_override_user_values(cdata, scvi_kwargs, expected_steps, expected_epochs):
    scvi(cdata, batch_key="cell_type", n_latent=3, max_epochs=1, scvi_kwargs=scvi_kwargs, accelerator="cpu")

    module = cdata.trained_modules["scvi"].module
    assert module.model.kl_warmup_steps == expected_steps
    assert module.model.kl_warmup_epochs == expected_epochs


def test_precise_progress_bar_formats_floats_with_more_significant_digits():
    # stand-ins for the parts of the Trainer and LightningModule that get_metrics reads
    trainer: Any = SimpleNamespace(
        loggers=[], progress_bar_metrics={"val_loss": 1523.4567891, "tiny": 0.00012345678, "n": 3}
    )
    pl_module: Any = None

    metrics = PreciseProgressBar(significant_digits=7).get_metrics(trainer, pl_module)

    # tqdm would show "1.52e+3"
    assert metrics == {"val_loss": "1523.457", "tiny": "0.0001234568", "n": 3}


class _Sentinel:
    """Something to hold in a local variable, and to see whether it is still alive."""


@pytest.fixture
def releases(monkeypatch) -> list[int]:
    """One entry for each call of ``release_unused_memory`` made by ``fit_and_register``."""
    calls: list[int] = []
    monkeypatch.setattr(cellariumdata, "release_unused_memory", lambda: calls.append(1))
    return calls


def test_a_completed_fit_releases_memory(cdata, releases):
    scvi(cdata, batch_key="cell_type", n_latent=3, max_epochs=1, accelerator="cpu")
    assert len(releases) == 1


def test_an_interrupted_fit_frees_what_the_fit_loop_held_and_restores_sigint(cdata, releases, monkeypatch):
    held = []

    def interrupt_after_first_epoch(self, trainer):
        if trainer.current_epoch == 1:
            sentinel = _Sentinel()  # a local of a frame in the traceback, like the batch of the fit loop
            held.append(weakref.ref(sentinel))
            raise KeyboardInterrupt

    monkeypatch.setattr(
        SingleCellVariationalInference, "on_train_epoch_end", interrupt_after_first_epoch, raising=False
    )
    handler_before = signal.getsignal(signal.SIGINT)
    try:
        with pytest.raises(TrainingInterrupted) as raised:
            scvi(cdata, batch_key="cell_type", n_latent=3, max_epochs=5, log_every_n_steps=1, accelerator="cpu")

        # Lightning ignores SIGINT while it shuts down, and leaves it so
        assert signal.getsignal(signal.SIGINT) == handler_before
        assert len(releases) == 1
        assert len(held) == 1 and held[0]() is None  # the traceback is still there, but its frames are empty
        assert raised.value.__traceback__ is not None
        assert cdata.trained_modules["scvi"].module.device.type == "cpu"
    finally:
        signal.signal(signal.SIGINT, handler_before)


@pytest.mark.parametrize("in_ipython", [False, True], ids=["python", "ipython"])
def test_scvi_registers_partial_module_on_interrupt(cdata, monkeypatch, in_ipython):
    def interrupt_after_first_epoch(self, trainer):
        if trainer.current_epoch == 1:
            raise KeyboardInterrupt

    monkeypatch.setattr(
        SingleCellVariationalInference, "on_train_epoch_end", interrupt_after_first_epoch, raising=False
    )
    if in_ipython:
        # IPython takes `exit` out of the builtins while it runs a cell, so Lightning's `exit(1)` is a NameError
        monkeypatch.delattr(builtins, "exit")
    # Lightning's SystemExit (or NameError) after its graceful shutdown is replaced by a one-line interruption
    with pytest.raises(TrainingInterrupted, match=r"stored as cdata\.trained_modules\['scvi'\] \(complete=False\)"):
        scvi(cdata, batch_key="cell_type", n_latent=3, max_epochs=5, log_every_n_steps=1, accelerator="cpu")

    trained = cdata.trained_modules["scvi"]
    assert not trained.complete
    assert len(trained.history) > 0
    assert "(interrupted)" in repr(cdata)


def test_an_interruption_is_shown_by_ipython_as_its_message_alone():
    interrupted = TrainingInterrupted("Training was interrupted at step 3.")
    assert isinstance(interrupted, KeyboardInterrupt)  # it stops what runs as an interruption does
    assert interrupted._render_traceback_() == ["TrainingInterrupted: Training was interrupted at step 3."]


def test_only_the_name_error_of_lightnings_exit_call_ends_an_interrupted_fit():
    try:
        try:
            raise KeyboardInterrupt
        except KeyboardInterrupt:
            exit_call  # type: ignore[name-defined] # noqa: F821, B018 -- like Lightning's `exit(1)` in IPython
    except NameError as error:
        assert _ends_an_interrupted_fit(error)
    assert not _ends_an_interrupted_fit(NameError("a bug in the training code"))
    assert _ends_an_interrupted_fit(SystemExit(1)) and _ends_an_interrupted_fit(KeyboardInterrupt())
