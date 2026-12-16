# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

import importlib
from typing import Any

import anndata as ad
import lightning.pytorch as pl
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
import scipy.sparse as sp
import torch

from cellarium.ml import CellariumModule
from cellarium.ml.api import CellariumData, _data_transforms
from cellarium.ml.api._data_transforms import (
    NORMALIZED,
    NORMALIZED_LOG1P,
    QC_PER_FEATURE,
    RAW_COUNTS,
    OnePassRecipe,
    SeuratV3Recipe,
    fit_or_reuse,
)
from cellarium.ml.api.preprocessing import calculate_qc_metrics, highly_variable_genes, pseudobulk
from cellarium.ml.models import HVGSeuratV3, OnePassMeanVarStd
from cellarium.ml.transforms import Densify


def _read_counts(cdata: CellariumData) -> ad.AnnData:
    """The counts of all the cells of `cdata`, as an AnnData of its genes, read directly from its datamodule."""
    dadc = cdata.datamodule.dadc
    adata = dadc[: len(dadc)]
    return ad.AnnData(
        X=adata.X.toarray().astype(np.float64),
        obs=adata.obs[["cell_type"]].astype(str).astype("category"),
        var=pd.DataFrame(index=cdata.datamodule.var_names_g),
    )


def test_highly_variable_genes_seurat_sets_hvg_and_returns_df(cdata):
    hvg_df = highly_variable_genes(cdata, n_top_genes=10, flavor="seurat", accelerator="cpu")

    assert isinstance(hvg_df, pd.DataFrame)
    assert "highly_variable" in hvg_df.columns
    assert list(hvg_df.index) == list(cdata.datamodule.var_names_g)
    assert isinstance(cdata.trained_modules["onepass_norm1e4"].module, CellariumModule)

    # highly_variable_genes() sets cdata.hvg as a side effect, aligned to the returned mask
    pd.testing.assert_series_equal(cdata.hvg, hvg_df["highly_variable"].astype(bool), check_names=False)


# the statistics of the api functions, which the first pass over the data computes
DEFAULT_STATISTICS = {"onepass_raw", "onepass_norm1e4", "onepass_norm1e4_log1p", "qc_metrics_var"}


@pytest.mark.parametrize("flavor", ["seurat_v3", "kotliar"])
def test_highly_variable_genes_other_flavors_smoke(cdata, flavor):
    hvg_df = highly_variable_genes(cdata, n_top_genes=10, flavor=flavor, accelerator="cpu")

    assert "highly_variable" in hvg_df.columns
    assert len(hvg_df) == len(cdata.datamodule.var_names_g)
    assert all(isinstance(trained.module, CellariumModule) for trained in cdata.trained_modules.values())


@pytest.mark.parametrize(
    "flavor, expected_key",
    [("seurat", "onepass_norm1e4"), ("kotliar", "onepass_norm1e4"), ("seurat_v3", "hvg_seurat_v3")],
)
def test_highly_variable_genes_registers_trained_module(cdata, flavor, expected_key):
    highly_variable_genes(cdata, n_top_genes=10, flavor=flavor, accelerator="cpu")

    assert set(cdata.trained_modules) == {expected_key} | DEFAULT_STATISTICS
    trained = cdata.trained_modules[expected_key]
    assert isinstance(trained.module, CellariumModule)
    assert trained.complete
    assert trained.history.empty
    assert expected_key in repr(cdata)


def test_highly_variable_genes_key_added(cdata):
    highly_variable_genes(cdata, n_top_genes=10, flavor="seurat", key_added="my_onepass", accelerator="cpu")
    # the module of the statistics asked for is stored under the key, in place of its own
    assert set(cdata.trained_modules) == {"my_onepass"} | DEFAULT_STATISTICS - {"onepass_norm1e4"}


def test_highly_variable_genes_invalid_flavor_raises(cdata):
    with pytest.raises(ValueError):
        highly_variable_genes(cdata, flavor="bogus", accelerator="cpu")  # type: ignore[arg-type]


def test_highly_variable_genes_batch_key_unsupported_flavor_raises(cdata):
    with pytest.raises(ValueError):
        highly_variable_genes(cdata, n_top_genes=10, flavor="kotliar", batch_key="cell_type", accelerator="cpu")


def test_highly_variable_genes_seurat_with_batch_key_trains_and_restores_datamodule_state(cdata):
    datamodule = cdata.datamodule
    original_batch_keys = set(datamodule.batch_keys.keys())
    original_obs_columns_to_validate = getattr(datamodule.dadc, "obs_columns_to_validate", None)  # h5ad only

    hvg_df = highly_variable_genes(cdata, n_top_genes=10, flavor="seurat", batch_key="cell_type", accelerator="cpu")

    module = cdata.trained_modules["onepass_norm1e4_by_cell_type"].module
    assert isinstance(module.model, OnePassMeanVarStd)
    assert module.model.n_batch == 3  # "cell_type" has 3 categories in the synthetic fixture
    assert "highly_variable_nbatches" in hvg_df.columns
    assert hvg_df["highly_variable"].sum() == 10
    assert cdata.trained_modules["onepass_norm1e4_by_cell_type"].config["recipe"].batch_key == "cell_type"

    # side-effect-free: datamodule state restored to what it was before highly_variable_genes() ran
    assert set(datamodule.batch_keys.keys()) == original_batch_keys
    assert getattr(datamodule.dadc, "obs_columns_to_validate", None) == original_obs_columns_to_validate


@pytest.mark.parametrize("batch_key", [None, "cell_type"])
def test_highly_variable_genes_seurat_matches_scanpy(cdata, batch_key):
    n_top_genes = 10
    adata = _read_counts(cdata)
    sc.pp.normalize_total(adata, target_sum=10_000)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, flavor="seurat", n_top_genes=n_top_genes, batch_key=batch_key)

    hvg_df = highly_variable_genes(
        cdata, n_top_genes=n_top_genes, flavor="seurat", batch_key=batch_key, accelerator="cpu"
    )

    key = "onepass_norm1e4" if batch_key is None else f"onepass_norm1e4_by_{batch_key}"
    model = cdata.trained_modules[key].module.model
    # scanpy's "means" are log1p of the means of the normalized counts and, with batches, averaged over the batches
    log_means = torch.log1p(model.mean_g) if batch_key is None else torch.log1p(model.batch_mean_bg).mean(dim=0)
    np.testing.assert_allclose(log_means.numpy(), adata.var["means"], rtol=1e-4)
    np.testing.assert_allclose(hvg_df["dispersions_norm"], adata.var["dispersions_norm"], rtol=1e-3, atol=1e-4)
    if batch_key is None:
        assert set(hvg_df.index[hvg_df["highly_variable"]]) == set(adata.var_names[adata.var["highly_variable"]])


# --- genes_included ---------------------------------------------------------------------------------


def _most_expressed(adata: ad.AnnData, n: int = 20) -> list[str]:
    """The ``n`` genes with the most counts, in the order of the genes."""
    totals = np.asarray(adata.X.sum(0)).ravel()
    return adata.var_names[totals >= np.sort(totals)[-n]].tolist()


@pytest.mark.parametrize("batch_key", [None, "cell_type"])
def test_highly_variable_genes_seurat_v3_of_genes_included_matches_scanpy_on_those_genes(cdata, fits, batch_key):
    adata = _read_counts(cdata)
    kept = _most_expressed(adata)
    expected = adata[:, kept].copy()
    sc.pp.highly_variable_genes(expected, flavor="seurat_v3", n_top_genes=5, batch_key=batch_key)

    hvg_df = highly_variable_genes(
        cdata, n_top_genes=5, flavor="seurat_v3", batch_key=batch_key, genes_included=kept, accelerator="cpu"
    )

    assert hvg_df.index.tolist() == cdata.var.index.tolist()
    np.testing.assert_allclose(hvg_df.loc[kept, "variances_norm"], expected.var["variances_norm"], rtol=1e-4)
    assert set(hvg_df.index[hvg_df["highly_variable"]]) == set(expected.var_names[expected.var["highly_variable"]])
    excluded = ~hvg_df.index.isin(kept)
    assert hvg_df.loc[excluded, "variances_norm"].isna().all() and not hvg_df.loc[excluded, "highly_variable"].any()
    # the first epoch is the statistics of the raw counts, of all the genes; the second is of the genes included
    assert fits[-1] == [SeuratV3Recipe(batch_key=batch_key, genes_included=tuple(kept))]


@pytest.mark.parametrize("batch_key", [None, "cell_type"])
def test_highly_variable_genes_seurat_of_genes_included_selects_from_their_statistics(cdata, fits, batch_key):
    adata = _read_counts(cdata)
    kept = _most_expressed(adata)
    sc.pp.normalize_total(adata, target_sum=10_000)
    sc.pp.log1p(adata)
    expected = adata[:, kept].copy()
    sc.pp.highly_variable_genes(expected, flavor="seurat", n_top_genes=5, batch_key=batch_key)

    # given as a mask (a boolean Series indexed by the genes)
    mask = pd.Series(cdata.var.index.isin(kept), index=cdata.var.index)
    hvg_df = highly_variable_genes(
        cdata, n_top_genes=5, flavor="seurat", batch_key=batch_key, genes_included=mask, accelerator="cpu"
    )

    np.testing.assert_allclose(
        hvg_df.loc[kept, "dispersions_norm"], expected.var["dispersions_norm"], rtol=1e-3, atol=1e-4
    )
    assert set(hvg_df.index[hvg_df["highly_variable"]]) == set(expected.var_names[expected.var["highly_variable"]])
    assert not hvg_df.loc[~mask, "highly_variable"].any()
    assert len(fits) == 1  # the statistics of all the genes serve: one pass


def test_highly_variable_genes_genes_included_must_select_genes(cdata):
    with pytest.raises(KeyError, match="not features"):
        highly_variable_genes(cdata, genes_included=["gene0", "not_a_gene"], accelerator="cpu")
    with pytest.raises(KeyError, match="neither a var column nor a var_computed entry"):
        highly_variable_genes(cdata, genes_included="no_such_column", accelerator="cpu")


# --- fits are reused ----------------------------------------------------------------------------


def test_highly_variable_genes_seurat_and_kotliar_share_one_onepass_fit(cdata, fits):
    highly_variable_genes(cdata, n_top_genes=10, flavor="seurat", accelerator="cpu")
    trained = cdata.trained_modules["onepass_norm1e4"]
    highly_variable_genes(cdata, n_top_genes=7, flavor="kotliar", accelerator="cpu")
    highly_variable_genes(cdata, n_top_genes=5, flavor="seurat", accelerator="cpu", key_added="again")

    assert len(fits) == 1
    assert cdata.trained_modules["onepass_norm1e4"] is trained
    assert cdata.trained_modules["again"] is trained
    assert trained.config == {"recipe": OnePassRecipe()}


def test_highly_variable_genes_onepass_with_batches_serves_a_call_without_but_not_the_reverse(cdata, fits):
    highly_variable_genes(cdata, n_top_genes=10, flavor="seurat", accelerator="cpu")
    highly_variable_genes(cdata, n_top_genes=10, flavor="seurat", batch_key="cell_type", accelerator="cpu")
    assert [recipes[0].batch_key for recipes in fits] == [None, "cell_type"]

    unbatched_df = highly_variable_genes(cdata, n_top_genes=10, flavor="kotliar", accelerator="cpu")
    assert len(fits) == 2
    assert "highly_variable_nbatches" not in unbatched_df.columns


def test_highly_variable_genes_unbatched_after_batched_matches_a_fresh_fit(cdata, fits):
    highly_variable_genes(cdata, n_top_genes=10, flavor="seurat", batch_key="cell_type", accelerator="cpu")
    reused_df = highly_variable_genes(cdata, n_top_genes=10, flavor="seurat", accelerator="cpu")
    assert len(fits) == 1

    del cdata.trained_modules["onepass_norm1e4_by_cell_type"]
    fresh_df = highly_variable_genes(cdata, n_top_genes=10, flavor="seurat", accelerator="cpu")
    assert fits[1] == [OnePassRecipe()]

    # the statistics of all the cells pooled from those of the batches are those of a fit without batches, to the
    # rounding of the float32 normalization and of the float64 sums
    pd.testing.assert_frame_equal(reused_df, fresh_df, rtol=1e-5, atol=1e-6)


def test_highly_variable_genes_seurat_v3_reused_for_other_n_top_genes_but_exact_on_batch_key(cdata, fits):
    df_10 = highly_variable_genes(cdata, n_top_genes=10, flavor="seurat_v3", accelerator="cpu")
    df_5 = highly_variable_genes(cdata, n_top_genes=5, flavor="seurat_v3", accelerator="cpu")
    # the statistics of the raw counts (with the other default statistics), then the second epoch of seurat_v3
    assert fits == [[RAW_COUNTS, NORMALIZED, NORMALIZED_LOG1P, QC_PER_FEATURE], [SeuratV3Recipe()]]
    assert df_10["highly_variable"].sum() == 10
    assert df_5["highly_variable"].sum() == 5

    highly_variable_genes(cdata, n_top_genes=10, flavor="seurat_v3", batch_key="cell_type", accelerator="cpu")
    highly_variable_genes(cdata, n_top_genes=10, flavor="seurat_v3", accelerator="cpu")
    assert fits[2:] == [[OnePassRecipe(normalize_total=False, batch_key="cell_type")], [SeuratV3Recipe("cell_type")]]


def test_highly_variable_genes_seurat_v3_after_cnmf_statistics_reads_the_data_once(cdata, fits):
    # the statistics that cnmf fits (the std of the raw counts) are the first epoch of seurat_v3
    fit_or_reuse(cdata, RAW_COUNTS, accelerator="cpu")
    reused_df = highly_variable_genes(cdata, n_top_genes=10, flavor="seurat_v3", batch_key=None, accelerator="cpu")
    assert fits[1:] == [[SeuratV3Recipe()]]

    # the same genes as a model that trains its own two epochs
    model = HVGSeuratV3(var_names_g=cdata.datamodule.var_names_g, n_top_genes=10, output_path=None)
    module = CellariumModule(transforms=[Densify()], model=model)
    trainer = pl.Trainer(accelerator="cpu", devices=1, max_epochs=2, logger=False, enable_checkpointing=False)
    trainer.fit(module, cdata.datamodule)
    two_epochs_df = model._compute_hvg_df(n_top_genes=10)
    # (the model's table is sorted by rank; the api's has the genes in the order of var)
    assert list(reused_df.index) == list(cdata.var.index)
    pd.testing.assert_frame_equal(reused_df, two_epochs_df.reindex(reused_df.index), rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize(
    "device, expected_dtype",
    [("mps", "float32"), ("cpu", "float64"), ("cuda", "float64")],
    ids=lambda value: str(value),
)
def test_highly_variable_genes_seurat_v3_picks_the_accumulator_dtype_from_the_device(
    cdata, monkeypatch, device, expected_dtype
):
    # the device is faked: only the model's dtype is looked at (the fit itself runs on the cpu), and the memory check
    # does not ask the faked device how much memory it has
    monkeypatch.setattr("cellarium.ml.api._data_transforms.resolve_device", lambda accelerator: torch.device(device))
    monkeypatch.setattr(_data_transforms, "memory_available", lambda accelerator: {"the host": 2**40})
    highly_variable_genes(cdata, n_top_genes=10, flavor="seurat_v3", accelerator="cpu")
    model = cdata.trained_modules["hvg_seurat_v3"].module.model
    assert isinstance(model, HVGSeuratV3)
    assert model.accumulator_dtype == expected_dtype
    onepass = cdata.trained_modules["onepass_raw"].module.model
    assert isinstance(onepass, OnePassMeanVarStd)
    assert onepass.accumulator_dtype == expected_dtype


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_highly_variable_genes_seurat_v3_runs_on_mps(cdata, monkeypatch):
    mps_df = highly_variable_genes(cdata, n_top_genes=10, flavor="seurat_v3", batch_key="cell_type", accelerator="mps")
    assert mps_df["highly_variable"].sum() == 10

    # the same float32 arithmetic on the cpu gives nearly the same result. It is not exact, and a float64 fit
    # differs by about 1% for one gene: on data this small the LOESS fit of genes with equal means is sensitive to
    # the rounding of the means (the precision of float32 against float64 is tested on larger data in
    # tests/test_hvg_seurat_v3.py)
    cdata.trained_modules.clear()
    monkeypatch.setattr("cellarium.ml.api._data_transforms.resolve_device", lambda accelerator: torch.device("mps"))
    cpu_df = highly_variable_genes(cdata, n_top_genes=10, flavor="seurat_v3", batch_key="cell_type", accelerator="cpu")
    np.testing.assert_allclose(mps_df["variances_norm"], cpu_df["variances_norm"], rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("flavor", ["seurat", "seurat_v3"])
def test_highly_variable_genes_writes_no_csv(cdata, tmp_path, monkeypatch, flavor):
    monkeypatch.chdir(tmp_path)
    highly_variable_genes(cdata, n_top_genes=10, flavor=flavor, accelerator="cpu")
    assert list(tmp_path.glob("*.csv")) == []


def test_highly_variable_genes_seurat_v3_with_batch_key_trains_and_restores_datamodule_state(cdata):
    datamodule = cdata.datamodule
    original_batch_keys = set(datamodule.batch_keys.keys())
    original_obs_columns_to_validate = getattr(datamodule.dadc, "obs_columns_to_validate", None)  # h5ad only

    hvg_df = highly_variable_genes(cdata, n_top_genes=10, flavor="seurat_v3", batch_key="cell_type", accelerator="cpu")

    module = cdata.trained_modules["hvg_seurat_v3_by_cell_type"].module
    assert isinstance(module.model, HVGSeuratV3)
    assert module.model.use_batch_key is True
    assert module.model.n_batch == 3  # "cell_type" has 3 categories in the synthetic fixture
    assert "highly_variable_nbatches" in hvg_df.columns

    # side-effect-free: datamodule state restored to what it was before highly_variable_genes() ran
    assert set(datamodule.batch_keys.keys()) == original_batch_keys
    assert getattr(datamodule.dadc, "obs_columns_to_validate", None) == original_obs_columns_to_validate


# --- pseudobulk() ------------------------------------------------------------------------------


def test_pseudobulk_raises_without_batch_key(cdata):
    with pytest.raises(ValueError):
        pseudobulk(cdata, batch_key=None, accelerator="cpu")  # type: ignore[arg-type]


def test_pseudobulk_returns_expected_anndata_and_restores_datamodule_state(cdata):
    datamodule = cdata.datamodule
    original_batch_keys = set(datamodule.batch_keys.keys())
    original_obs_columns_to_validate = getattr(datamodule.dadc, "obs_columns_to_validate", None)  # h5ad only

    result = pseudobulk(cdata, batch_key="cell_type", accelerator="cpu")

    assert isinstance(result, ad.AnnData)
    assert result.n_vars == len(cdata.datamodule.var_names_g)
    assert result.n_obs == 3  # "cell_type" has 3 categories in the synthetic fixture
    assert list(result.var_names) == list(cdata.datamodule.var_names_g)
    assert set(result.obs_names) == {"T cell", "B cell", "NK cell"}
    assert "n_cells" in result.obs.columns
    assert result.obs["n_cells"].sum() == len(cdata.datamodule.dadc)

    # the raw counts are summed, as sparse integers, in X only; their variance is not computed
    assert set(result.layers) == set()
    assert sp.isspmatrix_csr(result.X) and result.X.dtype == np.int32
    assert result.uns["pseudobulk"] == {"X": "sum of the raw counts", "batch_key": ["cell_type"], "min_cells": 1}

    # side-effect-free: datamodule state restored to what it was before pseudobulk() ran
    assert set(datamodule.batch_keys.keys()) == original_batch_keys
    assert getattr(datamodule.dadc, "obs_columns_to_validate", None) == original_obs_columns_to_validate


def test_pseudobulk_zscore_smoke(cdata):
    result = pseudobulk(cdata, batch_key="cell_type", normalize_total=True, log1p=True, zscore=True, accelerator="cpu")

    assert result.n_obs == 3
    assert result.n_vars == len(cdata.datamodule.var_names_g)
    with pytest.raises(ValueError, match="zscore"):
        pseudobulk(cdata, batch_key="cell_type", zscore=True, accelerator="cpu")


@pytest.mark.parametrize("zscore", [False, True])
def test_pseudobulk_matches_the_statistics_of_the_groups(cdata, zscore):
    adata = _read_counts(cdata)
    x = np.log1p(10_000 * adata.X / (adata.X.sum(axis=1, keepdims=True) + 1e-6))
    if zscore:
        x = (x - x.mean(0)) / (x.std(0, ddof=1) + 1e-4)

    result = pseudobulk(
        cdata,
        batch_key="cell_type",
        normalize_total=True,
        log1p=True,
        zscore=zscore,
        variance=True,
        accelerator="cpu",
    )

    for group in result.obs_names:
        in_group = (adata.obs["cell_type"] == group).to_numpy()
        np.testing.assert_allclose(result[group].X[0], x[in_group].mean(0), rtol=1e-4, atol=1e-5)
        # the sample standard deviation, as scanpy computes it
        np.testing.assert_allclose(
            result[group].layers["pseudobulk_std"][0], x[in_group].std(0, ddof=1), rtol=1e-4, atol=1e-5
        )
        assert result.obs.loc[group, "n_cells"] == in_group.sum()


def test_pseudobulk_reuses_its_statistics_and_zscores_without_another_pass(cdata, fits):
    pseudobulk(cdata, batch_key="cell_type", log1p=True, accelerator="cpu")
    pseudobulk(cdata, batch_key="cell_type", log1p=True, zscore=True, accelerator="cpu")
    assert len(fits) == 1
    # the sums of the log1p of the counts by group (not those of the raw counts), and the statistics of the log1p of
    # all the cells
    assert [recipe.key() for recipe in fits[0][:2]] == [
        "onepass_raw_log1p_sums_grouped_by_cell_type",
        "onepass_raw_log1p",
    ]
    assert "onepass_raw_log1p_sums_grouped_by_cell_type" in cdata.trained_modules
    assert "onepass_raw_sums_grouped_by_cell_type" not in cdata.trained_modules


_DONORS = ["d0", "d1", "d2", "d_empty"]  # "d_empty" is a category that no cell has
_CONDITION_OF_DONOR = {"d0": "control", "d1": "control", "d2": "treated"}


@pytest.fixture(params=["h5ad", "deltacells"])
def donor_data(request, tmp_path, deltacells_kwargs) -> tuple[CellariumData, ad.AnnData]:
    """
    Cells of three cell types from three donors, with the donor-level obs column ``condition`` and the per-cell
    ``n_counts``, as a CellariumData (of h5ad files or a deltacells dataset) and as the AnnData it was written from.
    """
    return _donor_data(request.param, tmp_path, deltacells_kwargs)


@pytest.fixture(params=["h5ad", "deltacells"])
def combined_donor_data(request, tmp_path, deltacells_kwargs) -> tuple[CellariumData, ad.AnnData]:
    """
    Data like `donor_data`, with the column ``donor_cell_type`` of the combinations of the two that the cells have,
    of enough cells and genes for the highly variable genes of each group not to be decided by ties (a gene alone in
    its bin of mean expression has a normalized dispersion of exactly 1, two genes have ±1/√2, and which of those
    tied at the cutoff are chosen comes down to rounding).
    """
    return _donor_data(request.param, tmp_path, deltacells_kwargs, combined=True, n_cells=600, n_genes=150)


def _donor_data(
    kind: str,
    tmp_path,
    deltacells_kwargs: dict,
    combined: bool = False,
    missing_donor: bool = False,
    n_cells: int = 60,
    n_genes: int = 12,
) -> tuple[CellariumData, ad.AnnData]:
    """The data of `donor_data` (of ``n_cells`` cells and ``n_genes`` genes, in two files), with ``donor_cell_type``
    if ``combined``, and without a donor for one cell if ``missing_donor``."""
    rng = np.random.default_rng(1)
    donors = rng.choice(_DONORS[:3], size=n_cells)
    obs = pd.DataFrame(
        {
            "cell_type": pd.Categorical(rng.choice(["T cell", "B cell", "NK cell"], size=n_cells)),
            "donor": pd.Categorical(donors, categories=_DONORS),
            "condition": pd.Categorical([_CONDITION_OF_DONOR[d] for d in donors]),
            "n_counts": rng.integers(100, 10000, size=n_cells),
        },
        index=[f"cell{i}" for i in range(n_cells)],
    )
    if combined:
        obs["donor_cell_type"] = (obs["donor"].astype(str) + "_" + obs["cell_type"].astype(str)).astype("category")
    if missing_donor:
        obs.loc["cell3", "donor"] = np.nan
    x = rng.poisson(lam=rng.lognormal(1.0, 1.5, size=n_genes), size=(n_cells, n_genes)).astype(np.float32)
    adata = ad.AnnData(X=x, obs=obs, var=pd.DataFrame(index=[f"gene{k}" for k in range(n_genes)]))
    h5ad_paths = []
    half = n_cells // 2
    for i, cells in enumerate([slice(0, half), slice(half, n_cells)]):
        path = tmp_path / f"donors_{i}.h5ad"
        part = adata[cells].copy()
        part.X = sp.csr_matrix(part.X)
        if combined:  # (the copy drops the combinations that the cells of the file do not have)
            part.obs["donor_cell_type"] = part.obs["donor_cell_type"].cat.set_categories(
                obs["donor_cell_type"].cat.categories
            )
        part.write_h5ad(path)
        h5ad_paths.append(str(path))
    if kind == "h5ad":
        return CellariumData(h5ad_paths=h5ad_paths), adata
    pytest.importorskip("deltacells._core")
    from cellarium.ml.api import create_deltacells_dataset

    uri = create_deltacells_dataset(h5ad_paths, str(tmp_path / "deltacells"), tile_size=15, level=3, log=None)
    return CellariumData.from_deltacells(uri, deltacells_kwargs=deltacells_kwargs), adata


def _check_groups(
    result: ad.AnnData, adata: ad.AnnData, keys: list[str], values: np.ndarray | None = None, min_cells: int = 1
) -> None:
    """Check X (the summed counts, or the means of `values` if given, and then their standard deviations) and the keys
    of each group of `result` against `adata`, and that all the groups that have at least `min_cells` cells are
    there."""
    x = adata[:, result.var_names].X
    groups = {group: cells for group, cells in adata.obs.groupby(keys, observed=True).indices.items()}
    assert len(result) == sum(len(cells) >= min_cells for cells in groups.values())
    for i in range(len(result)):
        group = tuple(result.obs[key].iloc[i] for key in keys)
        cells = groups[group[0] if len(keys) == 1 else group]
        assert result.obs["n_cells"].iloc[i] == len(cells)
        if values is None:
            np.testing.assert_array_equal(result.X[i].toarray()[0], x[cells].sum(0))
            continue
        np.testing.assert_allclose(result.X[i], values[cells].mean(0), rtol=1e-4, atol=1e-5)
        if len(cells) > 1:
            np.testing.assert_allclose(
                result.layers["pseudobulk_std"][i], values[cells].std(0, ddof=1), rtol=1e-4, atol=1e-5
            )


def test_pseudobulk_by_several_columns(donor_data, fits):
    cdata, adata = donor_data
    result = pseudobulk(
        cdata, batch_key=["donor", "cell_type"], normalize_total=True, log1p=True, variance=True, accelerator="cpu"
    )

    x = adata[:, result.var_names].X.astype(np.float64)
    _check_groups(result, adata, ["donor", "cell_type"], np.log1p(10_000 * x / (x.sum(1, keepdims=True) + 1e-6)))
    # one row per combination that some cell has, sorted by donor and then by cell type
    expected = adata.obs.groupby(["donor", "cell_type"], observed=True).size().index
    assert list(zip(result.obs["donor"], result.obs["cell_type"])) == list(expected)
    assert result.obs_names[0] == f"{expected[0][0]}_{expected[0][1]}"
    assert isinstance(result.X, np.ndarray) and result.X.dtype == np.float32
    assert set(result.layers) == {"pseudobulk_std"}
    assert result.uns["pseudobulk"]["X"] == "mean of normalize_total > log1p of the counts"
    # condition is the same for each donor, so it is carried over; n_counts varies, so it is not
    assert list(result.obs.columns) == ["n_cells", "donor", "cell_type", "condition"]
    assert list(result.obs["condition"]) == [_CONDITION_OF_DONOR[d] for d in result.obs["donor"]]
    assert isinstance(result.obs["condition"].dtype, pd.CategoricalDtype)

    # one pass, whose statistics are then reused
    assert len(fits) == 1
    assert "onepass_norm1e4_log1p_grouped_by_donor+cell_type" in cdata.trained_modules
    pseudobulk(cdata, batch_key=["donor", "cell_type"], normalize_total=True, log1p=True, accelerator="cpu")
    assert len(fits) == 1


def test_pseudobulk_min_cells_and_genes_included(donor_data):
    cdata, adata = donor_data
    sizes = adata.obs.groupby(["donor", "cell_type"], observed=True).size()
    min_cells = int(np.median(sizes))
    genes = ["gene3", "gene0", "gene7"]
    result = pseudobulk(
        cdata, batch_key=["donor", "cell_type"], min_cells=min_cells, genes_included=genes, accelerator="cpu"
    )

    assert sorted(result.var_names) == sorted(genes)
    _check_groups(result, adata, ["donor", "cell_type"], min_cells=min_cells)
    assert 0 < len(result) < len(sizes)
    with pytest.raises(ValueError, match="No group has"):
        pseudobulk(cdata, batch_key="donor", min_cells=len(adata) + 1, accelerator="cpu")


def test_pseudobulk_checks_the_memory_before_the_pass(donor_data, monkeypatch, fits):
    cdata, _ = donor_data
    # not enough for the sums of one feature over the groups
    monkeypatch.setattr(_data_transforms, "available_memory_bytes", lambda: 10)
    with pytest.raises(MemoryError, match="min_cells"):
        pseudobulk(cdata, batch_key=["donor", "cell_type"], accelerator="cpu")
    assert fits == []


@pytest.mark.parametrize("transformed", [False, True], ids=["sums", "means"])
def test_pseudobulk_a_chunk_of_the_features_at_a_time_matches_all_at_once(donor_data, monkeypatch, fits, transformed):
    cdata, adata = donor_data
    module = importlib.import_module("cellarium.ml.api.preprocessing.pseudobulk")
    features_per_pass = module._features_per_pass
    monkeypatch.setattr(module, "_features_per_pass", lambda *args: min(5, features_per_pass(*args)))
    monkeypatch.setattr(module, "_CHUNK_BYTES", 4 * adata.n_vars * 3)  # sparse blocks of 3 rows
    keys = ["donor", "cell_type"]
    options: dict[str, Any] = dict(normalize_total=transformed, log1p=transformed, zscore=True, variance=True)
    chunked = pseudobulk(cdata, keys, accelerator="cpu", **options)

    # three passes (of 5, 5 and 2 of the 12 genes), whose statistics are not kept
    assert len(fits) == 3
    assert not any("features" in key for key in cdata.trained_modules)
    if not transformed:
        _check_groups(chunked, adata, keys)
        assert chunked.X.dtype == np.int32

    monkeypatch.setattr(module, "_features_per_pass", features_per_pass)
    whole = pseudobulk(cdata, keys, accelerator="cpu", **options)
    assert len(fits) == 4
    # with normalize_total, each cell normalized by its total of all the genes, not of those of a chunk
    if transformed:
        np.testing.assert_allclose(chunked.X, whole.X, rtol=1e-5, atol=1e-6)
    else:
        assert (chunked.X != whole.X).nnz == 0
    np.testing.assert_allclose(chunked.layers["pseudobulk_std"], whole.layers["pseudobulk_std"], rtol=1e-5, atol=1e-6)


def test_pseudobulk_leaves_out_groups_without_cells(donor_data):
    cdata, adata = donor_data
    result = pseudobulk(cdata, batch_key="donor", accelerator="cpu")

    # the category "d_empty" has no cells
    assert list(result.obs_names) == ["d0", "d1", "d2"]
    assert result.obs.index.name is None
    _check_groups(result, adata, ["donor"])
    assert list(result.obs["condition"]) == ["control", "control", "treated"]

    # nor are there rows for the donors of the cells that a view leaves out
    view = cdata[(adata.obs["donor"] != "d1").to_numpy()]
    assert list(pseudobulk(view, batch_key=["condition", "donor"], accelerator="cpu").obs_names) == [
        "control_d0",
        "treated_d2",
    ]


def test_pseudobulk_writes_to_h5ad_without_nullable_strings(donor_data, tmp_path):
    cdata, adata = donor_data
    # a string computed for the cells, one per donor (nullable inside cellarium), and the string var index of deltacells
    cdata.obs_computed["site"] = np.where(adata.obs["donor"] == "d0", "north", "south")
    cdata._var = cdata.var.set_axis(cdata.var.index.astype("string"))

    result = pseudobulk(cdata, batch_key="donor", obs_columns=["site"], accelerator="cpu")

    assert isinstance(result.obs["site"].dtype, pd.CategoricalDtype)
    assert result.var.index.dtype == object
    with ad.settings.override(allow_write_nullable_strings=False):
        result.write_h5ad(tmp_path / "pseudobulk.h5ad")
    assert ad.read_h5ad(tmp_path / "pseudobulk.h5ad").obs["site"].tolist() == ["north", "south", "south"]


def test_pseudobulk_obs_columns(donor_data):
    cdata, _ = donor_data
    result = pseudobulk(cdata, batch_key="donor", obs_columns=[], accelerator="cpu")
    assert list(result.obs.columns) == ["n_cells", "donor"]

    with pytest.raises(ValueError, match="'n_counts' has more than one value"):
        pseudobulk(cdata, batch_key="donor", obs_columns=["condition", "n_counts"], accelerator="cpu")
    with pytest.raises(KeyError):
        pseudobulk(cdata, batch_key="donor", obs_columns=["no_such_column"], accelerator="cpu")


# --- a batch_key of several columns --------------------------------------------------------------


def test_highly_variable_genes_seurat_of_several_batch_columns_matches_scanpy(combined_donor_data):
    cdata, adata = combined_donor_data
    expected = adata.copy()
    sc.pp.normalize_total(expected, target_sum=10_000)
    sc.pp.log1p(expected)
    sc.pp.highly_variable_genes(expected, flavor="seurat", n_top_genes=20, batch_key="donor_cell_type")

    hvg_df = highly_variable_genes(
        cdata, n_top_genes=20, flavor="seurat", batch_key=["donor", "cell_type"], accelerator="cpu"
    ).loc[expected.var_names]

    assert hvg_df["highly_variable"].tolist() == expected.var["highly_variable"].tolist()
    np.testing.assert_array_equal(hvg_df["highly_variable_nbatches"], expected.var["highly_variable_nbatches"])
    np.testing.assert_array_equal(hvg_df["highly_variable_intersection"], expected.var["highly_variable_intersection"])
    for column in ("means", "dispersions", "dispersions_norm"):
        np.testing.assert_allclose(hvg_df[column], expected.var[column], rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("flavor", ["seurat", "seurat_v3"])
def test_highly_variable_genes_of_several_batch_columns_equals_one_column_of_their_combinations(
    combined_donor_data, fits, flavor
):
    cdata, _ = combined_donor_data
    several = highly_variable_genes(
        cdata, n_top_genes=20, flavor=flavor, batch_key=["donor", "cell_type"], accelerator="cpu"
    )
    combined = highly_variable_genes(
        cdata, n_top_genes=20, flavor=flavor, batch_key="donor_cell_type", accelerator="cpu"
    )

    pd.testing.assert_frame_equal(several, combined, check_exact=False, rtol=1e-5)
    grouped = {"seurat": "onepass_norm1e4", "seurat_v3": "hvg_seurat_v3"}[flavor] + "_grouped_by_donor+cell_type"
    assert grouped in cdata.trained_modules
    # a second call with the same columns reads nothing
    n_passes = len(fits)
    highly_variable_genes(cdata, n_top_genes=10, flavor=flavor, batch_key=["donor", "cell_type"], accelerator="cpu")
    assert len(fits) == n_passes


def test_calculate_qc_metrics_of_several_batch_columns_counts_the_groups_that_detect_each_feature(
    combined_donor_data,
):
    cdata, adata = combined_donor_data
    calculate_qc_metrics(cdata, batch_key=["donor", "cell_type"], accelerator="cpu")

    detected = pd.DataFrame(np.asarray(adata.X) > 0, index=adata.obs_names, columns=adata.var_names)
    expected = detected.groupby([adata.obs["donor"], adata.obs["cell_type"]], observed=True).any().sum()
    n_batches = cdata.var_computed["n_batches_nonzero_by_donor+cell_type"]
    np.testing.assert_array_equal(n_batches.loc[adata.var_names], expected.to_numpy())
    assert "qc_metrics_grouped_by_donor+cell_type" in cdata.trained_modules

    calculate_qc_metrics(cdata, batch_key="donor_cell_type", var_only=True, accelerator="cpu")
    np.testing.assert_array_equal(n_batches, cdata.var_computed["n_batches_nonzero_by_donor_cell_type"])


def test_a_batch_key_of_one_column_is_that_column(cdata, fits):
    highly_variable_genes(cdata, n_top_genes=5, flavor="seurat_v3", batch_key=["cell_type"], accelerator="cpu")
    assert fits[-1] == [SeuratV3Recipe(batch_key="cell_type")]
    assert "hvg_seurat_v3_by_cell_type" in cdata.trained_modules


@pytest.mark.parametrize("kind", ["h5ad", "deltacells"])
def test_several_batch_columns_must_be_categorical_with_a_value_for_every_cell(kind, tmp_path, deltacells_kwargs, fits):
    if kind == "deltacells":
        pytest.importorskip("deltacells._core")
    cdata, _ = _donor_data(kind, tmp_path, deltacells_kwargs, missing_donor=True)
    with pytest.raises(ValueError, match=r"obs\['donor'\] has no value for 1 cells"):
        highly_variable_genes(cdata, flavor="seurat", batch_key=["donor", "cell_type"], accelerator="cpu")
    with pytest.raises(ValueError, match=r"obs\['donor'\] has no value for 1 cells"):
        calculate_qc_metrics(cdata, batch_key=["donor", "cell_type"], accelerator="cpu")
    with pytest.raises(ValueError, match="not a categorical obs column"):
        highly_variable_genes(cdata, flavor="seurat", batch_key=["cell_type", "n_counts"], accelerator="cpu")
    with pytest.raises(ValueError, match="repeated"):
        calculate_qc_metrics(cdata, batch_key=["cell_type", "cell_type"], accelerator="cpu")
    assert fits == []
