# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import pytest
import torch

from cellarium.ml.api import CellariumData
from cellarium.ml.api._data_transforms import (
    DEFAULT_ONEPASS_RECIPES,
    NORMALIZED,
    NORMALIZED_LOG1P,
    QC_PER_FEATURE,
    RAW_COUNTS,
    TPM,
    OnePassRecipe,
    QCRecipe,
    SeuratV3Recipe,
    find_trained,
    fit_or_reuse,
)
from cellarium.ml.api.cellariumdata import TrainedModule
from cellarium.ml.models import HVGSeuratV3, OnePassMeanVarStd
from cellarium.ml.transforms import Densify, Log1p, NormalizeTotal

# the batches of two obs columns: their combinations of values that the cells have
_AB = ("a", "b")
_GROUPS = (("x", "1"), ("y", "1"))
_OTHER_GROUPS = (("x", "1"),)


def test_onepass_recipe_defaults_are_those_of_normalize_total():
    normalize_total = NormalizeTotal()
    recipe = OnePassRecipe()

    assert (recipe.target_count, recipe.eps) == (normalize_total.target_count, normalize_total.eps)


@pytest.mark.parametrize("log1p", [False, True])
def test_onepass_recipe_builds_the_module_without_writing_csv(cdata, log1p):
    recipe = OnePassRecipe(target_count=500, eps=0.1, log1p=log1p)

    module = recipe.build_module(cdata)
    module.configure_model()

    assert isinstance(module.model, OnePassMeanVarStd)
    assert module.model.output_path is None
    assert module.model.var_names_g.tolist() == cdata.datamodule.var_names_g.tolist()
    assert [type(t) for t in recipe.cpu_transforms()] == [NormalizeTotal]
    assert [type(t) for t in recipe.transforms()] == [Densify, *([Log1p] if log1p else [])]
    # the module reads the sparse counts: all the transforms but Densify, on the accelerator
    assert [type(t) for t in recipe.onepass_transforms()] == [NormalizeTotal, *([Log1p] if log1p else [])]
    assert len(module.cpu_transforms) == 0
    assert [type(t) for t in module.transforms] == [type(t) for t in recipe.onepass_transforms()]
    (normalize_total,) = recipe.cpu_transforms()
    assert (normalize_total.target_count, normalize_total.eps) == (500, 0.1)


def test_onepass_recipe_with_batch_key_builds_the_batches(cdata):
    recipe = OnePassRecipe(batch_key="cell_type")

    module = recipe.build_module(cdata)
    module.configure_model()

    assert module.model.n_batch == 3
    assert set(recipe.batch_keys()) == {"batch_index_n"}
    assert OnePassRecipe().batch_keys() == {}


def test_seurat_v3_recipe_builds_the_module_without_writing_csv(cdata):
    recipe = SeuratV3Recipe(batch_key="cell_type")
    assert recipe.onepass_recipe() == OnePassRecipe(normalize_total=False, batch_key="cell_type")
    onepass = recipe.onepass_recipe().build_model(cdata)

    module = recipe.build_module(cdata, onepass=onepass, n_top_genes=5)
    module.configure_model()

    assert isinstance(module.model, HVGSeuratV3)
    assert module.model.output_path is None
    assert module.model.n_batch == 3
    assert module.model.use_batch_key


@pytest.mark.parametrize(
    "requested, cached, served",
    [
        (OnePassRecipe(), OnePassRecipe(), True),
        (OnePassRecipe(), OnePassRecipe(batch_key="a"), True),  # no batches asked for: any batches will do
        (OnePassRecipe(batch_key="a"), OnePassRecipe(batch_key="a"), True),
        (OnePassRecipe(batch_key="a"), OnePassRecipe(), False),
        (OnePassRecipe(batch_key="a"), OnePassRecipe(batch_key="b"), False),
        (OnePassRecipe(log1p=True), OnePassRecipe(), False),
        (OnePassRecipe(), OnePassRecipe(log1p=True, batch_key="a"), False),
        (OnePassRecipe(target_count=500), OnePassRecipe(), True),  # rescaled
        (TPM, OnePassRecipe(batch_key="a"), True),
        (OnePassRecipe(target_count=500, log1p=True), OnePassRecipe(log1p=True), False),  # log1p is not linear
        (OnePassRecipe(target_count=500, eps=0.1), OnePassRecipe(), False),
        (OnePassRecipe(eps=0.1), OnePassRecipe(), False),
        (OnePassRecipe(normalize_total=False), OnePassRecipe(), False),
        (OnePassRecipe(), OnePassRecipe(normalize_total=False), False),
        (OnePassRecipe(normalize_total=False), OnePassRecipe(normalize_total=False), True),
        (OnePassRecipe(), SeuratV3Recipe(), False),
        (SeuratV3Recipe(), SeuratV3Recipe(), True),
        (SeuratV3Recipe(), SeuratV3Recipe(batch_key="a"), False),  # the batches change what the model computes
        (SeuratV3Recipe(batch_key="a"), SeuratV3Recipe(), False),
        (SeuratV3Recipe(), OnePassRecipe(), False),
        (
            SeuratV3Recipe(batch_key=_AB, batch_groups=_GROUPS),
            SeuratV3Recipe(batch_key=_AB, batch_groups=_GROUPS),
            True,
        ),
        (
            SeuratV3Recipe(batch_key=_AB, batch_groups=_GROUPS),
            SeuratV3Recipe(batch_key=_AB, batch_groups=_OTHER_GROUPS),
            False,
        ),
        (QCRecipe(batch_key=_AB, batch_groups=_GROUPS), QCRecipe(batch_key=_AB, batch_groups=_GROUPS), True),
        (QCRecipe(batch_key=_AB, batch_groups=_GROUPS), QCRecipe(batch_key=_AB, batch_groups=_OTHER_GROUPS), False),
        (QCRecipe(batch_key=_AB, batch_groups=_GROUPS), QCRecipe(batch_key="a"), False),
        (QCRecipe(var_only=True), QCRecipe(batch_key=_AB, batch_groups=_GROUPS), True),  # any batches will do
        (
            QCRecipe(batch_key=_AB, batch_groups=_GROUPS, var_only=True),
            QCRecipe(batch_key=_AB, batch_groups=_GROUPS),
            True,
        ),
    ],
)
def test_recipe_is_served_by(requested, cached, served):
    assert requested.is_served_by(cached) == served


def test_value_scale_of_normalized_counts_is_the_ratio_of_the_targets():
    assert TPM.value_scale(NORMALIZED) == 100.0
    assert NORMALIZED.value_scale(TPM) == 0.01
    assert NORMALIZED.value_scale(OnePassRecipe(batch_key="a")) == 1.0
    assert NORMALIZED_LOG1P.value_scale(OnePassRecipe(target_count=500, log1p=True)) is None


def test_find_trained_prefers_the_exact_recipe_and_skips_incomplete_fits(h5ad_cdata):
    def trained(recipe, complete=True):
        return TrainedModule(module=None, config={"recipe": recipe}, complete=complete)  # type: ignore[arg-type]

    modules = h5ad_cdata.trained_modules
    modules["batched"] = batched = trained(OnePassRecipe(batch_key="a"))
    assert find_trained(h5ad_cdata, OnePassRecipe()) is batched

    modules["unbatched"] = unbatched = trained(OnePassRecipe())
    assert find_trained(h5ad_cdata, OnePassRecipe()) is unbatched
    assert find_trained(h5ad_cdata, OnePassRecipe(batch_key="a")) is batched
    assert find_trained(h5ad_cdata, OnePassRecipe(batch_key="b")) is None
    assert find_trained(h5ad_cdata, OnePassRecipe(log1p=True)) is None

    # a fit that serves as it is is preferred to one that serves rescaled
    modules["tpm"] = tpm = trained(TPM)
    assert find_trained(h5ad_cdata, OnePassRecipe()) is unbatched
    assert find_trained(h5ad_cdata, TPM) is tpm
    assert find_trained(h5ad_cdata, OnePassRecipe(target_count=500)) in (batched, unbatched, tpm)  # all rescaled

    modules["interrupted"] = trained(OnePassRecipe(log1p=True), complete=False)
    modules["loaded from a checkpoint"] = TrainedModule(module=None, config={"source": "x.ckpt"})  # type: ignore[arg-type]
    assert find_trained(h5ad_cdata, OnePassRecipe(log1p=True)) is None


def test_fingerprint_describes_what_is_computed():
    assert OnePassRecipe().fingerprint() == "normalize_total(target_count=10000, eps=1e-06)"
    assert OnePassRecipe(log1p=True).fingerprint() == "normalize_total(target_count=10000, eps=1e-06) > log1p"
    assert OnePassRecipe(batch_key="a").fingerprint().endswith(" by a")
    assert OnePassRecipe(normalize_total=False).fingerprint() == "raw counts"
    assert OnePassRecipe(normalize_total=False, log1p=True).fingerprint() == "raw counts > log1p"
    assert SeuratV3Recipe().fingerprint() == "hvg_seurat_v3"


@pytest.mark.parametrize(
    "recipe, key",
    [
        (RAW_COUNTS, "onepass_raw"),
        (NORMALIZED, "onepass_norm1e4"),
        (NORMALIZED_LOG1P, "onepass_norm1e4_log1p"),
        (TPM, "onepass_norm1e6"),
        (OnePassRecipe(normalize_total=False, log1p=True, batch_key="donor"), "onepass_raw_log1p_by_donor"),
        (OnePassRecipe(target_count=5000, eps=0.1), "onepass_norm5000_eps0.1"),
        (OnePassRecipe(normalize_total=False, eps=0.1), "onepass_raw"),  # eps does nothing without normalization
        (SeuratV3Recipe(), "hvg_seurat_v3"),
        (SeuratV3Recipe(batch_key="donor"), "hvg_seurat_v3_by_donor"),
        (SeuratV3Recipe(batch_key=_AB, batch_groups=_GROUPS), "hvg_seurat_v3_grouped_by_a+b"),
        (QCRecipe(batch_key="donor"), "qc_metrics_by_donor"),
        (QCRecipe(batch_key=_AB, batch_groups=_GROUPS, var_only=True), "qc_metrics_var_grouped_by_a+b"),
    ],
)
def test_recipe_keys_name_the_statistics(recipe, key):
    assert recipe.key() == key


@pytest.mark.parametrize("recipe_class", [OnePassRecipe, SeuratV3Recipe, QCRecipe])
def test_several_batch_columns_need_their_groups(recipe_class):
    assert recipe_class(batch_key=_AB, batch_groups=_GROUPS).fingerprint().endswith(" by a x b (2 groups)")
    with pytest.raises(ValueError, match="batch_groups go with"):
        recipe_class(batch_key=_AB)
    with pytest.raises(ValueError, match="batch_groups go with"):
        recipe_class(batch_key="a", batch_groups=_GROUPS)


@pytest.mark.parametrize("recipe", [SeuratV3Recipe(batch_key="a"), QCRecipe(batch_key="a")])
def test_a_recipe_saved_before_batch_groups_existed_still_matches(recipe):
    # a session saved before the recipe had batch_groups unpickles without the attribute: it reads the default
    old = object.__new__(type(recipe))
    object.__setattr__(old, "__dict__", {k: v for k, v in vars(recipe).items() if k != "batch_groups"})
    assert old == recipe and old.is_served_by(recipe) and recipe.is_served_by(old)
    assert old.batch_keys() == recipe.batch_keys()


def test_onepass_recipe_without_normalization_has_no_cpu_transforms(cdata):
    recipe = OnePassRecipe(normalize_total=False)
    assert recipe.cpu_transforms() == []
    assert [type(t) for t in recipe.transforms()] == [Densify]
    assert recipe.onepass_transforms() == []

    module = recipe.build_module(cdata)
    module.configure_model()
    assert len(module.cpu_transforms) == 0 and len(module.transforms) == 0


def _counts(cdata: CellariumData) -> np.ndarray:
    dadc = cdata.datamodule.dadc
    return dadc[: len(dadc)].X.toarray().astype(np.float64)


def _expected_statistics(x: np.ndarray, recipe: OnePassRecipe) -> tuple[np.ndarray, np.ndarray]:
    if recipe.normalize_total:
        x = recipe.target_count * x / (x.sum(axis=1, keepdims=True) + recipe.eps)
    if recipe.log1p:
        x = np.log1p(x)
    return x.mean(0), x.var(0, ddof=1)


def _assert_statistics_of(trained: TrainedModule, recipe: OnePassRecipe, x: np.ndarray) -> None:
    model = trained.module.model
    assert isinstance(model, OnePassMeanVarStd)
    expected_mean, expected_var = _expected_statistics(x, recipe)
    np.testing.assert_allclose(model.mean_g.numpy(), expected_mean, rtol=1e-5)
    np.testing.assert_allclose(model.var_g.numpy(), expected_var, rtol=1e-4)


def test_fit_or_reuse_fits_the_default_recipes_in_the_same_pass(cdata, fits):
    trained = fit_or_reuse(cdata, OnePassRecipe(target_count=500), accelerator="cpu")

    # one pass, for the recipe asked for and the defaults that it does not serve (NORMALIZED it serves, rescaled),
    # and the per-feature QC metrics
    assert fits == [[OnePassRecipe(target_count=500), RAW_COUNTS, NORMALIZED_LOG1P, QC_PER_FEATURE]]
    assert set(cdata.trained_modules) == {"onepass_norm500", "onepass_raw", "onepass_norm1e4_log1p", "qc_metrics_var"}
    assert cdata.trained_modules["onepass_norm500"] is trained

    # each is the module of its own recipe, with the statistics of its own preprocessing
    x = _counts(cdata)
    for recipe in [OnePassRecipe(target_count=500), RAW_COUNTS, NORMALIZED_LOG1P]:
        each = cdata.trained_modules[recipe.key()]
        assert each.complete and each.config == {"recipe": recipe}
        assert [type(t) for t in each.module.transforms] == [type(t) for t in recipe.onepass_transforms()]
        _assert_statistics_of(each, recipe, x)

    # and all the defaults are reused, NORMALIZED and TPM rescaled from the fit at 500
    for recipe in [*DEFAULT_ONEPASS_RECIPES, TPM]:
        reused = fit_or_reuse(cdata, recipe, accelerator="cpu")
        assert reused is cdata.trained_modules[recipe.key()]
        _assert_statistics_of(reused, recipe, x)
    assert cdata.trained_modules[TPM.key()].config == {
        "recipe": TPM,
        "rescaled_from": OnePassRecipe(target_count=500),
    }
    assert len(fits) == 1


def test_fit_or_reuse_stores_a_rescaled_module_once(cdata, fits):
    fit_or_reuse(cdata, NORMALIZED, accelerator="cpu")
    tpm = fit_or_reuse(cdata, TPM, accelerator="cpu", key_added="tpm")

    assert cdata.trained_modules["tpm"] is tpm and TPM.key() not in cdata.trained_modules
    assert tpm.config["rescaled_from"] == NORMALIZED and tpm.n_epochs == 0
    assert fit_or_reuse(cdata, TPM, accelerator="cpu") is tpm  # fit for TPM: found as it is
    normalized = cdata.trained_modules[NORMALIZED.key()].module.model
    torch.testing.assert_close(tpm.module.model.mean_g, 100 * normalized.mean_g)
    assert len(fits) == 1


def test_fit_or_reuse_fits_only_the_defaults_that_are_missing(cdata, fits):
    fit_or_reuse(cdata, RAW_COUNTS, accelerator="cpu")
    del cdata.trained_modules[NORMALIZED.key()]
    fit_or_reuse(cdata, OnePassRecipe(log1p=True, batch_key="cell_type"), accelerator="cpu")

    # the batched recipe serves NORMALIZED_LOG1P (and so the latter is not fit on its own)
    assert fits[1] == [OnePassRecipe(log1p=True, batch_key="cell_type"), NORMALIZED]


def test_fit_or_reuse_with_key_stores_the_module_under_the_key_too(cdata, fits):
    trained = fit_or_reuse(cdata, OnePassRecipe(), accelerator="cpu", key_added="mine")
    assert cdata.trained_modules["mine"] is trained
    assert NORMALIZED.key() not in cdata.trained_modules  # stored under the key asked for instead

    again = fit_or_reuse(cdata, OnePassRecipe(), accelerator="cpu", key_added="again")
    assert again is trained and cdata.trained_modules["again"] is trained
    assert len(fits) == 1


def test_fit_or_reuse_restores_the_datamodule_after_batched_fit(cdata):
    original_batch_keys = set(cdata.datamodule.batch_keys)

    trained = fit_or_reuse(cdata, OnePassRecipe(batch_key="cell_type"), accelerator="cpu")

    assert set(cdata.datamodule.batch_keys) == original_batch_keys
    assert set(trained.batch_keys) == {"batch_index_n"}  # what the module needs in order to run
    assert cdata.trained_modules[RAW_COUNTS.key()].batch_keys == {}  # the defaults have no batches


def test_fit_or_reuse_refits_a_statistic_that_was_deleted(cdata, fits):
    fit_or_reuse(cdata, NORMALIZED, accelerator="cpu")
    del cdata.trained_modules[NORMALIZED.key()]
    fit_or_reuse(cdata, NORMALIZED, accelerator="cpu")
    assert fits == [[NORMALIZED, RAW_COUNTS, NORMALIZED_LOG1P, QC_PER_FEATURE], [NORMALIZED]]


def test_seurat_v3_reads_the_data_once_when_the_raw_statistics_are_fit(cdata, fits):
    fit_or_reuse(cdata, RAW_COUNTS, accelerator="cpu")
    trained = fit_or_reuse(cdata, SeuratV3Recipe(), accelerator="cpu", n_top_genes=5)

    assert fits[1] == [SeuratV3Recipe()]
    assert cdata.trained_modules["hvg_seurat_v3"] is trained
    model = trained.module.model
    assert isinstance(model, HVGSeuratV3)
    assert model.onepass.x_size_b.sum().item() == len(cdata.datamodule.dadc)  # one epoch, not two
    assert trained.n_epochs == 1


def test_statistics_are_saved_and_reused_after_load(cdata, tmp_path, fits):
    fit_or_reuse(cdata, RAW_COUNTS, accelerator="cpu")
    cdata.save(str(tmp_path / "session"))

    loaded = CellariumData.load(str(tmp_path / "session"))
    trained = fit_or_reuse(loaded, RAW_COUNTS, accelerator="cpu")
    assert len(fits) == 1
    assert trained.config == {"recipe": RAW_COUNTS}
    torch.testing.assert_close(trained.module.model.std_g, cdata.trained_modules[RAW_COUNTS.key()].module.model.std_g)
