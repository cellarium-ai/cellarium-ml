# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

"""
Recipes for the statistics models that api functions fit over all the genes of ``cdata.datamodule``: the
:class:`~cellarium.ml.models.OnePassMeanVarStd` that the highly variable gene flavors ``"seurat"`` and ``"kotliar"``,
the z-scoring of :func:`~cellarium.ml.api.tools.pca`, the scaling of :func:`~cellarium.ml.api.tools.cnmf` and
:func:`~cellarium.ml.api.preprocessing.pseudobulk` read, and the :class:`~cellarium.ml.models.HVGSeuratV3`.

A recipe says everything that determines what such a model computes. It builds the module to fit, and the fitted
module is stored in ``cdata.trained_modules`` (under :meth:`OnePassRecipe.key`, unless the caller names it) with the
recipe in its ``config``, so that asking for the same statistics again (a different ``n_top_genes``, another HVG
flavor, another PCA, a saved and loaded session) does not read the data again. The models do not know what is later
done with their statistics (the HVG flavor and ``n_top_genes``, for example), so those are not part of a recipe.
Nor is the precision of the accumulators: statistics fit in float32 (on MPS) serve everywhere.

Reading the data is what takes the time, so a pass that fits one :class:`OnePassRecipe` also fits the
:data:`DEFAULT_ONEPASS_RECIPES` that the api functions use (unless they are fit already), each over its own
preprocessing of the same sparse counts. Normalized counts that differ only in their target total are multiples of
one another, so the statistics of one serve the others, rescaled (see :meth:`OnePassRecipe.value_scale`): the TPM
statistics of cNMF are those of :data:`NORMALIZED`, for example.
"""

import math
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Literal

import lightning.pytorch as pl
import numpy as np
import torch
from torch import nn

from cellarium.ml import CellariumModule, CellariumPipeline
from cellarium.ml.api._datamodule_context import batch_index_field, temporary_batch_keys
from cellarium.ml.api.cellariumdata import CellariumData, TrainedModule, fit_and_register
from cellarium.ml.api.utils import resolve_device
from cellarium.ml.models import CellariumModel, HVGSeuratV3, OnePassMeanVarStd
from cellarium.ml.transforms import Densify, Log1p, NormalizeTotal
from cellarium.ml.utilities.data import AnnDataField

Accelerator = Literal["cpu", "mps", "cuda", "auto"]

_DEFAULT_TARGET_COUNT = 10_000
_DEFAULT_EPS = 1e-6


def _batch_keys(batch_key: str | None) -> dict[str, AnnDataField]:
    if batch_key is None:
        return {}
    return {"batch_index_n": batch_index_field(batch_key)}


def _n_batch(cdata: CellariumData, batch_key: str | None) -> int:
    return 1 if batch_key is None else cdata.datamodule.obs_key_nunique(batch_key)


def accumulator_dtype_for(accelerator: Accelerator) -> Literal["float32", "float64"]:
    """The precision of the accumulators of the statistics models: float32 on MPS (which has no float64)."""
    return "float32" if resolve_device(accelerator).type == "mps" else "float64"


@dataclass(frozen=True)
class OnePassRecipe:
    """
    A :class:`~cellarium.ml.models.OnePassMeanVarStd` over the library-size normalized (and optionally log1p
    transformed) counts of all genes, with per-``batch_key`` statistics if ``batch_key`` is given. The pooled
    ``mean_g`` and ``std_g`` do not depend on the batches. With ``normalize_total=False`` the counts are not
    normalized (``target_count`` and ``eps`` then do nothing).

    The defaults of ``target_count`` and ``eps`` are those of :class:`~cellarium.ml.transforms.NormalizeTotal`.
    """

    target_count: int = _DEFAULT_TARGET_COUNT
    eps: float = _DEFAULT_EPS
    log1p: bool = False
    batch_key: str | None = None
    normalize_total: bool = True

    def cpu_transforms(self) -> list[nn.Module]:
        """The transforms to run on the cpu, in front of any gene :class:`~cellarium.ml.transforms.Filter`."""
        if not self.normalize_total:
            return []
        return [NormalizeTotal(target_count=self.target_count, eps=self.eps)]

    def transforms(self) -> list[nn.Module]:
        """
        The transforms to run after those of :meth:`cpu_transforms`, for a model that needs dense counts (such as
        :func:`~cellarium.ml.api.tools.pca`'s).
        """
        return [Densify(), *([Log1p()] if self.log1p else [])]

    def onepass_transforms(self) -> list[nn.Module]:
        """
        All the transforms of :meth:`cpu_transforms` and :meth:`transforms` but
        :class:`~cellarium.ml.transforms.Densify`, to run on the accelerator in front of the
        :class:`~cellarium.ml.models.OnePassMeanVarStd`, which reads the sparse counts.
        """
        return [*self.cpu_transforms(), *([Log1p()] if self.log1p else [])]

    def batch_keys(self) -> dict[str, AnnDataField]:
        """The data fields beyond ``cdata.datamodule.batch_keys`` that the module needs in order to run."""
        return _batch_keys(self.batch_key)

    def build_model(
        self, cdata: CellariumData, accumulator_dtype: Literal["float32", "float64"] = "float64"
    ) -> OnePassMeanVarStd:
        return OnePassMeanVarStd(
            var_names_g=cdata.datamodule.var_names_g,
            n_batch=_n_batch(cdata, self.batch_key),
            output_path=None,
            accumulator_dtype=accumulator_dtype,
        )

    def build_module(
        self, cdata: CellariumData, accumulator_dtype: Literal["float32", "float64"] = "float64"
    ) -> CellariumModule:
        return CellariumModule(
            transforms=self.onepass_transforms(),
            model=self.build_model(cdata, accumulator_dtype),
        )

    def value_scale(self, other: Any) -> float | None:
        """
        The factor ``c`` for which the values of this recipe are ``c`` times those of the recipe ``other``, if a
        module fitted for ``other`` can stand in for this one, with its statistics rescaled (the means by ``c``, the
        variances by ``c ** 2``); else ``None``.

        It can when either this recipe has no ``batch_key`` or ``other`` has the same, and every other field is the
        same, except that ``target_count`` may differ if the counts are normalized but not log1p transformed (as
        ``target_count * x / (total + eps)`` is proportional to ``target_count``).
        """
        if not isinstance(other, OnePassRecipe) or (self.batch_key is not None and other.batch_key != self.batch_key):
            return None
        if (other.eps, other.log1p, other.normalize_total) != (self.eps, self.log1p, self.normalize_total):
            return None
        if other.target_count == self.target_count:
            return 1.0
        if self.normalize_total and not self.log1p:
            return self.target_count / other.target_count
        return None

    def is_served_by(self, other: Any) -> bool:
        """Whether a module fitted for the recipe ``other`` can stand in for this one (see :meth:`value_scale`)."""
        return self.value_scale(other) is not None

    def fingerprint(self) -> str:
        """A short description of the statistics, for the record of what was computed."""
        steps = [f"normalize_total(target_count={self.target_count}, eps={self.eps})"]
        if not self.normalize_total:
            steps = ["raw counts"]
        if self.log1p:
            steps.append("log1p")
        batches = "" if self.batch_key is None else f" by {self.batch_key}"
        return " > ".join(steps) + batches

    def key(self) -> str:
        """
        The key of the fitted module in ``cdata.trained_modules``, for example ``"onepass_raw"``,
        ``"onepass_norm1e4_log1p"`` or ``"onepass_norm1e6_by_donor"``. Different recipes have different keys.
        """
        parts = ["onepass"]
        if self.normalize_total:
            exponent = round(math.log10(self.target_count)) if self.target_count > 0 else 0
            target = f"1e{exponent}" if 10**exponent == self.target_count else str(self.target_count)
            parts.append(f"norm{target}")
            if self.eps != _DEFAULT_EPS:
                parts.append(f"eps{self.eps:g}")
        else:
            parts.append("raw")
        if self.log1p:
            parts.append("log1p")
        if self.batch_key is not None:
            parts.append(f"by_{self.batch_key}")
        return "_".join(parts)


# the statistics that the api functions use by default: a pass that fits a OnePassRecipe fits these too
RAW_COUNTS = OnePassRecipe(normalize_total=False)  # cnmf (and the HVG flavor "seurat_v3")
NORMALIZED = OnePassRecipe()  # the HVG flavors "seurat" and "kotliar"
NORMALIZED_LOG1P = OnePassRecipe(log1p=True)  # pca
TPM = OnePassRecipe(target_count=1_000_000)  # the refit of cnmf: served by NORMALIZED, rescaled
DEFAULT_ONEPASS_RECIPES = (RAW_COUNTS, NORMALIZED, NORMALIZED_LOG1P)


@dataclass(frozen=True)
class SeuratV3Recipe:
    """
    A :class:`~cellarium.ml.models.HVGSeuratV3` over the counts of all genes, per ``batch_key`` if it is given. Its
    first epoch, the mean and variance of the raw counts, is the :meth:`onepass_recipe`.
    """

    batch_key: str | None = None

    def batch_keys(self) -> dict[str, AnnDataField]:
        """The data fields beyond ``cdata.datamodule.batch_keys`` that the module needs in order to run."""
        return _batch_keys(self.batch_key)

    def onepass_recipe(self) -> OnePassRecipe:
        """The statistics that take the place of the first epoch of the model."""
        return OnePassRecipe(normalize_total=False, batch_key=self.batch_key)

    def build_module(
        self,
        cdata: CellariumData,
        onepass: OnePassMeanVarStd,
        n_top_genes: int,
        accumulator_dtype: Literal["float32", "float64"] = "float64",
    ) -> CellariumModule:
        """
        ``onepass`` is the fitted :meth:`onepass_recipe` (or a module that serves it). ``n_top_genes`` is what the
        model precomputes when it is fit; the fitted statistics do not depend on it, so the result can be read for
        any number of genes. ``accumulator_dtype`` is the precision of the model's sums, which has to be float32 on
        a device without float64 (MPS).
        """
        return CellariumModule(
            model=HVGSeuratV3(
                var_names_g=cdata.datamodule.var_names_g,
                n_top_genes=n_top_genes,
                use_batch_key=self.batch_key is not None,
                n_batch=_n_batch(cdata, self.batch_key),
                output_path=None,
                accumulator_dtype=accumulator_dtype,
                onepass=onepass,
            ),
        )

    def is_served_by(self, other: Any) -> bool:
        """The batch structure changes what the model computes, so only the same recipe serves."""
        return self == other

    def fingerprint(self) -> str:
        """A short description of the statistics, for the record of what was computed."""
        return "hvg_seurat_v3" + ("" if self.batch_key is None else f" by {self.batch_key}")

    def key(self) -> str:
        """The key of the fitted module in ``cdata.trained_modules``."""
        return "hvg_seurat_v3" + ("" if self.batch_key is None else f"_by_{self.batch_key}")


Recipe = OnePassRecipe | SeuratV3Recipe


class OnePassBundle(CellariumModel):
    """
    Several :class:`~cellarium.ml.models.OnePassMeanVarStd`, each over its own preprocessing of the same counts, fit in
    one pass over the data. Each branch is the :meth:`OnePassRecipe.onepass_transforms` of a recipe and its model; a
    branch without a ``batch_key`` does not see the batches. The counts stay sparse (when they arrive sparse): the
    transforms and the models work on the stored values.

    The bundle is not kept: once it is fit, each model is put in the module of its own recipe (see
    :func:`fit_or_reuse`).
    """

    def __init__(
        self,
        recipes: list[OnePassRecipe],
        models: list[OnePassMeanVarStd],
    ) -> None:
        super().__init__()
        self.recipes = list(recipes)
        self.branches = nn.ModuleList(
            CellariumPipeline([*recipe.onepass_transforms(), model]) for recipe, model in zip(recipes, models)
        )

    @property
    def models(self) -> list[OnePassMeanVarStd]:
        models = []
        for branch in self.branches:
            assert isinstance(branch, CellariumPipeline)
            model = branch[-1]
            assert isinstance(model, OnePassMeanVarStd)
            models.append(model)
        return models

    def reset_parameters(self) -> None:
        for model in self.models:
            model.reset_parameters()

    def forward(
        self,
        x_ng: torch.Tensor,
        var_names_g: np.ndarray,
        batch_index_n: torch.Tensor | None = None,
        total_mrna_umis_n: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        for recipe, branch in zip(self.recipes, self.branches):
            # the transforms make new tensors: each branch starts from the same counts
            batch: dict[str, Any] = {"x_ng": x_ng, "var_names_g": var_names_g}
            if recipe.batch_key is not None:
                batch["batch_index_n"] = batch_index_n
            if total_mrna_umis_n is not None:
                batch["total_mrna_umis_n"] = total_mrna_umis_n
            branch(batch)
        return {}

    def on_train_start(self, trainer: pl.Trainer) -> None:
        for model in self.models:
            model.on_train_start(trainer)

    def on_train_epoch_end(self, trainer: pl.Trainer) -> None:
        # combines the statistics of the processes, and ends the training after the one epoch
        for model in self.models:
            model.on_train_epoch_end(trainer)


def _recipe_of(trained: TrainedModule) -> Recipe | None:
    recipe = trained.config.get("recipe")
    return recipe if isinstance(recipe, (OnePassRecipe, SeuratV3Recipe)) else None


def _serve_rank(recipe: Recipe, fitted_for: Recipe) -> int:
    """How directly a module fit for ``fitted_for`` serves ``recipe``: 0 fit for it, 1 as it is, 2 rescaled."""
    if fitted_for == recipe:
        return 0
    if isinstance(recipe, OnePassRecipe) and recipe.value_scale(fitted_for) != 1.0:
        return 2
    return 1


def find_trained(cdata: CellariumData, recipe: Recipe) -> TrainedModule | None:
    """
    The complete module in ``cdata.trained_modules`` fit for ``recipe`` (preferred), or for a recipe that serves it
    as it is, or rescaled (see ``recipe.is_served_by``), or ``None``.
    """
    best: tuple[int, TrainedModule] | None = None
    for trained in cdata.trained_modules.values():
        fitted_for = _recipe_of(trained)
        if trained.complete and fitted_for is not None and recipe.is_served_by(fitted_for):
            rank = _serve_rank(recipe, fitted_for)
            if best is None or rank < best[0]:
                best = (rank, trained)
    return None if best is None else best[1]


def _rescaled(cdata: CellariumData, recipe: OnePassRecipe, trained: TrainedModule) -> TrainedModule:
    """The module of ``recipe``, with the statistics of ``trained`` (fit for a recipe that serves it) rescaled."""
    fitted_for = _recipe_of(trained)
    scale = recipe.value_scale(fitted_for)
    assert isinstance(fitted_for, OnePassRecipe) and scale is not None
    source = trained.module.model
    assert isinstance(source, OnePassMeanVarStd)
    module = recipe.build_module(cdata, source.accumulator_dtype)
    module.configure_model()
    assert isinstance(module.model, OnePassMeanVarStd)
    module.model.load_moments_from(source, scale=scale)
    return TrainedModule(
        module=module,
        config={"recipe": recipe, "rescaled_from": fitted_for},
        n_epochs=0,
        complete=True,
        batch_keys=recipe.batch_keys(),
    )


def _fit(
    cdata: CellariumData,
    module: CellariumModule,
    accelerator: Accelerator,
    batch_keys: dict[str, AnnDataField],
    key: str | None,
    config: dict[str, Any],
) -> TrainedModule:
    trainer = pl.Trainer(
        accelerator=accelerator,
        devices=1,
        logger=False,
        enable_checkpointing=False,
    )
    ctx = temporary_batch_keys(cdata.datamodule, batch_keys) if batch_keys else nullcontext()
    with ctx:
        return fit_and_register(cdata, trainer, module, key, config=config, batch_keys=batch_keys)


def _fit_onepass_recipes(
    cdata: CellariumData,
    recipe: OnePassRecipe,
    accelerator: Accelerator,
    key_added: str | None,
) -> TrainedModule:
    """
    Fit ``recipe``, and in the same pass the :data:`DEFAULT_ONEPASS_RECIPES` that are not fit yet (and that it does
    not serve), and store each in ``cdata.trained_modules``: ``recipe`` under ``key_added`` (or its key), the others
    under their keys. If the fit is interrupted, nothing is stored.
    """
    recipes = [recipe] + [
        default
        for default in DEFAULT_ONEPASS_RECIPES
        if default != recipe and not default.is_served_by(recipe) and find_trained(cdata, default) is None
    ]
    accumulator_dtype = accumulator_dtype_for(accelerator)
    bundle = OnePassBundle(recipes, [r.build_model(cdata, accumulator_dtype) for r in recipes])
    print(f"Computing statistics in one pass over the data: {', '.join(r.key() for r in recipes)}")
    fitted = _fit(
        cdata,
        CellariumModule(model=bundle),
        accelerator,
        recipe.batch_keys(),
        key=None,
        config={"recipes": recipes},
    )

    assert isinstance(fitted.module.model, OnePassBundle)
    requested = None
    for each, model in zip(recipes, fitted.module.model.models):
        # the module that a fit of the recipe alone would have made, with the statistics of the bundle
        module = each.build_module(cdata, accumulator_dtype)
        module.configure_model()
        module.model.load_state_dict(model.state_dict())
        trained = TrainedModule(
            module=module,
            config={"recipe": each},
            n_epochs=fitted.n_epochs,
            complete=True,
            batch_keys=each.batch_keys(),
        )
        cdata.trained_modules[key_added if each is recipe and key_added is not None else each.key()] = trained
        if each is recipe:
            requested = trained
    assert requested is not None
    return requested


def fit_or_reuse(
    cdata: CellariumData,
    recipe: Recipe,
    accelerator: Accelerator,
    key_added: str | None = None,
    **build_kwargs: Any,
) -> TrainedModule:
    """
    The trained module for ``recipe``: one already in ``cdata.trained_modules`` that was fit for the recipe (or for
    one that stands in for it, see ``recipe.is_served_by``), else a new one fit over ``cdata.datamodule``.

    A new fit is stored in ``cdata.trained_modules``, under ``key_added`` or else the recipe's key, with the recipe
    as its ``config["recipe"]``; a fit of a :class:`OnePassRecipe` also fits and stores the
    :data:`DEFAULT_ONEPASS_RECIPES` that are not fit yet. So is a module made from the statistics of one fit for a
    recipe that serves this one rescaled (without reading the data; its ``config["rescaled_from"]`` is that recipe).
    A :class:`SeuratV3Recipe` takes its first epoch from its :meth:`~SeuratV3Recipe.onepass_recipe` (fit or reused
    the same way). If ``key_added`` is given and the module is reused, it is also stored under ``key_added``.

    Args:
        cdata: :class:`CellariumData` instance containing the data.
        recipe: The statistics to fit.
        accelerator: The accelerator to use for training the module, in ["cpu", "mps", "cuda", "auto"]. On MPS the
            accumulators are float32.
        key_added: The key under which to store the trained module in ``cdata.trained_modules``, replacing any
            module already there under that key.
        **build_kwargs: Passed to ``recipe.build_module`` when a new module is fit.
    """
    trained = find_trained(cdata, recipe)
    if trained is not None:
        fitted_for = _recipe_of(trained)
        assert fitted_for is not None
        if isinstance(recipe, OnePassRecipe) and _serve_rank(recipe, fitted_for) == 2:
            trained = _rescaled(cdata, recipe, trained)
            cdata.trained_modules[recipe.key() if key_added is None else key_added] = trained
        elif key_added is not None:
            cdata.trained_modules[key_added] = trained
        return trained

    if isinstance(recipe, OnePassRecipe):
        return _fit_onepass_recipes(cdata, recipe, accelerator, key_added)

    onepass = fit_or_reuse(cdata, recipe.onepass_recipe(), accelerator).module.model
    assert isinstance(onepass, OnePassMeanVarStd)
    module = recipe.build_module(
        cdata, onepass=onepass, accumulator_dtype=accumulator_dtype_for(accelerator), **build_kwargs
    )
    return _fit(
        cdata,
        module,
        accelerator,
        recipe.batch_keys(),
        key=recipe.key() if key_added is None else key_added,
        config={"recipe": recipe},
    )
