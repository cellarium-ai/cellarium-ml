# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

import warnings
from collections.abc import Sequence
from typing import Literal

from cellarium.ml.api._data_transforms import QCRecipe, _fit_onepass_recipes, find_trained, store_qc_results
from cellarium.ml.api._groups import resolve_batch_key
from cellarium.ml.api.cellariumdata import CellariumData
from cellarium.ml.models import QCMetrics


def calculate_qc_metrics(
    cdata: CellariumData,
    batch_key: str | Sequence[str] | None = None,
    accelerator: Literal["cpu", "mps", "cuda", "auto"] = "auto",
    var_only: bool = False,
) -> None:
    """
    Compute the quality-control metrics of the cells and of the features of the raw counts, in one pass over the
    data (see :class:`~cellarium.ml.models.QCMetrics`).

    Per cell, in ``cdata.obs_computed`` (of the gene features, unless said otherwise):

    * ``total_count`` and ``n_features_nonzero``: the gene count, and the number of genes detected;
    * ``frac_count_<name>``: the fraction of the gene count in each of the sets of genes
      :attr:`CellariumData.qc_feature_sets` (by default ``frac_count_mt``, ``frac_count_ribo`` and ``frac_count_hb``
      for the mitochondrial, ribosomal and hemoglobin genes that are detected from the gene names);
    * ``max_feature_frac``: the fraction of the gene count in the gene with the most counts;
    * ``entropy``: the entropy (in nats) of the cell's gene counts over the genes, a measure of the complexity of its
      transcriptome, with the coverage-adjusted estimator of Chao and Shen;
    * ``total_count_<type>`` and ``n_features_nonzero_<type>`` for each type of the features that are not genes
      (when the data has a ``feature_type_column``), and of the CRISPR guides, ``top_guide`` (the guide with the
      most counts), ``top_guide_count``, ``top_guide_frac`` (of the cell's guide count) and ``second_guide_count``.

    Per feature, in ``cdata.var_computed``: ``total_count``, ``mean_count_per_cell``, ``n_cells_nonzero`` (the
    number of cells in which the feature is detected), ``frac_cells_nonzero``, and with a ``batch_key``,
    ``n_batches_nonzero_by_<batch_key>`` (the number of batches in which the feature is detected).

    The per-cell metrics are computed only by this function, in a pass over the data that also computes the
    statistics that the other api functions use, if they are not computed yet. It makes the pass if the metrics are
    not computed yet, or again if the feature types or :attr:`CellariumData.qc_feature_sets` have changed since, or for
    a ``batch_key`` that they were not computed with; otherwise it reads nothing. The fitted module is stored as
    ``cdata.trained_modules["qc_metrics"]`` (or ``"qc_metrics_by_<batch_key>"``, or for several columns
    ``"qc_metrics_grouped_by_<a>+<b>"``).

    With ``var_only``, only the per-feature metrics are computed, in a pass that fits nothing else, which is several
    times faster (on the CPU in particular): no per-cell metric is put in ``cdata.obs_computed``. The first pass over
    the data of any api function (for example :func:`~cellarium.ml.api.preprocessing.highly_variable_genes` or
    :func:`~cellarium.ml.api.tools.pca`) computes these too, without a ``batch_key``. Metrics already computed (of the
    ``batch_key``, if it is given) serve without reading the data; the module of a new pass is stored as
    ``cdata.trained_modules["qc_metrics_var"]`` (or ``"qc_metrics_var_by_<batch_key>"``).

    Args:
        cdata: :class:`CellariumData` instance containing the data.
        batch_key: The categorical ``obs`` column of the batches, for the number of batches in which each feature is
            detected, or a list of them, whose combinations of values that the cells have are the batches (for
            example ``["assay", "suspension_type"]``, as if the columns were combined into one): then every cell needs
            a value in each, and the metric is ``n_batches_nonzero_by_<a>+<b>``.
        accelerator: The accelerator to use for the pass, in ["cpu", "mps", "cuda", "auto"].
        var_only: Compute only the per-feature metrics (in ``cdata.var_computed``).

    Raises:
        ValueError: If a column of ``batch_key`` is not a categorical ``obs`` column of the data, or with several
            columns a cell has no value in one of them.

    Warns:
        UserWarning: If some of the default sets of genes (mitochondrial, ribosomal, hemoglobin) were not detected
            (unless ``var_only``).
    """
    batch_key, batch_groups = resolve_batch_key(cdata, batch_key)
    notes = {} if var_only else cdata.qc_feature_sets.notes
    if notes:
        missing = ", ".join(f"{name!r} ({note})" for name, note in notes.items())
        warnings.warn(
            f"Some of the default QC feature sets were not detected, so they have no frac_count_<name>: {missing}. "
            "Set them with cdata.qc_feature_sets[name] = <gene names>.",
            stacklevel=2,
        )

    recipe = (
        QCRecipe(batch_key=batch_key, var_only=True, batch_groups=batch_groups)
        if var_only
        else QCRecipe.of(cdata, batch_key, batch_groups)
    )
    trained = find_trained(cdata, recipe)
    expected = {} if var_only else recipe.build_model(cdata).cell_metric_dtypes()
    if trained is None or any(name not in cdata.obs_computed for name in expected):
        # (the per-cell metrics are not kept in the module: they are computed again if they are not in obs_computed)
        _fit_onepass_recipes(cdata, recipe, accelerator, key_added=None, with_defaults=not var_only)
        return
    model = trained.module.model
    assert isinstance(model, QCMetrics)
    store_qc_results(cdata, model, batch_key)
