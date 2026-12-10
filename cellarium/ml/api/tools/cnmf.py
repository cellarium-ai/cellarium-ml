# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

import gc
import os
import warnings
from collections.abc import Sequence
from typing import Any, Literal

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import squareform
from tqdm.auto import tqdm

from cellarium.ml import CellariumModule
from cellarium.ml.api import _cnmf_consensus as cc
from cellarium.ml.api import _cnmf_plots as plots
from cellarium.ml.api._cli_config import (
    CLIConfig,
    Component,
    HighlyVariableGeneNames,
    ModuleValue,
    TrainingSpec,
    with_cli_config,
    write_cli_config,
)
from cellarium.ml.api._data_transforms import RAW_COUNTS, TPM, fit_or_reuse
from cellarium.ml.api._obsm_storage import ObsmWriter
from cellarium.ml.api._view_collections import RamCollection, unwrap_collection
from cellarium.ml.api.cellariumdata import CellariumData, fit_and_register
from cellarium.ml.api.utils import LossHistory, PreciseProgressBar, release_memory_after, resolve_device
from cellarium.ml.callbacks import SaveFinalCheckpoint
from cellarium.ml.models import AmortizedOnlineNonNegativeMatrixFactorization, OnlineNonNegativeMatrixFactorization
from cellarium.ml.models.ols import StreamingOrdinaryLeastSquares, _solve_dtype
from cellarium.ml.transforms import Densify, DivideByScale, Filter, NormalizeTotal
from cellarium.ml.utilities.data import sparse_rows_cols_values

_FORMAT_VERSION = 2  # 2 added the pooled consensus
_READABLE_FORMAT_VERSIONS = (1, 2)
_KOTLIAR_DENSITY_THRESHOLD = 0.5
_KOTLIAR_LOCAL_NEIGHBORHOOD_SIZE = 0.3
_TPM_TARGET_COUNT = 1_000_000
_ZSCORE_EPS = 1e-12  # added to the standard deviation of each gene, as by ZScore
# the most elements of the temporary (stored counts x programs) array of a sum over the counts of a batch
_MAX_SCATTER_ELEMENTS = 2**25
# The number of cells per batch of the passes over the cells. The loadings of a batch are solved for by FISTA, whose
# iterations cost mostly a fixed amount of time each (the launch of a few small kernels) for up to tens of thousands of
# cells, so large batches make the passes several times faster. The refit also keeps the counts of all the genes of
# each batch, which a batch of 32768 cells with ~2000 stored counts each makes ~1 GB, for every batch that the
# dataloader workers have ready (by default two per worker), hence its smaller default.
_PASS_BATCH_SIZE = 32768
_REFIT_BATCH_SIZE = 8192

Accelerator = Literal["cpu", "mps", "cuda", "auto"]


def _is_nmf_model(model: object) -> bool:
    """Whether ``model`` is a :class:`NonNegativeMatrixFactorization` (by class name, which survives module reloads)."""
    return any(c.__name__ == "NonNegativeMatrixFactorization" for c in type(model).__mro__)


class _CompensatedSum:
    """
    A running sum of tensors with compensated (Kahan) summation: its rounding error stays at about that of a single
    addition, instead of growing with the number of terms, which matters in float32 (on MPS, which has no float64).
    """

    def __init__(self, shape: tuple[int, ...], device: torch.device, dtype: torch.dtype) -> None:
        self.total = torch.zeros(shape, device=device, dtype=dtype)
        self._compensation = torch.zeros_like(self.total)

    def add(self, value: torch.Tensor) -> None:
        corrected = value.to(self.total.dtype) - self._compensation
        total = self.total + corrected
        self._compensation = (total - self.total) - corrected
        self.total = total


class _ZScoredRegressionSums:
    """
    The sums that the ordinary least squares regression (without an intercept) of the TPM-normalized, Z-scored counts
    of all genes on the loadings ``X`` needs, accumulated from the sparse counts ``C`` without making the Z-scored
    counts, which are dense.

    With the factor ``s_n`` that makes each cell's counts TPM (``T = diag(s) C``), and the mean ``mu_g`` and the
    standard deviation (plus ``eps``) ``sigma_g`` of each gene, the targets are ``Y = (T - 1 mu^T) / sigma``, and

        X^T Y = ((s X)^T C - (X^T 1) mu^T) / sigma    and    1^T Y = (s^T C - n mu^T) / sigma,

    exactly, where ``(s X)^T C`` and ``s^T C`` are sums over the stored counts only. Each batch's sums are centered
    (the ``mu`` terms subtracted) before they are added up, so that the subtraction cancels sums of a batch and not of
    all the cells, and the batches are added up with compensated summation, in ``dtype``: float64, or float32 on
    devices without float64 (MPS), where the sums are then about as accurate as those of the dense Z-scored counts in
    float32. The division by ``sigma`` is done once, at the end.

    Args:
        k: The number of programs.
        mean_g: The mean of each gene (in the order of the genes of the counts).
        sigma_g: The standard deviation of each gene, plus ``eps`` (in the same order).
        dtype: The precision of the sums.
    """

    def __init__(self, k: int, mean_g: torch.Tensor, sigma_g: torch.Tensor, dtype: torch.dtype) -> None:
        device = mean_g.device
        self.k = k
        self.mean_g = mean_g.to(dtype)
        self.sigma_g = sigma_g.to(dtype)
        self.dtype = dtype
        # the loadings with a column of ones appended, for the sums of the targets
        self._centered_sums_kg = _CompensatedSum((k + 1, len(mean_g)), device, dtype)  # (X 1)^T (T - mu)
        self._sums_k = _CompensatedSum((k + 1,), device, dtype)  # (X 1)^T 1
        self._XtX_kk = _CompensatedSum((k, k), device, dtype)
        self.n_obs = 0

    def update(self, loadings_nk: torch.Tensor, counts_ng: torch.Tensor, scale_n: torch.Tensor) -> None:
        """
        Add the sums of a batch.

        Args:
            loadings_nk: The loadings of the cells, dense.
            counts_ng: The counts of all the genes of the cells, a sparse CSR or COO tensor.
            scale_n: The factor of each cell that makes its counts TPM.
        """
        n_cells, n_genes = counts_ng.shape
        ones_n1 = torch.ones(n_cells, 1, device=loadings_nk.device, dtype=self.dtype)
        x1_nk = torch.cat([loadings_nk.to(self.dtype), ones_n1], dim=1)
        scaled_nk = x1_nk * scale_n.to(self.dtype).unsqueeze(1)
        # (s X1)^T C: each stored count adds its value times its cell's row of s X1 to its gene's row
        row, col, values = sparse_rows_cols_values(counts_ng)
        sums_gk = torch.zeros(n_genes, self.k + 1, device=loadings_nk.device, dtype=self.dtype)
        step = max(1, _MAX_SCATTER_ELEMENTS // (self.k + 1))
        for start in range(0, len(values), step):
            stop = start + step
            contributions = values[start:stop].to(self.dtype).unsqueeze(1) * scaled_nk[row[start:stop]]
            sums_gk.index_add_(0, col[start:stop].long(), contributions)
        x1_sums_k = x1_nk.sum(dim=0)
        self._centered_sums_kg.add(sums_gk.T - torch.outer(x1_sums_k, self.mean_g))
        self._sums_k.add(x1_sums_k)
        self._XtX_kk.add(x1_nk[:, : self.k].T @ x1_nk[:, : self.k])
        self.n_obs += n_cells

    def sums(self) -> dict[str, Any]:
        """The sums, as :meth:`~cellarium.ml.models.ols.StreamingOrdinaryLeastSquares.add_sums` takes them."""
        target_sums_kg = self._centered_sums_kg.total / self.sigma_g
        return {
            "XtX_gg": self._XtX_kk.total,
            "XtY_gk": target_sums_kg[: self.k],
            "Xsum_g": self._sums_k.total[: self.k],
            "Ysum_k": target_sums_kg[self.k],
            "n_obs": self.n_obs,
        }


def _shell_module(
    var_names_g: np.ndarray,
    factors_per_k: dict[int, torch.Tensor],
    cpu_transforms: Sequence[torch.nn.Module],
    transforms: Sequence[torch.nn.Module],
) -> CellariumModule:
    """
    A module that holds the factors of the replicate runs, for consensus and for inferring loadings. Its model is an
    online NMF with solver ``"fista"``, which does not store loadings, so it needs none of the (huge)
    ``loadings_{k}_rnk`` buffers. ``r=1`` is a placeholder: every ``D`` buffer is replaced right away.
    """
    k_values = sorted(factors_per_k)
    model = OnlineNonNegativeMatrixFactorization(
        var_names_g=list(var_names_g),
        k_values=k_values,
        r=1,
        solver="fista",
        init="uniform_random",
    )
    for k in k_values:
        # PyTorch routes setattr through _buffers when the name is a registered buffer, so this replaces the (1, k, g)
        # placeholder with the (r, k, g) factors
        setattr(model, f"D_{k}_rkg", factors_per_k[k])
    # is_initialized=True keeps configure_model() from calling reset_parameters(), which would overwrite the factors
    module = CellariumModule(
        cpu_transforms=list(cpu_transforms) or None,
        transforms=list(transforms) or None,
        model=model,
        is_initialized=True,
    )
    module.configure_model()
    return module


def _check_cell_fraction(fraction: float) -> None:
    if not 0 < fraction <= 1:
        raise ValueError(f"reconstruction_estimation_cell_fraction must be in (0, 1], got {fraction}.")


def _shard_sample(cdata: CellariumData, fraction: float, seed: int = 0) -> tuple[CellariumData, float]:
    """
    A random sample of about ``fraction`` of the cells of ``cdata``, for estimating a sum over all of its cells from a
    pass over fewer of them, and the factor that scales a sum over the sample to that estimate.

    The sample is whole shards (the cells of ``cdata`` that lie in one shard of the data they are read from), drawn
    uniformly without replacement, so that a pass over it reads only those shards: cells drawn one by one would be
    scattered over nearly every shard, and cost nearly a full pass. Cells that are in memory have no shards to read, and
    are drawn one by one. At least one shard is drawn, and with ``fraction=1`` (or if every shard is drawn) the sample
    is ``cdata`` itself.

    A sum ``Y`` over the ``N`` cells is estimated from the sum ``y`` over the ``n`` cells of the sample by the ratio
    estimator ``N / n * y`` (``N`` times the mean of the sampled cells). It is consistent, with a bias of order one over
    the number of shards drawn, and unlike the unbiased ``(shards / shards drawn) * y`` it does not become noisy when
    the shards hold very different numbers of cells, as the shards of a view can.
    """
    _check_cell_fraction(fraction)

    def n_drawn(total: int) -> int:
        return max(1, round(fraction * total))

    if fraction == 1:
        return cdata, 1.0
    rng = np.random.default_rng(seed)
    collection = cdata.datamodule.dadc
    if isinstance(unwrap_collection(collection), RamCollection):
        positions = np.sort(rng.choice(cdata.n_obs, size=n_drawn(cdata.n_obs), replace=False))
    else:
        # the limits of a collection are the ends of its shards, in its own positions (for a view, of the groups of its
        # cells that lie in one shard of the data it is a view of)
        ends = np.asarray(collection.limits, dtype=np.int64)
        starts = np.concatenate([[0], ends[:-1]])
        shards = np.sort(rng.choice(len(ends), size=n_drawn(len(ends)), replace=False))
        positions = np.concatenate([np.arange(starts[i], ends[i]) for i in shards])
    if len(positions) == cdata.n_obs:
        return cdata, 1.0
    return cdata[positions], cdata.n_obs / len(positions)


class NMFOutput:
    """
    A trained (consensus) NMF model bound to the cells :attr:`cdata`, for choosing the number of programs k and
    computing programs and loadings: it runs the consensus step (:meth:`compute_consensus_factors`), picks k
    (:meth:`default_k_selection_plot`, :meth:`maximal_stability_k_selection_plot`, :meth:`plot_clustermap`), and
    computes per-cell loadings (:meth:`compute_loadings`) and programs over all genes
    (:meth:`refit_consensus_factors_zscored_tpm_all_genes`). It holds the consensus that has been computed, so
    that these steps can build on each other.

    Instead of choosing a single k, the consensus programs of several k can be pooled and clustered, keeping the
    programs that persist across k (:meth:`plot_pooled_clustermap`, then :meth:`compute_pooled_consensus`). A pooled
    consensus has a name, which the methods that take a k also take in its place.

    It is returned by :func:`~cellarium.ml.api.tools.cnmf`. Models that were trained from the command line, perhaps in
    chunks, are combined with :meth:`from_checkpoints`, and :meth:`save` and :meth:`load` store and restore an
    :class:`NMFOutput` (without its data).

    The methods that make a pass over the cells (:meth:`calculate_reconstruction_error`, :meth:`compute_loadings` and
    :meth:`refit_consensus_factors_zscored_tpm_all_genes`) read :attr:`cdata`, or the ``cdata`` that is passed to them
    (for example a view of a few cells), and apply the transforms of the module to the cells just as in training.

    Args:
        nmf_module: A :class:`~cellarium.ml.core.CellariumModule` whose model is a trained
            :class:`~cellarium.ml.models.nmf.NonNegativeMatrixFactorization`, along with the transforms that preprocess
            the cells for it.
        cdata: The cells. The model's genes must be among the genes of the data.

    Attributes:
        nmf_module: The module.
        cdata: The cells.
    """

    def __init__(self, nmf_module: CellariumModule, cdata: CellariumData):
        nmf_module.configure_model()  # idempotent; makes the transforms and the model accessible
        if not _is_nmf_model(nmf_module.model):
            raise ValueError(
                "NMFOutput requires a module with a NonNegativeMatrixFactorization model, "
                f"got {type(nmf_module.model).__name__}."
            )
        missing = sorted(set(nmf_module.model.var_names_g) - set(cdata.var.index))
        if missing:
            raise ValueError(f"{len(missing)} genes of the model are not in the data, for example {missing[:5]}.")
        self.nmf_module = nmf_module
        self.cdata = cdata
        self._consensus: dict[int, dict[str, Any]] = {}
        self._rec_error: dict[int, float] | None = None
        self._pooled: dict[str, dict[str, Any]] = {}
        self._pooled_rec_error: dict[str, float] | None = None

    # ---- construction ----

    @classmethod
    def from_cdata(cls, cdata: CellariumData, key: str = "cnmf") -> "NMFOutput":
        """
        An :class:`NMFOutput` for the module trained by :func:`~cellarium.ml.api.tools.cnmf`, which is stored in
        ``cdata.trained_modules[key]``.
        """
        if key not in cdata.trained_modules:
            raise ValueError(
                f"No trained module '{key}' in cdata.trained_modules. Available: {list(cdata.trained_modules)}."
            )
        return cls(cdata.trained_modules[key].module, cdata)

    @classmethod
    def from_checkpoints(
        cls,
        checkpoint_paths: list[str],
        cdata: CellariumData,
        map_location: str | torch.device = "cpu",
    ) -> "NMFOutput":
        """
        Construct an :class:`NMFOutput` from a list of checkpoint files (for example, of runs from the command line),
        loading one checkpoint at a time to avoid holding all model weights in memory simultaneously.

        Two checkpoint splitting strategies are supported (and may be freely mixed):

        - **Split-by-k**: each checkpoint was trained on a disjoint set of k values.  The
          ``D_{k}_rkg`` tensors are placed directly into the combined model.
        - **Split-by-r**: each checkpoint was trained on the same k values but with a different
          (possibly smaller) number of replicates.  The ``D_{k}_rkg`` tensors are concatenated
          along the replicate dimension (dim 0).

        .. note::
            All checkpoints are assumed to have been trained with identical transforms and the
            same set of HVGs (``var_names_g``).  Only ``var_names_g`` is validated for
            consistency across checkpoints; transform agreement is not checked. The transforms of the first
            checkpoint are used.

        Args:
            checkpoint_paths: Ordered list of paths to ``.ckpt`` files produced by training a
                :class:`~cellarium.ml.models.nmf.NonNegativeMatrixFactorization` model.
            cdata: The cells to use for consensus and downstream analyses.
            map_location: Device onto which checkpoint tensors are loaded.  Defaults to
                ``"cpu"`` to keep peak memory low regardless of GPU availability.

        Returns:
            An :class:`NMFOutput` whose model carries the union of all ``D_{k}_rkg`` factor tensors from every
            checkpoint.
        """
        if not checkpoint_paths:
            raise ValueError("checkpoint_paths must not be empty")

        # Multiple checkpoints may contribute tensors for the same k (split-by-r scenario); they will be concatenated
        # along dim 0.
        d_tensors_per_k: dict[int, list[torch.Tensor]] = {}
        reference_var_names_g: np.ndarray | None = None
        cpu_transforms: list[torch.nn.Module] = []
        transforms: list[torch.nn.Module] = []

        for i, path in enumerate(tqdm(checkpoint_paths, desc="Loading checkpoints", unit="checkpoint")):
            module = CellariumModule.load_from_checkpoint(path, map_location=map_location, strict=False)
            model = module.model
            if not _is_nmf_model(model):
                raise ValueError(
                    f"Checkpoint {path!r} model must be NonNegativeMatrixFactorization, got {type(model).__name__}"
                )

            if reference_var_names_g is None:
                reference_var_names_g = model.var_names_g.copy()
                cpu_transforms = list(module.cpu_transforms)
                transforms = list(module.transforms)
            elif not np.array_equal(model.var_names_g, reference_var_names_g):
                raise ValueError(
                    f"var_names_g mismatch between checkpoint 0 and checkpoint {i} ({path!r}). "
                    "All checkpoints must have been trained on the same set of HVGs."
                )

            for k in model.k_values:
                d_tensors_per_k.setdefault(k, []).append(model.factors_dict[k].cpu().clone())  # (r_i, k, g)

            del module
            gc.collect()

        assert reference_var_names_g is not None
        factors_per_k = {k: torch.cat(tensors, dim=0) for k, tensors in d_tensors_per_k.items()}  # split-by-r
        shell = _shell_module(reference_var_names_g, factors_per_k, cpu_transforms, transforms)
        return cls(shell, cdata)

    # ---- state ----

    @property
    def model(self) -> Any:
        """The :class:`~cellarium.ml.models.nmf.NonNegativeMatrixFactorization` model."""
        return self.nmf_module.model

    @property
    def k_values(self) -> list[int]:
        """The values of k that the model was trained for."""
        return list(self.model.k_values)

    @property
    def consensus(self) -> dict[int, dict[str, Any]]:
        """
        The consensus of each k that :meth:`compute_consensus_factors` has computed, keyed by k. Each is a dictionary
        with the L1-normalized factors ``"consensus_D_kg"``, the ``"stability"`` (silhouette score), the statistics of
        each program (its silhouette, and the number of replicate runs that found it) and the parameters that produced
        it.
        """
        if len(self._consensus) > 0:
            return self._consensus
        raise RuntimeError("Compute a consensus using compute_consensus_factors() -- entails hyperparameter choices")

    @property
    def pooled_consensus(self) -> dict[str, dict[str, Any]]:
        """
        The pooled consensus that :meth:`compute_pooled_consensus` has computed, keyed by name. Each is a dictionary
        with the L1-normalized programs ``"consensus_D_kg"``, the tables ``"programs"`` (a row per program) and
        ``"members"`` (a row per consensus program pooled), and the parameters that produced it (see
        :meth:`compute_pooled_consensus`).
        """
        if len(self._pooled) > 0:
            return self._pooled
        raise RuntimeError("Compute a pooled consensus using compute_pooled_consensus()")

    @property
    def reconstruction_error(self) -> dict[int, float]:
        """
        The reconstruction error (summed over the cells) of each k with a consensus, from
        :meth:`calculate_reconstruction_error`: an estimate, if that read a fraction of the cells.
        """
        if self._rec_error is not None:
            return self._rec_error
        raise RuntimeError("Compute reconstruction error using calculate_reconstruction_error()")

    @property
    def pooled_reconstruction_error(self) -> dict[str, float]:
        """
        The reconstruction error (summed over the cells) of each pooled consensus, keyed by name, from
        :meth:`calculate_reconstruction_error`.
        """
        if self._pooled_rec_error is not None:
            return self._pooled_rec_error
        raise RuntimeError("Compute reconstruction error using calculate_reconstruction_error()")

    def __repr__(self) -> str:
        r = self.model.factors_dict[self.k_values[0]].shape[0]
        return (
            f"NMFOutput(k_values={self.k_values}, n_replicates={r}, n_obs={self.cdata.n_obs}, "
            f"consensus for k={sorted(self._consensus)}, pooled consensus={sorted(self._pooled)}, "
            f"reconstruction error {'computed' if self._rec_error is not None else 'not computed'})"
        )

    def _k_list(self, k_values: int | Sequence[int] | None) -> list[int]:
        ks = self.k_values if k_values is None else [k_values] if isinstance(k_values, int) else list(k_values)
        invalid = [k for k in ks if k not in self.k_values]
        if invalid:
            raise ValueError(f"Invalid k value for the trained model: {invalid}. Choose from {self.k_values}.")
        return ks

    def _require_consensus(self, k: int) -> None:
        if k not in self.consensus:
            raise KeyError(f"Missing consensus_factors key k={k}. Choose from {list(self.consensus.keys())}")

    def _consensus_of(self, key: int | str) -> dict[str, Any]:
        """
        The consensus of ``key``: of a value of k, or the pooled consensus of that name, which comes with a warning if
        the per-k consensus it pooled have been recomputed since.
        """
        if not isinstance(key, str):
            self._require_consensus(key)
            return self._consensus[key]
        if key not in self._pooled:
            raise KeyError(f"No pooled consensus named {key!r}. Choose from {sorted(self._pooled)}")
        entry = self._pooled[key]
        changed = [
            k
            for k in entry["k_values"]
            if k not in self._consensus
            or self._consensus[k]["density_threshold"] != entry["per_k_density_threshold"][k]
            or self._consensus[k]["local_neighborhood_size"] != entry["per_k_local_neighborhood_size"][k]
        ]
        if changed:
            warnings.warn(
                f"The per-k consensus of k={changed} has changed (or is gone) since the pooled consensus {key!r} was "
                "computed from it: the pooled programs are as they were then. Recompute it to pool the current ones.",
                stacklevel=3,
            )
        return entry

    @staticmethod
    def _label(key: int | str) -> str:
        return f"{key!r}" if isinstance(key, str) else f"k={key}"

    # ---- consensus ----

    def compute_consensus_factors(
        self,
        k_values: int | Sequence[int] | None = None,
        density_threshold: float = _KOTLIAR_DENSITY_THRESHOLD,
        local_neighborhood_size: float = _KOTLIAR_LOCAL_NEIGHBORHOOD_SIZE,
    ) -> None:
        """
        Run the "consensus" step of consensus NMF by filtering outliers and clustering replicates,
        taking the median program in each cluster. The consensus is added to :attr:`consensus`, replacing that of the
        same k, and the reconstruction error is forgotten, as it needs updating.

        Args:
            k_values: The k values to compute the consensus of, by default all of them.
            density_threshold: The density threshold to use for filtering. Kotliar default is 0.5
            local_neighborhood_size: The fraction of replicate runs that are considered neighbors. Kotliar default is
                0.3

        Raises:
            ValueError: If a parameter is out of range, or the parameters leave too few replicate factors to cluster
                (see :meth:`plot_density_histograms`).
        """
        ks = self._k_list(k_values)
        for k in tqdm(ks, desc="Computing consensus", unit="k", disable=len(ks) < 2):
            try:
                self._consensus[k] = cc.consensus_factors(
                    self.model.factors_dict[k], density_threshold, local_neighborhood_size
                )
            except ValueError as error:
                raise ValueError(f"k={k}: {error}") from error
        self._rec_error = None

    def plot_density_histograms(
        self,
        k_values: int | Sequence[int] | None = None,
        local_neighborhood_size: float = _KOTLIAR_LOCAL_NEIGHBORHOOD_SIZE,
    ) -> None:
        """
        Plot a histogram of the local neighborhood distances for each k, for choosing the density threshold.

        Args:
            k_values: The k values to plot. If None, use all available k values.
            local_neighborhood_size: The fraction of replicate runs that are considered neighbors.
        """
        for k in self._k_list(k_values):
            mean_neighbor_distance_m, n_neighbors = cc.neighbor_distances_for_plot(
                self.model.factors_dict[k], local_neighborhood_size
            )
            plots.plot_density_histogram(mean_neighbor_distance_m, n_neighbors, k)

    def plot_clustermap(
        self,
        k: int | Sequence[int] | None,
        density_threshold: float | None = None,
        local_neighborhood_size: float | None = None,
    ) -> None:
        """
        Make a clustermap plot of replicate factors to see how they cluster, and the histogram of the local
        neighborhood distances with the density threshold.

        Args:
            k: The number of components for NMF, or ``None`` for all of them.
            density_threshold: The density threshold for filtering factors. If None, it will use
                the cached consensus for k. If a value is provided that differs from it, the
                consensus is recomputed with that density_threshold before plotting, and cached.
            local_neighborhood_size: With a new ``density_threshold``, the local neighborhood size to compute the
                consensus with, by default that of the cached consensus (or else 0.3).
        """
        for k_val in self._k_list(k):
            cached = self._consensus.get(k_val)
            if density_threshold is not None and (cached is None or cached["density_threshold"] != density_threshold):
                size = local_neighborhood_size
                if size is None:
                    size = _KOTLIAR_LOCAL_NEIGHBORHOOD_SIZE if cached is None else cached["local_neighborhood_size"]
                self.compute_consensus_factors([k_val], density_threshold, size)
            self._require_consensus(k_val)
            result = self._consensus[k_val]
            if result["all_neighbor_distances"] is None:
                raise ValueError(f"k={k_val} has a single replicate, so there is nothing to cluster.")

            # the (quadratic in r * k) matrix of distances is not kept: it is recomputed here
            D_rkg = self.model.factors_dict[k_val]
            filtered_distance_matrix_ff = cc.filtered_distance_matrix(
                D_rkg, result["density_threshold"], result["local_neighborhood_size"]
            )
            plots.plot_clustermap(filtered_distance_matrix_ff, k_val)
            mean_neighbor_distance_m = result["all_neighbor_distances"].mean(dim=1)
            plots.plot_density_histogram(
                mean_neighbor_distance_m, result["n_neighbors"], k_val, density_threshold=result["density_threshold"]
            )

    # ---- pooled consensus across k ----

    def _pooled_programs(self, k_values: Sequence[int] | None, metric: cc.PooledMetric) -> cc.PooledPrograms:
        """The consensus programs of ``k_values`` (by default all k), pooled and clustered."""
        ks = self._k_list(k_values)
        missing = [k for k in ks if k not in self._consensus]
        if missing:
            raise ValueError(
                f"No consensus for k={missing}: compute it first (compute_consensus_factors() or "
                "maximal_stability_k_selection()), as its density threshold is a choice."
            )
        return cc.pool_programs({k: self._consensus[k] for k in ks}, metric)

    def plot_pooled_clustermap(
        self,
        k_values: Sequence[int] | None = None,
        cutoff: float | None = None,
        n_programs: int | None = None,
        min_persistence: float = 0.2,
        min_support: float = 0.5,
        metric: cc.PooledMetric = "cosine",
    ) -> None:
        """
        Plot the consensus programs of several k pooled together, for choosing the cut of
        :meth:`compute_pooled_consensus` (this stores nothing). The consensus of each k must have been computed: its
        programs are pooled as they are, with the density threshold that was chosen for that k.

        The plots are

        - a clustermap of the distances between the pooled programs, ordered by their complete-linkage dendrogram, with
          a color bar of the k of each program (and, with a cut, one of the pooled program that each goes to, in gray
          if its cluster is not kept).
        - the number of clusters whose persistence is at least each of several levels, as a function of the cutoff: a
          plateau marks a cutoff at which the persistent clusters are robust.
        - with a cut, the occupancy of each kept cluster across k: whether it has a member at each k, with enough
          support, or more than one (a split).

        The persistence of a cluster is the fraction of the values of k at which it has a member whose support (the
        fraction of the replicate runs of its k that found it) is at least ``min_support``.

        Args:
            k_values: The values of k to pool, by default all of them.
            cutoff: Optionally, a distance at which to cut the dendrogram: every two programs of a cluster are then at
                most ``cutoff`` apart. Not with ``n_programs``.
            n_programs: Optionally, the number of clusters to cut the dendrogram into (before the persistence filter).
                Not with ``cutoff``.
            min_persistence: The least persistence of a kept cluster.
            min_support: The least support of a program that counts toward persistence.
            metric: The distance between programs, ``"cosine"`` (as in the per-k consensus) or ``"hellinger"`` (see
                :meth:`compute_pooled_consensus`).
        """
        if cutoff is not None and n_programs is not None:
            raise ValueError("Give at most one of cutoff and n_programs.")
        pooled = self._pooled_programs(k_values, metric)
        if pooled.n_programs > 3000:
            warnings.warn(
                f"The clustermap of {pooled.n_programs} programs is slow to draw: pool fewer k to speed it up.",
                stacklevel=2,
            )
        result: dict[str, Any] | None = None
        line: float | None = None  # the cut, as a distance
        if cutoff is not None or n_programs is not None:
            result = cc.pooled_consensus(pooled, cutoff, n_programs, min_persistence, min_support)
            line = result["effective_cutoff"] if cutoff is None else cutoff
        plots.plot_pooled_clustermap(
            squareform(pooled.distances),
            pooled.linkage,
            pooled.source_k_p,
            metric,
            program_p=None if result is None else result["members"]["program"].to_numpy(),
            cutoff=line,
        )
        levels = sorted({*cc.DEFAULT_PERSISTENCE_LEVELS, min_persistence} - {0.0})
        cutoffs, counts = cc.cluster_counts_by_cutoff(pooled, levels, min_support)
        plots.plot_pooled_cluster_counts(cutoffs, counts, levels, metric, cutoff=line)
        if result is not None:
            labels_p = result["members"]["cluster"].to_numpy()
            programs = result["programs"]
            category_ck = cc.occupancy(pooled, labels_p, programs["cluster"].tolist(), min_support)
            plots.plot_pooled_occupancy(category_ck, pooled.k_values, programs["persistence"].to_numpy(), min_support)

    def compute_pooled_consensus(
        self,
        k_values: Sequence[int] | None = None,
        cutoff: float | None = None,
        n_programs: int | None = None,
        min_persistence: float = 0.2,
        min_support: float = 0.5,
        representative: cc.Representative = "most_stable",
        metric: cc.PooledMetric = "cosine",
        name: str | None = None,
    ) -> str:
        """
        Pool the consensus programs of several k, cluster them, and keep the clusters that persist across k, each
        represented by one of its programs: a set of programs that does not commit to a single k. See
        :meth:`plot_pooled_clustermap` for choosing the cut. The result is stored in :attr:`pooled_consensus` under
        ``name``, replacing any there, and the methods that take a k (:meth:`compute_loadings`,
        :meth:`refit_consensus_factors_zscored_tpm_all_genes`) take the name in its place. The reconstruction errors of
        the pooled consensus are forgotten, as they need updating.

        The consensus of each k must have been computed: its programs are pooled as they are (with the density
        threshold chosen for that k, which is recorded). They are clustered hierarchically with complete linkage, and
        the dendrogram is cut at ``cutoff`` or into ``n_programs`` clusters (exactly one of them is given). A cluster
        is kept if its persistence, the fraction of the values of k at which it has a member whose support (the
        fraction of the replicate runs of its k that found it) is at least ``min_support``, is at least
        ``min_persistence``. The programs are ordered by persistence.

        Each kept cluster is represented by one of its members, among those with support of at least ``min_support``
        (all of them, with a warning, if none has):

        - ``"most_stable"``: the one whose replicate factors cluster most tightly (the highest silhouette in its
          per-k consensus), so the program at the k where it is best determined.
        - ``"medoid"``: the one with the least total distance to the others, its most typical version.
        - ``"max_k"``: the one of the highest k, its most specific version.

        A warning names the pairs of programs that are closer than the effective cutoff (the largest distance within a
        cluster), which may be partly redundant in the non-negative least squares of the loadings: see the columns
        ``nearest_distance`` and ``explained_by_others`` of the ``"programs"`` table.

        Args:
            k_values: The values of k to pool, by default all of them.
            cutoff: The distance at which to cut the dendrogram: every two programs of a cluster are then at most
                ``cutoff`` apart.
            n_programs: The number of clusters to cut the dendrogram into, before the persistence filter.
            min_persistence: The least persistence of a kept cluster, in [0, 1].
            min_support: The least support of a program that counts toward persistence and can represent its cluster,
                in [0, 1].
            representative: How to choose the program that represents a cluster, in ["most_stable", "medoid",
                "max_k"].
            metric: The distance between two (L1-normalized) programs: ``"cosine"``, the Euclidean distance between the
                L2-normalized programs, as in the per-k consensus, in [0, sqrt(2)]; or ``"hellinger"``, the Hellinger
                distance between the programs as distributions over the genes, in [0, 1], which is less sensitive to how
                concentrated a program is on its top genes (which changes with k).
            name: The name to store the result under, by default ``"pooled_k{min}-{max}"`` from the values of k.

        Returns:
            The name.

        Raises:
            ValueError: If the consensus of a k is missing, a parameter is out of range, or no cluster is persistent
                enough.
        """
        pooled = self._pooled_programs(k_values, metric)
        result = cc.pooled_consensus(pooled, cutoff, n_programs, min_persistence, min_support, representative)
        if name is None:
            name = f"pooled_k{pooled.k_values[0]}-{pooled.k_values[-1]}"
        self._pooled[name] = result
        self._pooled_rec_error = None
        return name

    # ---- passes over the cells ----

    def _cells(self, cdata: CellariumData | None) -> CellariumData:
        return self.cdata if cdata is None else cdata

    @release_memory_after
    def calculate_reconstruction_error(
        self,
        cdata: CellariumData | None = None,
        accelerator: Accelerator = "auto",
        reconstruction_estimation_cell_fraction: float = 1.0,
        batch_size: int = _PASS_BATCH_SIZE,
    ) -> dict[int | str, float]:
        """
        Calculate the reconstruction error (summed over the cells) of the consensus of each k, and of each pooled
        consensus, in a pass over the cells or, to save time, an estimate of it from a pass over a random fraction of
        them. The errors are stored in :attr:`reconstruction_error` and :attr:`pooled_reconstruction_error`.

        Args:
            cdata: The cells to read, by default :attr:`cdata`.
            accelerator: The accelerator for the pass, in ["cpu", "mps", "cuda", "auto"].
            reconstruction_estimation_cell_fraction: The fraction of the cells to read, in (0, 1]. With 1 (the default)
                every cell is read and the error is exact. With less, the pass reads a random sample of whole shards of
                the data (about this fraction of them, and the same ones on every call, so that the errors of
                different calls compare the same cells), and so takes about this fraction of the time; the error of
                all the cells is estimated as their number times the mean error of the cells of the sample. Every k is
                estimated from the same cells, so the noise of the sample largely cancels in the comparison of the k:
                for choosing k, a few percent of a large dataset (``0.05`` of 100M cells is ~5M cells) is plenty.
            batch_size: The number of cells per batch of the pass. Large batches make the pass much faster (on a GPU),
                as the loadings of every k are solved for, batch by batch.

        Returns:
            The reconstruction error of each k that has a consensus, and of each pooled consensus (by name).
        """
        consensus: dict[int | str, dict[str, Any]] = {
            key: entry for entries in (self._consensus, self._pooled) for key, entry in entries.items()
        }
        if not consensus:
            self.consensus  # raises, saying how to compute one
        cells, scale = _shard_sample(self._cells(cdata), reconstruction_estimation_cell_fraction)
        rec_error = {key: 0.0 for key in consensus}
        for batch in cells.predict_batches(
            self.nmf_module, device=resolve_device(accelerator), batch_size=batch_size, desc="Reconstruction error"
        ):
            errors_keyed = self.model.reconstruction_error(
                x_ng=batch["x_ng"], var_names_g=batch["var_names_g"], consensus_factors=consensus
            )
            for key, error in errors_keyed.items():
                rec_error[key] += error

        rec_error = {key: error * scale for key, error in rec_error.items()}
        self._rec_error = {k: error for k, error in rec_error.items() if not isinstance(k, str)}
        self._pooled_rec_error = {name: error for name, error in rec_error.items() if isinstance(name, str)}
        return rec_error

    @release_memory_after
    @torch.no_grad()
    def compute_loadings(
        self,
        k: int | str,
        key_added: str = "X_cnmf_{key}",
        cdata: CellariumData | None = None,
        normalize: bool = True,
        accelerator: Accelerator = "auto",
        batch_size: int = _PASS_BATCH_SIZE,
    ) -> None:
        """
        Compute the per-cell loadings of the consensus programs of ``k`` (or of the pooled consensus of that name), in a
        pass over the cells, and store them as ``cdata.obsm[key_added]``, an array of shape ``(n_obs, n_programs)`` in
        the order of the cells.

        The array is a read-only memory-mapped file in the temporary directory, which is deleted when the array is no
        longer used. A view of ``cdata`` copies the rows of its cells into memory if they fit in ``cdata.max_gb``, and
        otherwise reads them from the file as needed. If the pass is interrupted, nothing is stored.

        Args:
            k: The number of consensus NMF factors, whose consensus must have been computed, or the name of a pooled
                consensus.
            key_added: The key in ``obsm`` to store the loadings under, replacing any entry there. ``{key}`` (or
                ``{k}``) is replaced by ``k``.
            cdata: The cells to compute loadings for, by default :attr:`cdata`. It is where they are stored.
            normalize: Whether to normalize the loadings of each cell to sum to 1.
            accelerator: The accelerator for the pass, in ["cpu", "mps", "cuda", "auto"].
            batch_size: The number of cells per batch of the pass. Large batches make the pass much faster (on a GPU).
        """
        entry = self._consensus_of(k)
        cdata = self._cells(cdata)
        consensus = {k: entry}
        n_programs = entry["consensus_D_kg"].shape[0]
        with ObsmWriter(cdata.n_obs, n_programs) as writer:
            for batch in cdata.predict_batches(
                self.nmf_module,
                device=resolve_device(accelerator),
                batch_size=batch_size,
                desc=f"Loadings for {self._label(k)}",
            ):
                alpha_nk = self.model.infer_loadings(
                    x_ng=batch["x_ng"],
                    var_names_g=batch["var_names_g"],
                    obs_names_n=batch.get("obs_names_n", None),
                    consensus_factors=consensus,
                    k=k,
                    normalize=normalize,
                )
                writer.write(batch["row_indices_n"].numpy(), alpha_nk.cpu().numpy())
        cdata.obsm[key_added.format(key=k, k=k)] = writer.result

    @release_memory_after
    @torch.no_grad()
    def refit_consensus_factors_zscored_tpm_all_genes(
        self,
        k: int | str,
        normalize_loadings: bool = False,
        mean_g: torch.Tensor | None = None,
        std_g: torch.Tensor | None = None,
        var_names_g: np.ndarray | None = None,
        cdata: CellariumData | None = None,
        accelerator: Accelerator = "auto",
        batch_size: int = _REFIT_BATCH_SIZE,
    ) -> dict[str, torch.Tensor | np.ndarray]:
        """
        Refit the consensus factors using all genes, after TPM normalization, and Z-scoring, in a pass over the cells.

        For each cell, the loadings of the consensus programs are inferred as in :meth:`compute_loadings` (from the
        genes and the preprocessing of the model), and then the TPM-normalized, Z-scored expression of all genes is
        regressed on them by ordinary least squares, without an intercept (as in cNMF). The Z-scored expression of all
        genes is dense, so it is never made: the sums that the regression needs are computed exactly from the sparse
        counts, since the TPM normalization and the Z-scoring are affine. The sums are in float64 (float32 on MPS, with
        compensated summation).

        Args:
            k: The number of factors whose consensus to refit, or the name of a pooled consensus.
            normalize_loadings: Whether to normalize the inferred loadings. False for Kotliar default.
            mean_g: The mean expression of each gene for Z-scoring.
                NOTE: should be TPM normalized stats. By default (if none of ``mean_g``, ``std_g`` and ``var_names_g``
                is given) they are computed over the cells in a pass, which is reused by later calls.
            std_g: The standard deviation of each gene for Z-scoring.
            var_names_g: The names of the genes for Z-scoring.
            cdata: The cells to read, by default :attr:`cdata`.
            accelerator: The accelerator for the pass, in ["cpu", "mps", "cuda", "auto"].
            batch_size: The number of cells per batch of the pass. Large batches make the pass faster (on a GPU), but
                each batch also holds the counts of all the genes of its cells, in the memory of the dataloader workers
                (which hold several batches each) and of the device.

        Returns:
            A dictionary with the refitted factors ``"factors_kg"`` and the gene names ``"var_names_g"``.
        """
        entry = self._consensus_of(k)
        consensus = {k: entry}
        n_programs = entry["consensus_D_kg"].shape[0]
        cdata = self._cells(cdata)
        device = resolve_device(accelerator)
        given = [mean_g is not None, std_g is not None, var_names_g is not None]
        if not any(given):
            tpm_stats = fit_or_reuse(cdata, TPM, accelerator).module.model
            mean_g, std_g, var_names_g = tpm_stats.mean_g, tpm_stats.std_g, tpm_stats.var_names_g
        elif not all(given):
            raise ValueError("mean_g, std_g, and var_names_g must all be provided for Z-scoring")
        assert mean_g is not None and std_g is not None and var_names_g is not None

        # Both views of a cell come from its counts: the model's (its preprocessing, which may be anything for a model
        # from the command line, applied as when its loadings are computed) and, to regress on, the counts of all the
        # genes as they were read, which the dataloader workers keep
        dtype = _solve_dtype(device)
        tpm_eps = NormalizeTotal(target_count=_TPM_TARGET_COUNT).eps
        sums: _ZScoredRegressionSums | None = None
        counts_var_names_g: np.ndarray | None = None
        batches = cdata.predict_batches(
            self.nmf_module, device=device, batch_size=batch_size, desc=f"Refitting {self._label(k)}", keep_counts=True
        )
        for batch in batches:
            loadings_nk = self.model.infer_loadings(
                x_ng=batch["x_ng"],
                var_names_g=batch["var_names_g"],
                consensus_factors=consensus,
                k=k,
                normalize=normalize_loadings,
            )
            counts_ng = batch["counts_ng"]
            if sums is None:
                counts_var_names_g = np.asarray(batch["counts_var_names_g"])
                position_g = pd.Index(np.asarray(var_names_g)).get_indexer(counts_var_names_g)
                if (position_g < 0).any():
                    missing = counts_var_names_g[position_g < 0]
                    raise ValueError(
                        f"{len(missing)} genes of the data have no Z-scoring statistics, for example {missing[:5]}."
                    )
                position = torch.as_tensor(position_g)
                sums = _ZScoredRegressionSums(
                    n_programs,
                    mean_g=torch.as_tensor(mean_g)[position].to(device),
                    sigma_g=torch.as_tensor(std_g)[position].to(device, dtype) + _ZSCORE_EPS,
                    dtype=dtype,
                )
            # the TPM normalization of NormalizeTotal: by the cell's total, from the data if it has them, else of the
            # counts of all the genes
            total_n = batch.get("total_mrna_umis_n")
            if total_n is None:
                row, _, values = sparse_rows_cols_values(counts_ng)
                total_n = torch.zeros(counts_ng.shape[0], device=device, dtype=dtype)
                total_n.index_add_(0, row, values.to(dtype))
            scale_n = _TPM_TARGET_COUNT / (total_n.reshape(-1).to(dtype) + tpm_eps)
            sums.update(loadings_nk, counts_ng, scale_n)

        assert sums is not None and counts_var_names_g is not None, "predict_batches yielded no batches"
        ols_solver = StreamingOrdinaryLeastSquares(
            var_names_g=np.arange(n_programs).astype(str),
            n_targets=len(counts_var_names_g),
            univariate=False,
            ridge_penalty=0.0,
        ).to(device=device, dtype=dtype)
        ols_solver.add_sums(**sums.sums())
        factors_kg = ols_solver.solve()
        assert isinstance(factors_kg, torch.Tensor)
        return {"factors_kg": factors_kg.float().cpu(), "var_names_g": counts_var_names_g}

    # ---- choosing k ----

    def default_k_selection(
        self,
        cdata: CellariumData | None = None,
        accelerator: Accelerator = "auto",
        reconstruction_estimation_cell_fraction: float = 1.0,
        batch_size: int = _PASS_BATCH_SIZE,
    ) -> None:
        """
        Compute the stability and reconstruction error as a function of k, using the Kotliar default hyperparameters
        to run consensus (a density threshold of 0.5 and a local neighborhood size of 0.3). This computes the
        consensus of every k, and so replaces those that were computed before, and then makes a pass over the cells
        (or a fraction of them).

        Args:
            cdata: The cells to read for the reconstruction error, by default :attr:`cdata`.
            accelerator: The accelerator for the pass, in ["cpu", "mps", "cuda", "auto"].
            reconstruction_estimation_cell_fraction: The fraction of the cells to estimate the reconstruction error
                from (see :meth:`calculate_reconstruction_error`), by default all of them.
            batch_size: The number of cells per batch of the pass (see :meth:`calculate_reconstruction_error`).
        """
        _check_cell_fraction(reconstruction_estimation_cell_fraction)
        self.compute_consensus_factors(
            k_values=None,
            density_threshold=_KOTLIAR_DENSITY_THRESHOLD,
            local_neighborhood_size=_KOTLIAR_LOCAL_NEIGHBORHOOD_SIZE,
        )
        self.calculate_reconstruction_error(cdata, accelerator, reconstruction_estimation_cell_fraction, batch_size)

    def default_k_selection_plot(
        self,
        cdata: CellariumData | None = None,
        accelerator: Accelerator = "auto",
        reconstruction_estimation_cell_fraction: float = 1.0,
        batch_size: int = _PASS_BATCH_SIZE,
    ) -> None:
        """
        Make a k-selection plot with stability and reconstruction error curves as a function of k.
        This uses the Kotliar default hyperparameters to run consensus (see :meth:`default_k_selection`, which has the
        arguments).
        """
        self.default_k_selection(cdata, accelerator, reconstruction_estimation_cell_fraction, batch_size)
        self.k_selection_plot()

    def maximal_stability_k_selection(
        self,
        fast_or_exhaustive: Literal["fast", "exhaustive"] = "fast",
        density_threshold_limits: tuple[float, float] = (0.05, 0.3),
        local_neighborhood_size: float = _KOTLIAR_LOCAL_NEIGHBORHOOD_SIZE,
        max_tolerable_fraction_eliminated: float = 0.3,
        cdata: CellariumData | None = None,
        accelerator: Accelerator = "auto",
        reconstruction_estimation_cell_fraction: float = 1.0,
        batch_size: int = _PASS_BATCH_SIZE,
    ) -> None:
        """
        Compute the stability and reconstruction error as a function of k. This uses the Kotliar default
        hyperparameter for local_neighborhood_size, but then makes the determination of density_threshold into an
        optimization problem, which it solves separately for each k. Arguably, this is an even better way to
        ultimately choose k. The consensus of every k is replaced, and then there is a pass over the cells (or a
        fraction of them).

        Args:
            fast_or_exhaustive: Whether to use fast or exhaustive search for density thresholds.
            density_threshold_limits: The lower and upper bounds for the density threshold search.
            local_neighborhood_size: Determines the number of neighboring runs to average distances over.
            max_tolerable_fraction_eliminated: Do not consider a density_threshold which eliminates more than
                this fraction of NMF runs.
            cdata: The cells to read for the reconstruction error, by default :attr:`cdata`.
            accelerator: The accelerator for the pass, in ["cpu", "mps", "cuda", "auto"].
            reconstruction_estimation_cell_fraction: The fraction of the cells to estimate the reconstruction error
                from (see :meth:`calculate_reconstruction_error`), by default all of them.
            batch_size: The number of cells per batch of the pass (see :meth:`calculate_reconstruction_error`).
        """
        _check_cell_fraction(reconstruction_estimation_cell_fraction)
        for k in tqdm(self.k_values, desc="Searching for best density thresholds", unit="k"):
            try:
                self._consensus[k] = cc.maximal_stability_consensus(
                    self.model.factors_dict[k],
                    local_neighborhood_size=local_neighborhood_size,
                    density_threshold_limits=density_threshold_limits,
                    max_tolerable_fraction_eliminated=max_tolerable_fraction_eliminated,
                    search=fast_or_exhaustive,
                )
            except ValueError as error:
                raise ValueError(f"k={k}: {error}") from error
        self._rec_error = None
        self.calculate_reconstruction_error(cdata, accelerator, reconstruction_estimation_cell_fraction, batch_size)

    def maximal_stability_k_selection_plot(
        self,
        fast_or_exhaustive: Literal["fast", "exhaustive"] = "fast",
        density_threshold_limits: tuple[float, float] = (0.05, 0.3),
        local_neighborhood_size: float = _KOTLIAR_LOCAL_NEIGHBORHOOD_SIZE,
        max_tolerable_fraction_eliminated: float = 0.3,
        cdata: CellariumData | None = None,
        accelerator: Accelerator = "auto",
        reconstruction_estimation_cell_fraction: float = 1.0,
        batch_size: int = _PASS_BATCH_SIZE,
    ) -> None:
        """
        Make a k-selection plot with stability and reconstruction error curves as a function of k, with the density
        threshold of each k chosen to maximize its stability (see :meth:`maximal_stability_k_selection`, which has the
        arguments).
        """
        self.maximal_stability_k_selection(
            fast_or_exhaustive=fast_or_exhaustive,
            density_threshold_limits=density_threshold_limits,
            local_neighborhood_size=local_neighborhood_size,
            max_tolerable_fraction_eliminated=max_tolerable_fraction_eliminated,
            cdata=cdata,
            accelerator=accelerator,
            reconstruction_estimation_cell_fraction=reconstruction_estimation_cell_fraction,
            batch_size=batch_size,
        )
        self.k_selection_plot()

    def k_selection_plot(self) -> None:
        """
        Make the k-selection plot with stability and reconstruction error curves as a function of k, for the k that have
        both a consensus and a reconstruction error. The reconstruction error of each pooled consensus that has one is
        drawn as a star at its number of programs, for comparison with the consensus of a single k.
        """
        consensus, rec_error = self.consensus, self.reconstruction_error
        ks = sorted(set(consensus) & set(rec_error))
        if not ks:
            raise RuntimeError("No k has both a consensus and a reconstruction error.")
        pooled_rec_error = self._pooled_rec_error or {}
        plots.plot_k_selection(
            stability={k: consensus[k]["stability"] for k in ks},
            reconstruction_error={k: rec_error[k] for k in ks},
            pooled={
                name: (self._pooled[name]["consensus_D_kg"].shape[0], error)
                for name, error in pooled_rec_error.items()
                if name in self._pooled
            },
        )

    # ---- save and load ----

    def save(self, path: str) -> None:
        """
        Save the factors of the replicate runs, the transforms, the consensus (per k and pooled) and the reconstruction
        errors (but not :attr:`cdata`) to ``path``, for :meth:`load`.
        """
        torch.save(
            {
                "format_version": _FORMAT_VERSION,
                "var_names_g": self.model.var_names_g,
                "factors": {k: v.detach().cpu() for k, v in self.model.factors_dict.items()},
                "cpu_transforms": list(self.nmf_module.cpu_transforms),
                "transforms": list(self.nmf_module.transforms),
                "consensus": self._consensus,
                "rec_error": self._rec_error,
                "pooled": self._pooled,
                "pooled_rec_error": self._pooled_rec_error,
            },
            path,
        )

    @classmethod
    def load(cls, path: str, cdata: CellariumData) -> "NMFOutput":
        """
        Load an :class:`NMFOutput` saved with :meth:`save`, bound to the cells ``cdata``. The per-program statistics
        of a consensus saved before they existed are recomputed (the consensus itself is deterministic, so it is
        unchanged).

        .. warning::
            The file holds pickled transforms, so load only files that you trust.
        """
        state = torch.load(path, map_location="cpu", weights_only=False)
        if state.get("format_version") not in _READABLE_FORMAT_VERSIONS:
            raise ValueError(
                f"{path!r} has format version {state.get('format_version')}, but this version reads "
                f"{list(_READABLE_FORMAT_VERSIONS)}."
            )
        shell = _shell_module(state["var_names_g"], state["factors"], state["cpu_transforms"], state["transforms"])
        output = cls(shell, cdata)
        output._consensus = state["consensus"]
        output._rec_error = state["rec_error"]
        output._pooled = state.get("pooled", {})
        output._pooled_rec_error = state.get("pooled_rec_error")
        for k, result in output._consensus.items():
            if not cc.has_program_statistics(result):
                recomputed = cc.consensus_factors(
                    output.model.factors_dict[k], result["density_threshold"], result["local_neighborhood_size"]
                )
                result.update({key: recomputed[key] for key in cc.PROGRAM_STATISTICS_KEYS})
        return output


_CHECKPOINT_NAME = "NMF.ckpt"


def _cnmf_spec(
    cdata: CellariumData,
    k_values: int | Sequence[int],
    n_replicates: int,
    latent_dim: int,
    max_epochs: int,
    learning_rate: float,
    amortized_kwargs: dict | None,
    accelerator: Accelerator,
) -> tuple[TrainingSpec, dict[str, Any]]:
    """
    The module that :func:`cnmf` trains, and the record of its configuration. The statistics of the raw counts are
    computed in a pass over the data, unless they have been already.
    """
    ks = [k_values] if isinstance(k_values, int) else list(k_values)
    if not ks or any(not isinstance(k, (int, np.integer)) or k < 1 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError(f"k_values must be distinct positive integers, got {k_values}.")
    ks = sorted(int(k) for k in ks)

    # the statistics of the raw counts, for dividing each gene by its standard deviation
    recipe = RAW_COUNTS
    onepass = fit_or_reuse(cdata, recipe, accelerator)
    cpu_transforms: list[Component] = []
    if cdata.hvg is None:
        warnings.warn("cdata.hvg is not set, so cNMF uses all genes. See highly_variable_genes().", stacklevel=3)
        var_names_g = cdata.datamodule.var_names_g
        if cdata.has_non_gene_features:  # all the gene features
            var_names_g = np.asarray(cdata.gene_feature_names)
            cpu_transforms.append(Component(Filter, {"filter_list": var_names_g.tolist(), "ordering": True}))
    else:
        cpu_transforms.append(Component(Filter, {"filter_list": HighlyVariableGeneNames(), "ordering": True}))
        var_names_g = HighlyVariableGeneNames().resolve(cdata)

    datamodule = cdata.datamodule
    spec = TrainingSpec(
        subcommand="amortized_nmf",
        cpu_transforms=cpu_transforms,
        transforms=[
            Component(Densify),
            # the statistics are those of all genes: DivideByScale picks the genes it is given
            Component(
                DivideByScale,
                {
                    "scale_g": ModuleValue.of(cdata, onepass, "model.std_g"),
                    "var_names_g": ModuleValue.of(cdata, onepass, "model.var_names_g"),
                    "eps": 1e-4,
                },
            ),
        ],
        model=Component(
            AmortizedOnlineNonNegativeMatrixFactorization,
            {"k_values": ks, "r": n_replicates, "latent_dim": latent_dim, **(amortized_kwargs or {})},
        ),
        linked_init_args={
            "var_names_g": var_names_g,
            "total_n_cells": datamodule.n_train,
            "batch_size": datamodule.batch_size,
        },
        # the encoder, whose loadings warm-start the solver of each minibatch, is trained by gradient descent
        optim_fn=torch.optim.Adam,
        optim_kwargs={"lr": learning_rate},
        max_epochs=max_epochs,
        checkpoint_name=_CHECKPOINT_NAME,
        after_training=(
            "from cellarium.ml.api import NMFOutput\noutput = NMFOutput.from_checkpoints([{checkpoint!r}], cdata)"
        ),
    )
    config = {
        "k_values": ks,
        "n_replicates": n_replicates,
        "latent_dim": latent_dim,
        "max_epochs": max_epochs,
        "learning_rate": learning_rate,
        "std_statistics": recipe.fingerprint(),
    }
    return spec, config


def cnmf_cli_config(
    cdata: CellariumData,
    k_values: int | Sequence[int],
    n_replicates: int = 100,
    latent_dim: int = 256,
    max_epochs: int = 20,
    learning_rate: float = 1e-3,
    amortized_kwargs: dict | None = None,
    accelerator: Accelerator = "auto",
    *,
    output_dir: str,
    overwrite: bool = False,
) -> CLIConfig:
    """
    Instead of training as :func:`cnmf` does (with the same arguments), write the run directory ``output_dir`` with a
    config for training the same model from the command line, for a long run (for example in tmux), and print the
    command that trains it. Called as ``cnmf.cli_config(...)``.

    What the model takes from the data is computed here as :func:`cnmf` computes it (the standard deviations of the
    genes, in a pass over the data unless an earlier call has computed them), and ``cdata`` is then saved (see
    :meth:`CellariumData.save`) in ``output_dir/session``, from which the config reads those values and the highly
    variable genes. The config is checked as the command checks it (which reads one cell of the data). When the
    command is done, the trained model is ``output_dir/NMF.ckpt``, for :meth:`NMFOutput.from_checkpoints`.

    Args:
        cdata: The cells to train on. Not a view (write the cells of a view to a dataset of their own first, see
            :meth:`CellariumData.to_deltacells`).
        k_values, n_replicates, latent_dim, max_epochs, learning_rate, amortized_kwargs: As for :func:`cnmf`.
        accelerator: The accelerator for the pass over the data here, and for training, in
            ["cpu", "mps", "cuda", "auto"].
        output_dir: The run directory, which must be empty or not exist (unless ``overwrite``).
        overwrite: Replace the run directory, if it is one that was written here (it has a ``config.yaml``).

    Returns:
        A :class:`~cellarium.ml.api._cli_config.CLIConfig` with the paths of the config and the checkpoint, and the
        command.
    """
    return write_cli_config(
        cdata,
        output_dir,
        lambda: _cnmf_spec(
            cdata, k_values, n_replicates, latent_dim, max_epochs, learning_rate, amortized_kwargs, accelerator
        )[0],
        accelerator=accelerator,
        overwrite=overwrite,
    )


@with_cli_config(cnmf_cli_config)
def cnmf(
    cdata: CellariumData,
    k_values: int | Sequence[int],
    n_replicates: int = 100,
    latent_dim: int = 256,
    max_epochs: int = 20,
    learning_rate: float = 1e-3,
    amortized_kwargs: dict | None = None,
    key_added: str = "cnmf",
    checkpoint_dir: str | None = None,
    accelerator: Accelerator = "auto",
) -> NMFOutput:
    """
    Train an (amortized, online) consensus NMF model on the data in the datamodule, for each of ``k_values`` at once,
    and return an :class:`NMFOutput` for choosing k and computing programs and loadings.

    The raw counts are restricted to the highly variable genes (:attr:`CellariumData.hvg`), and each gene is divided
    by its standard deviation over the cells (computed in a pass over the data, unless an earlier call has already
    computed it), as in cNMF (Kotliar et al., 2019). ``n_replicates`` replicate runs are trained for each k and combined
    by :meth:`NMFOutput.compute_consensus_factors`.

    Args:
        cdata: :class:`CellariumData` instance containing the data. If ``cdata.hvg`` is not set (see
            :func:`~cellarium.ml.api.preprocessing.highly_variable_genes`), a warning is issued and all genes are used.
        k_values: The numbers of gene expression programs to infer.
        n_replicates: The number of replicate runs, for each k (for consensus).
        latent_dim: The dimension of the latent space of the encoder that predicts the loadings.
        max_epochs: Maximum number of training epochs (a fallback; training usually stops earlier, when the
            model's convergence criteria are met).
        learning_rate: The learning rate of the Adam optimizer that trains the encoder, whose predicted loadings
            warm-start the solver of each minibatch.
        amortized_kwargs: Additional keyword arguments passed to
            :class:`~cellarium.ml.models.AmortizedOnlineNonNegativeMatrixFactorization`, for example the stopping
            thresholds. For advanced use.
        key_added: The key under which the trained module and its history are stored in ``cdata.trained_modules``,
            replacing any module already there under that key.
        checkpoint_dir: A directory (made if needed) to save the trained model's checkpoint ``NMF.ckpt`` to when
            training completes, for combining with others using :meth:`NMFOutput.from_checkpoints`. By default no
            checkpoint is saved.
        accelerator: The accelerator to use for training the module, in ["cpu", "mps", "cuda", "auto"].

    Returns:
        An :class:`NMFOutput` for the trained model, bound to ``cdata``.

    Note:
        A :class:`CellariumModule` instance containing the trained model is stored, along with the training history,
        as ``cdata.trained_modules[key_added]``. If training is interrupted (e.g. ``KeyboardInterrupt``), the partially
        trained module is stored the same way, marked ``complete=False``. Training uses a single device.

        When training completes, the sufficient statistics that only training uses (``A_{k}_rkk`` and ``B_{k}_rkg``,
        the latter as large as the factors) are released from the stored module, which then cannot be trained further.
        An interrupted module keeps them.

        To train the same model from the command line instead (for a long run), write a config with
        :func:`cnmf.cli_config <cnmf_cli_config>`, which takes the same arguments.
    """
    spec, config = _cnmf_spec(
        cdata, k_values, n_replicates, latent_dim, max_epochs, learning_rate, amortized_kwargs, accelerator
    )
    module = spec.build_module(cdata)
    loss_history = LossHistory()
    callbacks: list[pl.Callback] = [PreciseProgressBar()]
    if checkpoint_dir is not None:
        os.makedirs(checkpoint_dir, exist_ok=True)
        callbacks.append(SaveFinalCheckpoint(os.path.join(checkpoint_dir, spec.checkpoint_name)))
    trainer = pl.Trainer(
        accelerator=accelerator,
        devices=1,
        max_epochs=spec.max_epochs,
        callbacks=callbacks,
        logger=loss_history,
        log_every_n_steps=1,
        enable_checkpointing=False,
    )
    trained = fit_and_register(cdata, trainer, module, key_added, config=config, loss_history=loss_history)
    # only the factors are needed from here on; the sufficient statistics of training are as large as the factors
    trained.module.model.free_training_state()

    return NMFOutput(trained.module, cdata)
