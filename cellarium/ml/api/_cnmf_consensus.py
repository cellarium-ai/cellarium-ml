# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

"""
The consensus step of consensus NMF (cNMF, Kotliar et al. 2019), on the factors of the replicate runs of a model:
filtering out outlier replicates by the density of their neighborhood, clustering the remaining ones, and taking the
median of each cluster as a consensus factor. Pure functions of tensors, used by
:class:`~cellarium.ml.api.NMFOutput`.

A consensus is a dictionary with the keys

- ``"consensus_D_kg"``: the L1-normalized consensus factors, of shape ``(k, g)``.
- ``"stability"``: the silhouette score of the clustering (1.0 if there is only one replicate).
- ``"all_neighbor_distances"``: for each of the ``r * k`` replicate factors, the distances to its nearest
  ``n_neighbors`` neighbors, of shape ``(r * k, n_neighbors)`` (``None`` if there is only one replicate).
- ``"n_neighbors"``, ``"local_neighborhood_size"`` and ``"density_threshold"``: the parameters that produced it.
- ``"n_replicates"``: the number ``r`` of replicate runs.
- ``"program_silhouette_k"``: for each consensus program, the mean silhouette of the replicate factors in its cluster
  (their mean over all the replicate factors is the ``"stability"``; NaN if there is only one replicate).
- ``"program_n_members_k"``: for each consensus program, the number of replicate factors in its cluster.
- ``"program_n_runs_k"``: for each consensus program, the number of distinct replicate runs among them. Its fraction of
  ``r`` is the program's *support*, the fraction of the runs that found it; members beyond one per run are
  duplicates, a sign that the cluster merges what some run separated.

The matrix of distances between the replicates that pass the density threshold (see
:func:`filtered_distance_matrix`) is quadratic in ``r * k``, so it is not part of a consensus.

A *pooled* consensus (:func:`pooled_consensus`) clusters the consensus programs of several values of k together, by
hierarchical clustering with complete linkage, and keeps the clusters that persist across the values of k, each
represented by one of its programs.
"""

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import nnls
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples, silhouette_score


def find_local_minima(mean_neighbor_distance_m: torch.Tensor, n_bins: int = 100) -> list[float]:
    """
    Helper function to find local minima in a histogram of distance values.

    Args:
        mean_neighbor_distance_m: 1D tensor of distance values
        n_bins: Number of bins for the histogram (default: 100)

    Returns:
        List of distance values corresponding to local minima (bin centers)
    """
    # Convert to numpy for histogram computation
    distances = mean_neighbor_distance_m.cpu().numpy()

    # Create histogram
    counts, bin_edges = np.histogram(distances, bins=n_bins, range=(0, 1))

    # Calculate bin centers
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    # Smooth the histogram slightly to reduce noise
    if len(counts) >= 3:
        # Simple smoothing: each bin becomes average of itself and neighbors
        smoothed_counts = counts.copy()
        for i in range(1, len(counts) - 1):
            smoothed_counts[i] = (counts[i - 1] + counts[i] + counts[i + 1]) / 3
        counts = smoothed_counts

    # Find local minima in the histogram counts
    # A local minimum is a point that is smaller than or equal to both neighbors
    # but at least one neighbor must be strictly larger
    local_minima_indices = []

    for i in range(1, len(counts) - 1):
        left_count = counts[i - 1]
        center_count = counts[i]
        right_count = counts[i + 1]

        # Check if this is a local minimum
        if (
            center_count <= left_count
            and center_count <= right_count
            and (center_count < left_count or center_count < right_count)
        ):
            local_minima_indices.append(i)

    # Convert indices to actual distance values (bin centers)
    candidate_values = [float(bin_centers[i]) for i in local_minima_indices]

    # Also consider the first and last bins as potential candidates
    # if they are at the boundaries and could be minima
    if len(counts) > 1:
        # Add first bin if it's a potential minimum
        if counts[0] <= counts[1]:
            candidate_values.insert(0, float(bin_centers[0]))

        # Add last bin if it's a potential minimum
        if counts[-1] <= counts[-2]:
            candidate_values.append(float(bin_centers[-1]))

    # Remove duplicates and sort
    candidate_values = sorted(list(set(candidate_values)))

    # Filter out values that are too close to each other (within 5% of range)
    min_distance = 0.05
    filtered_candidates: list[float] = []
    for val in candidate_values:
        if not any(abs(val - existing) < min_distance for existing in filtered_candidates):
            filtered_candidates.append(val)

    return filtered_candidates


@dataclass
class Neighbors:
    """
    The distances between the factors of the replicate runs of one value of k.

    Attributes:
        d_norm_mg: The L2-normalized factors of all replicates, of shape ``(m, g)`` with ``m = r * k``.
        euclidean_dist_mm: The Euclidean distances between them, of shape ``(m, m)``.
        n_nearest_dist_ml: For each factor, the distances to its ``n_neighbors`` nearest neighbors (not counting
            itself), of shape ``(m, n_neighbors)``.
        n_neighbors: The number of neighbors, ``int(r * local_neighborhood_size)``.
    """

    d_norm_mg: torch.Tensor
    euclidean_dist_mm: torch.Tensor
    n_nearest_dist_ml: torch.Tensor
    n_neighbors: int

    @property
    def mean_neighbor_distance_m(self) -> torch.Tensor:
        """The mean distance of each factor to its nearest neighbors, which the density threshold is applied to."""
        return self.n_nearest_dist_ml.mean(dim=1)


def _check_local_neighborhood_size(local_neighborhood_size: float) -> None:
    if not 0 < local_neighborhood_size < 1:
        raise ValueError(f"local_neighborhood_size must be between 0 and 1, got {local_neighborhood_size}")


def _check_density_threshold(density_threshold: float) -> None:
    if not 0 < density_threshold <= 1:
        raise ValueError(f"density_threshold must be > 0 and <= 1, got {density_threshold}")


def compute_neighbors(D_rkg: torch.Tensor, local_neighborhood_size: float) -> Neighbors:
    """
    The distances between the replicate factors ``D_rkg`` and each factor's nearest neighbors.

    Args:
        D_rkg: The factors of the ``r`` replicate runs, of shape ``(r, k, g)``. Requires ``r > 1``.
        local_neighborhood_size: The fraction of the replicates that are considered neighbors.

    Raises:
        ValueError: If ``local_neighborhood_size`` is not in (0, 1), or is so small that fewer than 2 replicates
            are neighbors.
    """
    _check_local_neighborhood_size(local_neighborhood_size)
    r, num_component, g = D_rkg.shape
    if r < 2:
        raise ValueError("The distances between replicates need at least 2 replicates.")
    n_neighbors = int(r * local_neighborhood_size)
    if n_neighbors < 2:
        raise ValueError(
            f"local_neighborhood_size {local_neighborhood_size} is too small for k={num_component}. "
            f"n_neighbors = int(replicates * local_neighborhood_size) = {n_neighbors}. "
            "We want n_neighbors >= 2. Increase local_neighborhood_size."
        )

    d_norm_mg = F.normalize(D_rkg, dim=-1, p=2).reshape(r * num_component, g)

    # euclidean distance to every other run
    euclidean_dist_mm = torch.cdist(d_norm_mg, d_norm_mg, p=2)
    # for more than 25 factors cdist uses a matrix product, whose roundoff makes the matrix slightly asymmetric
    euclidean_dist_mm = (euclidean_dist_mm + euclidean_dist_mm.T) / 2
    euclidean_dist_mm.fill_diagonal_(0)  # correct for roundoff errors that may be present

    # top n_neighbors plus self (distance 0), and then the distances to the top n_neighbors
    n_nearest_dist_including_self_mL, _ = torch.topk(euclidean_dist_mm, n_neighbors + 1, largest=False)
    return Neighbors(
        d_norm_mg=d_norm_mg,
        euclidean_dist_mm=euclidean_dist_mm,
        n_nearest_dist_ml=n_nearest_dist_including_self_mL[:, 1:],
        n_neighbors=n_neighbors,
    )


def consensus_from_neighbors(
    neighbors: Neighbors,
    num_component: int,
    density_threshold: float,
    local_neighborhood_size: float,
) -> dict[str, Any]:
    """
    The consensus factors, given the ``neighbors`` of the replicates, which can be reused across density thresholds.

    Raises:
        ValueError: If ``density_threshold`` is not in (0, 1], or too few replicate factors pass it to be clustered.
    """
    _check_density_threshold(density_threshold)

    # filter out runs considered outliers based on threshold
    keep_m = neighbors.mean_neighbor_distance_m < density_threshold
    d_norm_fg = neighbors.d_norm_mg[keep_m, :]
    if len(d_norm_fg) <= num_component:
        raise ValueError(
            f"Only {len(d_norm_fg)} replicate factors are left for k={num_component} after applying density "
            f"threshold {density_threshold}, which is too few to cluster into {num_component} programs. "
            "Increase density_threshold (see plot_density_histograms)."
        )

    # run k-means clustering on the remaining f programs
    df_d_norm_fg = pd.DataFrame(d_norm_fg.cpu().numpy())
    kmeans = KMeans(n_clusters=num_component, n_init=10, random_state=1)
    kmeans.fit(df_d_norm_fg)
    kmeans_cluster_labels_f = pd.Series(kmeans.labels_ + 1, index=df_d_norm_fg.index)

    # compute the consensus k programs as the median of each cluster
    median_D_kg = torch.tensor(df_d_norm_fg.groupby(kmeans_cluster_labels_f).median().values)

    # the silhouette score is the mean of the silhouettes of the replicate factors
    silhouette_f = silhouette_samples(df_d_norm_fg.values, kmeans_cluster_labels_f, metric="euclidean")
    r = len(neighbors.d_norm_mg) // num_component
    run_f = (torch.arange(len(neighbors.d_norm_mg)) // num_component)[keep_m.cpu()].numpy()  # (r, k) is run-major

    return {
        "consensus_D_kg": F.normalize(median_D_kg, dim=-1, p=1),
        "stability": float(np.mean(silhouette_f)),
        "all_neighbor_distances": neighbors.n_nearest_dist_ml,
        "n_neighbors": neighbors.n_neighbors,
        "local_neighborhood_size": local_neighborhood_size,
        "density_threshold": density_threshold,
        "n_replicates": r,
        **_program_statistics(kmeans.labels_, run_f, silhouette_f, num_component, r),
    }


def _program_statistics(
    labels_f: np.ndarray, run_f: np.ndarray, silhouette_f: np.ndarray, num_component: int, r: int
) -> dict[str, torch.Tensor]:
    """
    The silhouette, number of members and number of distinct runs of each cluster (consensus program), from the
    cluster ``labels_f`` (in ``0, ..., k - 1``, the order of the consensus programs), the replicate run ``run_f`` and
    the silhouette ``silhouette_f`` of each replicate factor that was clustered.
    """
    n_members_k = np.bincount(labels_f, minlength=num_component)
    silhouette_sums_k = np.bincount(labels_f, weights=silhouette_f, minlength=num_component)
    with np.errstate(invalid="ignore", divide="ignore"):
        silhouette_k = np.where(n_members_k > 0, silhouette_sums_k / n_members_k, np.nan)
    # each (cluster, run) pair once
    pairs = np.unique(labels_f.astype(np.int64) * r + run_f.astype(np.int64))
    n_runs_k = np.bincount(pairs // r, minlength=num_component)
    return {
        "program_silhouette_k": torch.as_tensor(silhouette_k, dtype=torch.float64),
        "program_n_members_k": torch.as_tensor(n_members_k, dtype=torch.int64),
        "program_n_runs_k": torch.as_tensor(n_runs_k, dtype=torch.int64),
    }


def consensus_factors(
    D_rkg: torch.Tensor,
    density_threshold: float,
    local_neighborhood_size: float,
) -> dict[str, Any]:
    """
    The consensus of the replicate factors ``D_rkg``: filter out the replicate factors whose mean distance to their
    nearest neighbors is not less than ``density_threshold``, cluster the rest into ``k`` clusters, and take the median
    of each cluster. See the module docstring for the keys of the result.

    Args:
        D_rkg: The factors of the ``r`` replicate runs, of shape ``(r, k, g)``.
        density_threshold: The threshold on the mean distance to the nearest neighbors, in (0, 1].
        local_neighborhood_size: The fraction of the replicates that are considered neighbors, in (0, 1).

    Raises:
        ValueError: If a parameter is out of range, or the parameters leave too few replicate factors to cluster.
    """
    _check_local_neighborhood_size(local_neighborhood_size)
    _check_density_threshold(density_threshold)
    r, num_component, g = D_rkg.shape

    if r == 1:
        # a single replicate has nothing to cluster or filter: its factors are the consensus
        return {
            "consensus_D_kg": F.normalize(D_rkg.reshape(r * num_component, g), dim=-1, p=1),
            "stability": 1.0,
            "all_neighbor_distances": None,
            "n_neighbors": 0,
            "local_neighborhood_size": local_neighborhood_size,
            "density_threshold": density_threshold,
            "n_replicates": 1,
            "program_silhouette_k": torch.full((num_component,), float("nan"), dtype=torch.float64),
            "program_n_members_k": torch.ones(num_component, dtype=torch.int64),
            "program_n_runs_k": torch.ones(num_component, dtype=torch.int64),
        }

    neighbors = compute_neighbors(D_rkg, local_neighborhood_size)
    return consensus_from_neighbors(neighbors, num_component, density_threshold, local_neighborhood_size)


def filtered_distance_matrix(
    D_rkg: torch.Tensor, density_threshold: float, local_neighborhood_size: float
) -> torch.Tensor:
    """
    The Euclidean distances between the replicate factors that pass the density threshold, of shape ``(f, f)``, for
    drawing the clustermap of the replicates. Recomputed on demand because it is quadratic in ``r * k``.
    """
    _check_density_threshold(density_threshold)
    neighbors = compute_neighbors(D_rkg, local_neighborhood_size)
    keep = neighbors.mean_neighbor_distance_m < density_threshold
    if not keep.any():
        raise ValueError(f"No replicate factors pass density_threshold {density_threshold}.")
    return neighbors.euclidean_dist_mm[keep, :][:, keep]


def neighbor_distances_for_plot(D_rkg: torch.Tensor, local_neighborhood_size: float) -> tuple[torch.Tensor, int]:
    """The mean neighbor distance of each replicate factor, and the number of neighbors it is the mean over."""
    neighbors = compute_neighbors(D_rkg, local_neighborhood_size)
    return neighbors.mean_neighbor_distance_m, neighbors.n_neighbors


def maximal_stability_consensus(
    D_rkg: torch.Tensor,
    local_neighborhood_size: float = 0.3,
    density_threshold_limits: tuple[float, float] = (0.05, 0.3),
    max_tolerable_fraction_eliminated: float = 0.3,
    search: Literal["fast", "exhaustive"] = "fast",
) -> dict[str, Any]:
    """
    The consensus at the density threshold that maximizes the stability (silhouette score), found by search.

    Args:
        D_rkg: The factors of the ``r`` replicate runs, of shape ``(r, k, g)``.
        local_neighborhood_size: The fraction of the replicates that are considered neighbors.
        density_threshold_limits: The lower and upper bounds (inclusive) of the density thresholds to try.
        max_tolerable_fraction_eliminated: In ``"fast"`` mode, do not consider a density threshold that eliminates more
            than this fraction of the replicate factors.
        search: ``"fast"`` tries only the local minima of the histogram of mean neighbor distances within the limits
            (and falls back to ``"exhaustive"`` if there are none), ``"exhaustive"`` tries every threshold from the
            lower to the upper limit in steps of 0.01.

    Returns:
        The consensus (see the module docstring) at the best density threshold.

    Raises:
        ValueError: If ``search`` is not ``"fast"`` or ``"exhaustive"``, or no density threshold within the limits
            leaves enough replicate factors to cluster.
    """
    if search not in ("fast", "exhaustive"):
        raise ValueError("search must be 'fast' or 'exhaustive'")
    low, high = density_threshold_limits
    r, num_component, _ = D_rkg.shape
    if r == 1:
        return consensus_factors(D_rkg, density_threshold=high, local_neighborhood_size=local_neighborhood_size)

    neighbors = compute_neighbors(D_rkg, local_neighborhood_size)  # the same for every density threshold
    exhaustive_candidates = np.arange(low, high + 1e-9, 0.01).tolist()

    candidates = exhaustive_candidates
    if search == "fast":
        mean_neighbor_distance_m = neighbors.mean_neighbor_distance_m
        candidates = [
            dt
            for dt in find_local_minima(mean_neighbor_distance_m)
            if low <= dt <= high and (mean_neighbor_distance_m > dt).float().mean() <= max_tolerable_fraction_eliminated
        ]
        if not candidates:
            warnings.warn(
                f"Unable to find local minima in the k={num_component} density histogram: the 'fast' search falls "
                "back to 'exhaustive'.",
                stacklevel=2,
            )
            candidates = exhaustive_candidates

    best: dict[str, Any] | None = None
    for density_threshold in candidates:
        try:
            result = consensus_from_neighbors(neighbors, num_component, density_threshold, local_neighborhood_size)
        except ValueError:  # too few replicate factors pass this threshold
            continue
        if best is None or result["stability"] > best["stability"]:
            best = result
    if best is None:
        raise ValueError(
            f"No density threshold between {low} and {high} leaves enough replicate factors to cluster for "
            f"k={num_component}. Widen density_threshold_limits or increase local_neighborhood_size."
        )
    return best


# ---- pooled consensus across values of k ----

PooledMetric = Literal["cosine", "hellinger"]
Representative = Literal["most_stable", "medoid", "max_k"]
_METRICS = ("cosine", "hellinger")
_REPRESENTATIVES = ("most_stable", "medoid", "max_k")
PROGRAM_STATISTICS_KEYS = ("n_replicates", "program_silhouette_k", "program_n_members_k", "program_n_runs_k")

# the persistence levels whose number of clusters is plotted against the cutoff
DEFAULT_PERSISTENCE_LEVELS = (0.1, 0.2, 0.3, 0.5)

# the categories of the occupancy of a cluster at a value of k
OCCUPANCY_ABSENT, OCCUPANCY_UNSUPPORTED, OCCUPANCY_SUPPORTED, OCCUPANCY_SPLIT = 0, 1, 2, 3


def has_program_statistics(result: Mapping[str, Any]) -> bool:
    """Whether a consensus has the per-program statistics (consensus computed before they were added do not)."""
    return all(key in result for key in PROGRAM_STATISTICS_KEYS)


def _check_fraction(name: str, value: float) -> None:
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be in [0, 1], got {value}.")


@dataclass
class PooledPrograms:
    """
    The consensus programs of several values of k, pooled, and their hierarchical clustering with complete linkage.

    The distance between two programs ``p`` and ``q`` (both L1-normalized) is

    - ``"cosine"``: the Euclidean distance between ``p / |p|_2`` and ``q / |q|_2``, which is ``sqrt(2 - 2 cos)``, in
      ``[0, sqrt(2)]``: the distance of the per-k consensus (Kotliar et al.).
    - ``"hellinger"``: the Hellinger distance ``sqrt(sum((sqrt(p) - sqrt(q))**2) / 2)``, in ``[0, 1]``, between the
      programs as distributions over the genes. The square root compresses the large weights, so it is less sensitive
      than ``"cosine"`` to how concentrated a program is on its top genes, which changes with k.

    Both are ``scale`` times the Euclidean distance between the unit vectors ``unit_pg``.

    Attributes:
        k_values: The values of k pooled, in increasing order.
        metric: ``"cosine"`` or ``"hellinger"``.
        programs_pg: The ``P`` consensus programs (L1-normalized), those of each k in turn, in the order of k.
        unit_pg: The programs as unit vectors, in float64.
        scale: See above.
        distances: The condensed matrix of the distances between the programs (as made by ``pdist``).
        linkage: The complete-linkage matrix (as made by ``scipy.cluster.hierarchy.linkage``).
        source_k_p: The value of k of each program.
        source_index_p: The index of each program among the consensus programs of its k.
        silhouette_p: The silhouette of each program's replicate factors (see the per-k consensus).
        support_p: The fraction of the replicate runs of its k that found each program.
        n_runs_p: The number of distinct replicate runs that found each program.
        n_members_p: The number of replicate factors in each program's cluster.
        per_k_density_threshold: The density threshold of the consensus of each k.
        per_k_local_neighborhood_size: The local neighborhood size of the consensus of each k.
    """

    k_values: list[int]
    metric: str
    programs_pg: torch.Tensor
    unit_pg: np.ndarray
    scale: float
    distances: np.ndarray
    linkage: np.ndarray
    source_k_p: np.ndarray
    source_index_p: np.ndarray
    silhouette_p: np.ndarray
    support_p: np.ndarray
    n_runs_p: np.ndarray
    n_members_p: np.ndarray
    per_k_density_threshold: dict[int, float]
    per_k_local_neighborhood_size: dict[int, float]

    @property
    def n_programs(self) -> int:
        """The number ``P`` of programs pooled."""
        return len(self.source_k_p)

    @property
    def k_position_p(self) -> np.ndarray:
        """The position of each program's k among :attr:`k_values`."""
        return np.searchsorted(self.k_values, self.source_k_p)


def pool_programs(consensus_by_k: Mapping[int, Mapping[str, Any]], metric: PooledMetric = "cosine") -> PooledPrograms:
    """
    Pool the consensus programs of the values of k in ``consensus_by_k`` (each a consensus with the per-program
    statistics, see the module docstring) and cluster them hierarchically, with complete linkage.

    Raises:
        ValueError: If ``metric`` is unknown, a consensus has no per-program statistics, or there are fewer than two
            programs.
    """
    if metric not in _METRICS:
        raise ValueError(f"metric must be one of {_METRICS}, got {metric!r}.")
    k_values = sorted(consensus_by_k)
    missing = [k for k in k_values if not has_program_statistics(consensus_by_k[k])]
    if missing:
        raise ValueError(f"The consensus of k={missing} has no per-program statistics: recompute it.")

    programs = [consensus_by_k[k]["consensus_D_kg"].detach().cpu() for k in k_values]
    programs_pg = torch.cat(programs, dim=0)
    if len(programs_pg) < 2:
        raise ValueError("Pooling needs at least two consensus programs.")
    p_pg = programs_pg.double().clamp(min=0).numpy()
    p_pg = p_pg / p_pg.sum(axis=1, keepdims=True)
    if metric == "cosine":
        unit_pg, scale = p_pg / np.linalg.norm(p_pg, axis=1, keepdims=True), 1.0
    else:
        unit_pg, scale = np.sqrt(p_pg), 1 / np.sqrt(2)  # sqrt of an L1-normalized vector is a unit vector
    distances = pdist(unit_pg) * scale

    def per_program(key: str) -> np.ndarray:
        return np.concatenate([consensus_by_k[k][key].cpu().numpy() for k in k_values])

    sizes = [len(p) for p in programs]
    n_replicates_p = np.repeat([consensus_by_k[k]["n_replicates"] for k in k_values], sizes)
    n_runs_p = per_program("program_n_runs_k")
    return PooledPrograms(
        k_values=k_values,
        metric=metric,
        programs_pg=programs_pg,
        unit_pg=unit_pg,
        scale=scale,
        distances=distances,
        linkage=linkage(distances, method="complete"),
        source_k_p=np.repeat(k_values, sizes),
        source_index_p=np.concatenate([np.arange(size) for size in sizes]),
        silhouette_p=per_program("program_silhouette_k").astype(np.float64),
        support_p=n_runs_p / n_replicates_p,
        n_runs_p=n_runs_p,
        n_members_p=per_program("program_n_members_k"),
        per_k_density_threshold={k: consensus_by_k[k]["density_threshold"] for k in k_values},
        per_k_local_neighborhood_size={k: consensus_by_k[k]["local_neighborhood_size"] for k in k_values},
    )


def cut_pooled(pooled: PooledPrograms, cutoff: float | None, n_programs: int | None) -> np.ndarray:
    """
    The cluster (in ``0, ..., C - 1``) of each pooled program, from cutting the dendrogram either at the distance
    ``cutoff`` (with complete linkage, every two programs of a cluster are then at most ``cutoff`` apart) or into
    ``n_programs`` clusters (at most: fewer if distances tie). Exactly one of them is given.
    """
    if (cutoff is None) == (n_programs is None):
        raise ValueError("Give exactly one of cutoff and n_programs.")
    if cutoff is not None:
        if not cutoff > 0:
            raise ValueError(f"cutoff must be positive, got {cutoff}.")
        labels_p = fcluster(pooled.linkage, t=cutoff, criterion="distance")
    else:
        assert n_programs is not None
        if not 1 <= n_programs <= pooled.n_programs:
            raise ValueError(
                f"n_programs must be between 1 and the {pooled.n_programs} programs pooled, got {n_programs}."
            )
        labels_p = fcluster(pooled.linkage, t=n_programs, criterion="maxclust")
    return labels_p.astype(np.int64) - 1


def cluster_persistence(pooled: PooledPrograms, labels_p: np.ndarray, min_support: float) -> np.ndarray:
    """
    The persistence of each cluster: the fraction of the values of k pooled at which it has a member (a consensus
    program) whose support is at least ``min_support``.
    """
    n_k = len(pooled.k_values)
    supported_p = pooled.support_p >= min_support
    pairs = np.unique(labels_p[supported_p] * n_k + pooled.k_position_p[supported_p])  # each (cluster, k) once
    return np.bincount(pairs // n_k, minlength=int(labels_p.max()) + 1) / n_k


def cluster_counts_by_cutoff(
    pooled: PooledPrograms, persistence_levels: Sequence[float], min_support: float, n_cutoffs: int = 100
) -> tuple[np.ndarray, np.ndarray]:
    """
    The number of clusters whose persistence is at least each of ``persistence_levels``, for cutoffs from 0 to the
    height of the dendrogram, as arrays of shape ``(n_cutoffs,)`` (the cutoffs) and ``(levels, n_cutoffs)``.
    """
    cutoffs = np.linspace(0, pooled.linkage[-1, 2], n_cutoffs)
    counts = np.zeros((len(persistence_levels), n_cutoffs), dtype=np.int64)
    for i, cutoff in enumerate(cutoffs):
        labels_p = fcluster(pooled.linkage, t=cutoff, criterion="distance").astype(np.int64) - 1
        persistence_c = cluster_persistence(pooled, labels_p, min_support)
        counts[:, i] = [(persistence_c >= level).sum() for level in persistence_levels]
    return cutoffs, counts


def occupancy(pooled: PooledPrograms, labels_p: np.ndarray, clusters: Sequence[int], min_support: float) -> np.ndarray:
    """
    For each of ``clusters`` and each value of k pooled, whether the cluster has no member at k
    (:data:`OCCUPANCY_ABSENT`), one whose support is less than ``min_support`` (:data:`OCCUPANCY_UNSUPPORTED`), one
    whose support is enough (:data:`OCCUPANCY_SUPPORTED`), or more than one (:data:`OCCUPANCY_SPLIT`), of shape
    ``(len(clusters), len(k_values))``.
    """
    n_clusters, n_k = int(labels_p.max()) + 1, len(pooled.k_values)
    members_ck = np.zeros((n_clusters, n_k), dtype=np.int64)
    supported_ck = np.zeros((n_clusters, n_k), dtype=np.int64)
    np.add.at(members_ck, (labels_p, pooled.k_position_p), 1)
    supported_p = pooled.support_p >= min_support
    np.add.at(supported_ck, (labels_p[supported_p], pooled.k_position_p[supported_p]), 1)
    category_ck = np.full((n_clusters, n_k), OCCUPANCY_ABSENT)
    category_ck[(members_ck == 1) & (supported_ck == 0)] = OCCUPANCY_UNSUPPORTED
    category_ck[(members_ck == 1) & (supported_ck == 1)] = OCCUPANCY_SUPPORTED
    category_ck[members_ck >= 2] = OCCUPANCY_SPLIT
    return category_ck[list(clusters)]


def _representative(pooled: PooledPrograms, candidates: np.ndarray, representative: str) -> int:
    """The pooled program that represents a cluster, among its ``candidates`` (see :func:`pooled_consensus`)."""
    if len(candidates) == 1 or representative == "medoid":
        unit = pooled.unit_pg[candidates]
        return int(candidates[np.argmin(cdist(unit, unit).sum(axis=1))])
    silhouette = np.nan_to_num(pooled.silhouette_p[candidates], nan=-np.inf)
    support = pooled.support_p[candidates]
    k = pooled.source_k_p[candidates]
    # np.lexsort sorts by its last key first: the best candidate is the last one
    keys = (k, support, silhouette) if representative == "most_stable" else (silhouette, support, k)
    return int(candidates[np.lexsort(keys)[-1]])


def _fraction_explained_by_others(programs_kg: np.ndarray) -> np.ndarray:
    """
    For each program, the fraction of its squared norm that a non-negative combination of the other programs explains
    (``1 - |residual|^2 / |program|^2`` of non-negative least squares): near 1 for a program that is redundant with
    the others in the non-negative least squares of the loadings.
    """
    n = len(programs_kg)
    explained = np.full(n, np.nan)
    for i in range(n if n > 1 else 0):
        others_gk = np.delete(programs_kg, i, axis=0).T
        _, residual_norm = nnls(others_gk, programs_kg[i])
        explained[i] = 1 - residual_norm**2 / (programs_kg[i] @ programs_kg[i])
    return explained


def pooled_consensus(
    pooled: PooledPrograms,
    cutoff: float | None,
    n_programs: int | None,
    min_persistence: float = 0.2,
    min_support: float = 0.5,
    representative: Representative = "most_stable",
) -> dict[str, Any]:
    """
    The pooled consensus: cut the dendrogram of the pooled programs (at ``cutoff``, or into ``n_programs`` clusters),
    keep the clusters whose persistence (see :func:`cluster_persistence`) is at least ``min_persistence``, and represent
    each by one of its programs. The candidates to represent a cluster are its members whose support is at least
    ``min_support`` (all its members if none is, with a warning), and the representative is

    - ``"most_stable"``: the candidate with the highest silhouette (ties: the higher support, then the higher k).
    - ``"medoid"``: the candidate with the least total distance to the other candidates.
    - ``"max_k"``: the candidate of the highest k (ties: the higher support, then the higher silhouette).

    The programs are ordered by persistence (then by the number of members). A warning names the pairs of programs that
    are closer than the effective cutoff (the largest distance within a cluster), which may be partly redundant.

    Returns:
        A dictionary with

        - ``"consensus_D_kg"``: the representatives (L1-normalized), of shape ``(K, g)``.
        - ``"programs"``: a ``pandas.DataFrame`` with a row per program: its ``cluster``, ``persistence``,
          ``n_k_present`` (the number of values of k that count toward the persistence), ``n_members``, ``n_split_k``
          (the number of values of k with more than one member), the ``source_k``, ``source_index``, ``silhouette``
          and ``support`` of its representative, the ``nearest_program`` and its ``nearest_distance``, and the
          ``explained_by_others`` (see below).
        - ``"members"``: a ``pandas.DataFrame`` with a row per pooled program: its ``source_k``, ``source_index``,
          ``silhouette``, ``support``, ``n_runs``, ``n_replicate_factors``, ``cluster`` and ``program`` (the index of
          its cluster's program, or -1 if the cluster was not kept).
        - ``"k_values"``, ``"metric"``, ``"cutoff"``, ``"n_programs"`` (as given), ``"min_persistence"``,
          ``"min_support"``, ``"representative"``: the parameters.
        - ``"n_clusters"``: the number of clusters of the cut, before the persistence filter.
        - ``"effective_cutoff"``: the largest distance between two programs of a cluster.
        - ``"pooled_silhouette"``: the silhouette score of the cut, over all the pooled programs (NaN if undefined).
        - ``"per_k_density_threshold"``, ``"per_k_local_neighborhood_size"``: those of the per-k consensus pooled.

        ``explained_by_others`` is the fraction of a program's squared norm that a non-negative combination of the
        other programs explains: near 1 for a program that is redundant in the non-negative least squares of the
        loadings.

    Raises:
        ValueError: If a parameter is out of range, or no cluster is persistent enough.
    """
    _check_fraction("min_persistence", min_persistence)
    _check_fraction("min_support", min_support)
    if representative not in _REPRESENTATIVES:
        raise ValueError(f"representative must be one of {_REPRESENTATIVES}, got {representative!r}.")
    labels_p = cut_pooled(pooled, cutoff, n_programs)
    n_clusters = int(labels_p.max()) + 1
    n_k = len(pooled.k_values)
    persistence_c = cluster_persistence(pooled, labels_p, min_support)
    n_members_c = np.bincount(labels_p, minlength=n_clusters)
    kept = [c for c in range(n_clusters) if persistence_c[c] >= min_persistence]
    if not kept:
        raise ValueError(
            f"No cluster persists in at least {min_persistence} of the values of k (the most persistent is in "
            f"{persistence_c.max():.2f} of them). Lower min_persistence or min_support, or raise the cutoff."
        )
    kept.sort(key=lambda c: (-persistence_c[c], -n_members_c[c], c))

    supported_p = pooled.support_p >= min_support
    representatives, unsupported = [], []
    for c in kept:
        members = np.flatnonzero(labels_p == c)
        candidates = members[supported_p[members]]
        if len(candidates) == 0:
            candidates = members
            unsupported.append(c)
        representatives.append(_representative(pooled, candidates, representative))
    if unsupported:
        warnings.warn(
            f"{len(unsupported)} kept clusters have no member with support of at least {min_support}: each is "
            "represented by the best of all its members.",
            stacklevel=3,  # the caller of the method of NMFOutput
        )
    reps = np.asarray(representatives)

    # how close the programs are to one another
    distance_kk = cdist(pooled.unit_pg[reps], pooled.unit_pg[reps]) * pooled.scale
    np.fill_diagonal(distance_kk, np.inf)
    nearest_k = distance_kk.argmin(axis=1)
    nearest_distance_k = distance_kk[np.arange(len(reps)), nearest_k]
    n_merges = pooled.n_programs - n_clusters
    effective_cutoff = float(pooled.linkage[n_merges - 1, 2]) if n_merges > 0 else 0.0
    close = sorted(
        {(min(i, int(j)), max(i, int(j))) for i, j in enumerate(nearest_k) if nearest_distance_k[i] < effective_cutoff}
    )
    if close:
        warnings.warn(
            f"Pooled programs {close} are closer to each other than the effective cutoff {effective_cutoff:.3f} (the "
            "largest distance within a cluster): they may be partly redundant. See the 'programs' table.",
            stacklevel=3,  # the caller of the method of NMFOutput
        )
    if len(reps) == 1:
        nearest_k, nearest_distance_k = np.array([-1]), np.array([np.nan])

    program_of_cluster = np.full(n_clusters, -1)
    program_of_cluster[kept] = np.arange(len(kept))
    split_ck = occupancy(pooled, labels_p, range(n_clusters), min_support) == OCCUPANCY_SPLIT
    programs = pd.DataFrame(
        {
            "cluster": kept,
            "persistence": persistence_c[kept],
            "n_k_present": np.round(persistence_c[kept] * n_k).astype(int),
            "n_members": n_members_c[kept],
            "n_split_k": split_ck[kept].sum(axis=1),
            "source_k": pooled.source_k_p[reps],
            "source_index": pooled.source_index_p[reps],
            "silhouette": pooled.silhouette_p[reps],
            "support": pooled.support_p[reps],
            "nearest_program": nearest_k,
            "nearest_distance": nearest_distance_k,
            "explained_by_others": _fraction_explained_by_others(pooled.programs_pg[reps].double().numpy()),
        }
    ).rename_axis("program")
    members = pd.DataFrame(
        {
            "source_k": pooled.source_k_p,
            "source_index": pooled.source_index_p,
            "silhouette": pooled.silhouette_p,
            "support": pooled.support_p,
            "n_runs": pooled.n_runs_p,
            "n_replicate_factors": pooled.n_members_p,
            "cluster": labels_p,
            "program": program_of_cluster[labels_p],
        }
    )

    pooled_silhouette = float("nan")
    if 2 <= n_clusters <= pooled.n_programs - 1:
        pooled_silhouette = float(silhouette_score(squareform(pooled.distances), labels_p, metric="precomputed"))

    return {
        "consensus_D_kg": pooled.programs_pg[reps].clone(),
        "programs": programs,
        "members": members,
        "k_values": list(pooled.k_values),
        "metric": pooled.metric,
        "cutoff": cutoff,
        "n_programs": n_programs,
        "min_persistence": min_persistence,
        "min_support": min_support,
        "representative": representative,
        "n_clusters": n_clusters,
        "effective_cutoff": effective_cutoff,
        "pooled_silhouette": pooled_silhouette,
        "per_k_density_threshold": dict(pooled.per_k_density_threshold),
        "per_k_local_neighborhood_size": dict(pooled.per_k_local_neighborhood_size),
    }
