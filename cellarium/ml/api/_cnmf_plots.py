# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

"""
The plots of :class:`~cellarium.ml.api.NMFOutput`, as functions of the numbers that they show. They draw on new
``matplotlib`` figures (made with ``pyplot``, so that notebooks display them) and return them.
"""

from typing import Any

import numpy as np
import torch


def plot_density_histogram(
    mean_neighbor_distance_m: torch.Tensor,
    n_neighbors: int,
    k: int,
    density_threshold: float | None = None,
) -> Any:
    """
    A histogram of the mean distance of each replicate factor to its nearest ``n_neighbors`` neighbors, for choosing
    the density threshold. If ``density_threshold`` is given, it is drawn as a line, and the fraction of the replicate
    factors that it filters out is in the title.
    """
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(5, 2))
    distances = mean_neighbor_distance_m.cpu().numpy()
    plt.hist(distances, bins=75)
    if density_threshold is None:
        plt.title(f"Local Neighborhood Distances: k = {k}")
    else:
        plt.vlines(density_threshold, 0, plt.gca().get_ylim()[1], colors="r")
        plt.title(
            f"Local Neighborhood Distances: k = {k}\ndensity_threshold filters "
            f"{100 * (distances > density_threshold).mean():.1f}% of runs"
        )
    plt.ylabel("Number of NMF factors\n(total is replicates times k)")
    plt.xlabel(f"Average distance to nearest {n_neighbors} neighbors")
    plt.xlim([-0.05, 1.05])
    return fig


def plot_k_selection(
    stability: dict[int, float],
    reconstruction_error: dict[int, float],
    pooled: dict[str, tuple[int, float]] | None = None,
) -> Any:
    """
    The stability and the reconstruction error as functions of k, on two y axes. ``pooled`` maps the name of each
    pooled consensus to its number of programs and its reconstruction error, drawn as stars at that number.
    """
    import matplotlib.pyplot as plt

    k_values = sorted(stability)
    fig = plt.figure(figsize=(10, 5))
    plt.plot(k_values, [stability[k] for k in k_values], "o-", color="b")
    plt.grid(True)
    plt.ylabel("Stability", color="b")
    plt.xlabel("Number of components: k")
    plt.xticks(k_values)
    plt.gca().tick_params(axis="y", colors="b")
    plt.twinx()
    plt.plot(k_values, [reconstruction_error[k] for k in k_values], "o-", color="r")
    for name, (n_programs, error) in (pooled or {}).items():
        plt.plot([n_programs], [error], "*", color="darkred", markersize=14)
        plt.annotate(name, (n_programs, error), textcoords="offset points", xytext=(6, 6), color="darkred")
    plt.ylabel("Reconstruction error", color="r")
    plt.gca().tick_params(axis="y", colors="r")
    plt.grid(False)
    return fig


def _seaborn(plot: str) -> Any:
    try:
        import seaborn as sns
    except ImportError as error:
        raise ImportError(f"{plot} needs seaborn: install it with `pip install seaborn`.") from error
    return sns


def plot_clustermap(filtered_distance_matrix_ff: torch.Tensor, k: int) -> Any:
    """A clustermap of the Euclidean distances between the replicate factors that pass the density threshold."""
    sns = _seaborn("plot_clustermap")
    cg = sns.clustermap(
        np.asarray(filtered_distance_matrix_ff.cpu().numpy()),
        row_cluster=True,
        col_cluster=True,
        cbar_pos=(0.05, 0.25, 0.03, 0.15),
        figsize=(5, 5),
        xticklabels=False,
        yticklabels=False,
        rasterized=True,
    )
    cg.ax_row_dendrogram.set_visible(False)
    cg.ax_col_dendrogram.set_visible(False)
    cg.cax.set_ylabel("Euclidean distance")
    cg.ax_heatmap.set_title(f"k = {k}")
    return cg.fig


def _distance_label(metric: str) -> str:
    return "Hellinger distance" if metric == "hellinger" else "Euclidean distance (L2-normalized)"


def plot_pooled_clustermap(
    distance_matrix_pp: np.ndarray,
    linkage: np.ndarray,
    source_k_p: np.ndarray,
    metric: str,
    program_p: np.ndarray | None = None,
    cutoff: float | None = None,
) -> Any:
    """
    A clustermap of the distances between the pooled consensus programs, ordered by their complete-linkage dendrogram
    (drawn on the left), with a color bar of the k of each program. With ``program_p`` (the pooled program of each, or
    -1 for none), a second color bar shows the kept clusters (in gray the others), and with ``cutoff``, it is drawn on
    the dendrogram.
    """
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    sns = _seaborn("plot_pooled_clustermap")
    k_cmap = plt.get_cmap("viridis")
    k_norm = Normalize(vmin=source_k_p.min(), vmax=max(source_k_p.max(), source_k_p.min() + 1))
    row_colors = [[k_cmap(k_norm(k)) for k in source_k_p]]
    if program_p is not None:
        palette = plt.get_cmap("tab20")
        row_colors.append([palette(p % 20) if p >= 0 else (0.85, 0.85, 0.85, 1.0) for p in program_p])
    cg = sns.clustermap(
        distance_matrix_pp,
        row_linkage=linkage,
        col_linkage=linkage,
        row_colors=row_colors,
        cbar_pos=(0.03, 0.84, 0.02, 0.12),
        figsize=(8, 8),
        xticklabels=False,
        yticklabels=False,
        rasterized=True,
    )
    cg.ax_col_dendrogram.set_visible(False)
    if cutoff is not None:
        cg.ax_row_dendrogram.axvline(cutoff, color="r", linestyle="--")
    cg.cax.set_title("distance", fontsize=8)
    k_cax = cg.fig.add_axes((0.11, 0.84, 0.02, 0.12))
    cg.fig.colorbar(ScalarMappable(norm=k_norm, cmap=k_cmap), cax=k_cax)
    k_cax.set_title("k", fontsize=8)
    cg.ax_row_colors.set_xticks(np.arange(len(row_colors)) + 0.5)
    cg.ax_row_colors.set_xticklabels(["k", "program"][: len(row_colors)], rotation=90)
    k_values = np.unique(source_k_p)
    cg.ax_heatmap.set_title(
        f"{len(source_k_p)} consensus programs of k = {k_values.min()}..{k_values.max()} ({len(k_values)} values)\n"
        f"{_distance_label(metric)}, complete linkage"
    )
    return cg.fig


def plot_pooled_cluster_counts(
    cutoffs: np.ndarray,
    counts: np.ndarray,
    persistence_levels: list[float],
    metric: str,
    cutoff: float | None = None,
) -> Any:
    """
    The number of clusters of the pooled programs whose persistence is at least each level, as a function of the
    cutoff: a plateau marks a cutoff at which the clusters are robust. ``cutoff``, if given, is drawn as a line.
    """
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(7, 4))
    for level, counts_of_level in zip(persistence_levels, counts):
        plt.plot(cutoffs, counts_of_level, "-", label=f"persistence ≥ {level:g}")
    if cutoff is not None:
        plt.axvline(cutoff, color="r", linestyle="--")
    plt.xlabel(f"Cutoff ({_distance_label(metric)}, complete linkage)")
    plt.ylabel("Number of clusters")
    plt.title("Persistent clusters of the pooled programs")
    plt.legend()
    plt.grid(True, alpha=0.3)
    return fig


def plot_pooled_occupancy(
    category_ck: np.ndarray, k_values: list[int], persistence_c: np.ndarray, min_support: float
) -> Any:
    """
    For each kept cluster (a row, labeled by its pooled program and persistence) and each value of k (a column),
    whether the cluster has no member at k, one with support below ``min_support``, one with enough support, or more
    than one (a split). See :func:`~cellarium.ml.api._cnmf_consensus.occupancy`.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    n_rows, n_k = category_ck.shape
    fig, ax = plt.subplots(figsize=(min(4 + 0.25 * n_k, 16), min(1.5 + 0.22 * n_rows, 20)))
    cmap = ListedColormap(["white", "lightsteelblue", "steelblue", "firebrick"])
    norm = BoundaryNorm(np.arange(-0.5, 4), 4)
    image = ax.imshow(category_ck, aspect="auto", interpolation="nearest", cmap=cmap, norm=norm)
    colorbar = fig.colorbar(image, ax=ax, ticks=range(4), fraction=0.04)
    colorbar.ax.set_yticklabels(["absent", f"support < {min_support:g}", "present", "split (≥ 2)"])
    step = max(1, n_k // 25)
    ax.set_xticks(range(0, n_k, step))
    ax.set_xticklabels([str(k) for k in k_values[::step]])
    ax.set_xlabel("k")
    if n_rows <= 80:
        ax.set_yticks(range(n_rows))
        ax.set_yticklabels([f"{i} ({p:.2f})" for i, p in enumerate(persistence_c)], fontsize=7)
    ax.set_ylabel("Pooled program (persistence)")
    ax.set_title("Occupancy of the kept clusters across k")
    fig.tight_layout()
    return fig
