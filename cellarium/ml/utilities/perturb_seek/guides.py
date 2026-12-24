# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

"""
Guide bookkeeping
-----------------

The folds of the NT screen's rotation, and the per-guide tests of the NT screen's report.
"""

import numpy as np
import pandas as pd
from scipy import stats

from cellarium.ml.utilities.perturb_seek.fdr import bh


def balanced_folds(
    n_cells: np.ndarray, n_folds: int, seed: int, tol: float = 0.1, max_tries: int = 100_000
) -> np.ndarray:
    """
    A random fold for each guide, with about as many guides in each fold, whose folds have about the same number of
    cells: the first of up to ``max_tries`` random assignments whose cell fractions are all within ``tol`` of
    ``1 / n_folds``, or else the closest one.

    Args:
        n_cells: The cells of each guide.
        n_folds: The number of folds.
        seed: The random seed.
        tol: The largest acceptable difference of a fold's fraction of the cells from ``1 / n_folds``.
        max_tries: The most assignments drawn.

    Returns:
        The fold of each guide, in ``[0, n_folds)``.
    """
    rng = np.random.default_rng(seed)
    n_cells = np.asarray(n_cells, dtype=np.float64)
    labels = np.arange(len(n_cells)) % n_folds
    best, best_error = labels, np.inf
    for _ in range(max_tries):
        labels = rng.permutation(labels)
        fractions = np.bincount(labels, weights=n_cells, minlength=n_folds) / max(n_cells.sum(), 1)
        error = np.abs(fractions - 1 / n_folds).max()
        if error < best_error:
            best, best_error = labels, error
        if error <= tol:
            break
    return best


def excess_tests(pairs: pd.DataFrame, fdr: float, alpha_pair: float = 0.01) -> pd.DataFrame:
    """
    The NT screen's report of diffuse excess, per guide, from the QC-passing pairs of the rotation (columns
    ``grna_id`` and ``log10_p_value``): the pairs, those with ``p < alpha_pair``, a one-sided binomial test of their
    number against ``alpha_pair`` (and Bonferroni over guides), a KS test of the p-values against uniform, and the BH
    discoveries within the guide. A report only: the exclusions are the BH discoveries.
    """
    rows = []
    for guide, frame in pairs.groupby("grna_id", observed=True, sort=True):
        log10_p = frame["log10_p_value"].to_numpy()
        k, m = int((log10_p < np.log10(alpha_pair)).sum()), len(log10_p)
        rows.append(
            {
                "grna_id": guide,
                "n_pairs": m,
                "n_p_lt_alpha": k,
                "binom_p": stats.binomtest(k, m, alpha_pair, alternative="greater").pvalue,
                "ks_p": stats.kstest(10.0**log10_p, "uniform").pvalue,
                "n_bh_discoveries_within": int(bh(log10_p, fdr).sum()),
            }
        )
    report = pd.DataFrame(
        rows, columns=["grna_id", "n_pairs", "n_p_lt_alpha", "binom_p", "ks_p", "n_bh_discoveries_within"]
    )
    report["binom_p_bonferroni"] = np.minimum(1.0, report["binom_p"] * len(report))
    return report
