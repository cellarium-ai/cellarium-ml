# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

"""
Benjamini–Hochberg on log10 p-values, without holding every p-value
-------------------------------------------------------------------

Every BH rejection at level α has ``p ≤ α``. So BH over ``m`` tests needs only ``m`` and the p-values ``≤ α``,
which can be read back from disk with a filter. The cutoff is exact. p-values are given as ``log10 p``, which
never underflows; BH compares ``log10 p`` with ``log10(α i / m)``.
"""

import numpy as np


def bh_cutoff(log10_p: np.ndarray, m: int, alpha: float) -> float:
    """
    The BH cutoff at level ``alpha`` over ``m`` tests: reject every test with ``log10_p <= cutoff``.

    Args:
        log10_p: ``log10 p`` of tests that include every one with ``p <= alpha`` among the ``m`` (others are
            ignored).
        m: The number of tests.
        alpha: The FDR level.

    Returns:
        ``log10`` of the largest p-value that BH rejects, or ``-inf`` if it rejects none.
    """
    log10_p = np.asarray(log10_p, dtype=np.float64)
    log10_p = np.sort(log10_p[log10_p <= np.log10(alpha)])
    below = np.nonzero(log10_p <= np.log10(alpha * np.arange(1, len(log10_p) + 1) / max(m, 1)))[0]
    return float(log10_p[below[-1]]) if len(below) else -np.inf


def bh(log10_p: np.ndarray, alpha: float) -> np.ndarray:
    """BH rejections at level ``alpha``, as a boolean mask. NaNs are not tests."""
    log10_p = np.asarray(log10_p, dtype=np.float64)
    tested = ~np.isnan(log10_p)
    return tested & (log10_p <= bh_cutoff(log10_p[tested], int(tested.sum()), alpha))
