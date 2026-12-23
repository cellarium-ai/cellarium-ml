# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

"""
Benjamini–Hochberg without holding every p-value
------------------------------------------------

Every BH rejection at level α has ``p ≤ α``. So BH over ``m`` tests needs only ``m`` and the p-values ``≤ α``,
which can be read back from disk with a filter. The cutoff is exact.
"""

import numpy as np


def bh_cutoff(p: np.ndarray, m: int, alpha: float) -> float:
    """
    The BH cutoff at level ``alpha`` over ``m`` tests: reject every test with ``p <= cutoff``.

    Args:
        p: p-values that include every one ``<= alpha`` among the ``m`` tests (others are ignored).
        m: The number of tests.
        alpha: The FDR level.

    Returns:
        The largest p-value that BH rejects, or 0 if it rejects none (a p-value of 0 is always rejected, so
        ``p <= cutoff`` is right either way).
    """
    p = np.sort(np.asarray(p, dtype=np.float64)[np.asarray(p) <= alpha])
    below = np.nonzero(p <= alpha * np.arange(1, len(p) + 1) / max(m, 1))[0]
    return float(p[below[-1]]) if len(below) else 0.0


def bh(p: np.ndarray, alpha: float) -> np.ndarray:
    """BH rejections at level ``alpha``, as a boolean mask. Non-finite p-values are not tests."""
    p = np.asarray(p, dtype=np.float64)
    finite = np.isfinite(p)
    return finite & (p <= bh_cutoff(p[finite], int(finite.sum()), alpha))
