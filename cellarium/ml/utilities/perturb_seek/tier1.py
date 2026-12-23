# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

"""
Tier 1: exact permutation moments and a skew-normal p-value
-----------------------------------------------------------

Under the null, a guide's ``n_h`` cells in stratum ``h`` are a uniform random subset of the stratum's pool (the
guide's cells and the reference cells, ``M_h`` in all), independently across strata. The test statistic is
``S = Σ a`` over the guide's cells. With the pool's power sums ``Σa, Σa², Σa³`` per stratum, the mean, variance
and third central moment of ``S`` are exact and add over strata.

The guide's own sums are its totals over strata, spread across strata in proportion to its cell counts (the
*hybrid* moments). The reference sums are exact per stratum. ``T = (S - E S) / sd S`` is referred to the
skew-normal with mean 0, sd 1 and the exact skewness.
"""

import numpy as np
import torch
from scipy import special

MAX_SKEW = 0.99 * 0.995  # the skew-normal's skewness is below ~0.9953 in magnitude
_OWENS_T_FLOOR = 1e-6  # tail probabilities below this are integrated (see skew_normal_log10_p)
_LAGUERRE_NODES, _LAGUERRE_WEIGHTS = np.polynomial.laguerre.laggauss(48)


def permutation_moments(
    n: torch.Tensor, M: torch.Tensor, s1: torch.Tensor, s2: torch.Tensor, s3: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact mean, variance and third central moment of the sum of a uniform size-``n`` subset of a pool of ``M``
    values with power sums ``s1, s2, s3``. Arguments broadcast. Empty strata (``n = 0``) give zeros, and a pool of
    the guide's cells alone (``M = n``) gives its fixed sum with no variance.
    """
    M1 = M.clamp(min=1)
    abar = s1 / M1
    mu2 = s2 / M1 - abar**2
    mu3 = s3 / M1 - 3 * abar * s2 / M1 + 2 * abar**3
    mean = n * abar
    var = n * (M - n) / (M - 1).clamp(min=1) * mu2
    third = n * (M - n) * (M - 2 * n) / ((M - 1) * (M - 2)).clamp(min=1) * mu3
    return mean, var, third


def tier1_statistics(
    n_kh: torch.Tensor,
    sums_kg: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ref_n_hg: torch.Tensor,
    ref_sums_hg: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    ``T`` and its exact skewness for each (tested row, gene), from the hybrid sums.

    Args:
        n_kh: Cells of each tested row per stratum, ``(K, H)``.
        sums_kg: The tested rows' ``Σa, Σa², Σa³`` over all strata, each ``(K, G)``.
        ref_n_hg: Reference cells per stratum, ``(H, G)`` or ``(H, 1)``.
        ref_sums_hg: The reference's ``Σa, Σa², Σa³`` per stratum, each ``(H, G)``.

    Returns:
        ``T`` and skewness, each ``(K, G)``. ``T`` is NaN where ``S`` has no variance.
    """
    n_k1 = n_kh.sum(1, keepdim=True)
    w_kh1 = (n_kh / n_k1.clamp(min=1)).unsqueeze(-1)
    n_kh1 = n_kh.unsqueeze(-1)
    pool = [w_kh1 * s.unsqueeze(1) + r.unsqueeze(0) for s, r in zip(sums_kg, ref_sums_hg)]
    mean, var, third = (m.sum(1) for m in permutation_moments(n_kh1, n_kh1 + ref_n_hg.unsqueeze(0), *pool))
    T = (sums_kg[0] - mean) / var.sqrt()
    return torch.where(var > 0, T, torch.nan), third / var**1.5


def skew_normal_log10_p(T: np.ndarray, skew: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    ``log10`` of the two-sided p-value of ``T`` under the skew-normal with mean 0, sd 1 and the given skewness, in
    float64. It never underflows, so the most significant pairs keep their order.

    The tail probability comes from Owen's T function down to :data:`_OWENS_T_FLOOR`. Below that it is integrated
    in log space (:func:`_log_left_tail`): on the light side (left for positive skewness) ``Φ(h) - 2T(h, α)``
    cancels and loses every digit below ~1e-16, and on either side the probability can be below float64's range.

    The skewness is clamped to :data:`MAX_SKEW`. Pairs that are clamped (and others with large skewness) are routed
    to tier 2.

    Returns:
        ``log10 p`` with ``p = min(1, 2 min(F, 1 - F))``, and whether the skewness was clamped.
    """
    skew = np.asarray(skew, dtype=np.float64)
    clamped = np.abs(skew) > MAX_SKEW
    g = np.clip(skew, -MAX_SKEW, MAX_SKEW)
    b = np.sqrt(2 / np.pi)
    r = np.sign(g) * np.cbrt(2 * np.abs(g) / (4 - np.pi))
    delta = r / (b * np.sqrt(1 + r * r))
    alpha = delta / np.sqrt(1 - delta * delta)
    omega = 1 / np.sqrt(1 - (b * delta) ** 2)
    h = (np.asarray(T, dtype=np.float64) + omega * b * delta) / omega
    t = special.owens_t(h, alpha)
    cdf, sf = special.ndtr(h) - 2 * t, special.ndtr(-h) + 2 * t
    left = cdf <= sf
    tail = np.where(left, cdf, sf)
    redo = tail < _OWENS_T_FLOOR
    with np.errstate(divide="ignore", invalid="ignore"):
        log_tail = np.log(tail)
    # P(Z >= h) = P(-Z <= -h), with -Z ~ SN(-α)
    log_tail[redo] = _log_left_tail(np.where(left, h, -h)[redo], np.where(left, alpha, -alpha)[redo])
    return np.minimum(0.0, (np.log(2) + log_tail) / np.log(10)), clamped


def _log_left_tail(h: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """
    ``log P(Z <= h)`` for ``Z ~ SN(α)`` and ``h`` in the left tail, by Gauss–Laguerre quadrature in log space.

    With ``f`` the density and ``λ = d/dh log f(h) > 0``, ``P(Z <= h) = f(h)/λ ∫ e^{-v} g(v) dv`` with
    ``g(v) = f(h - v/λ) e^v / f(h)``. ``log f`` is concave, so ``0 < g <= 1`` and the quadrature converges fast.
    """

    def log_f(x, a):
        return np.log(2) - 0.5 * x * x - 0.5 * np.log(2 * np.pi) + special.log_ndtr(a * x)

    ah = alpha * h
    lam = alpha * np.exp(-0.5 * ah * ah - 0.5 * np.log(2 * np.pi) - special.log_ndtr(ah)) - h
    lf0 = log_f(h, alpha)
    x = h[:, None] - _LAGUERRE_NODES / lam[:, None]
    g = np.exp(log_f(x, alpha[:, None]) - lf0[:, None] + _LAGUERRE_NODES)
    return lf0 - np.log(lam) + np.log(g @ _LAGUERRE_WEIGHTS)


def fold_change(
    sy: torch.Tensor,
    smu: torch.Tensor,
    syy: torch.Tensor | None = None,
    symu: torch.Tensor | None = None,
    smumu: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The fold change ``Σy / Σμ`` over a guide's cells and, given the second-order sums, SCEPTRE's standard error."""
    fc = sy / smu
    if syy is None:
        return fc, None
    assert symu is not None and smumu is not None
    return fc, (syy - 2 * fc * symu + fc**2 * smumu).clamp(min=0).sqrt() / smu


def pass_qc(
    rule: str,
    min_nonzero: int,
    n_k1: torch.Tensor,
    nnz_kg: torch.Tensor,
    ref_n_g: torch.Tensor,
    ref_nnz_g: torch.Tensor,
) -> torch.Tensor:
    """
    Pairwise QC, ``(K, G)``.

    * ``"invariant"`` (default): the guide and the reference each expect at least ``min_nonzero`` nonzero cells,
      at the pool's nonzero fraction. It depends on the pool only, which every permutation shares, so the test
      stays exact.
    * ``"observed"`` (SCEPTRE's): the guide and the reference each have at least ``min_nonzero`` nonzero cells. It
      depends on the guide's own outcome, which biases the null for sparse genes.
    """
    if rule == "observed":
        return (nnz_kg >= min_nonzero) & (ref_nnz_g >= min_nonzero)
    if rule == "invariant":
        frac = (nnz_kg + ref_nnz_g) / (n_k1 + ref_n_g)
        return (n_k1 * frac >= min_nonzero) & (ref_n_g * frac >= min_nonzero)
    raise ValueError(f"Unknown QC rule {rule!r}; expected 'invariant' or 'observed'.")
