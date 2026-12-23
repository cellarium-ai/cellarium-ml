# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

"""
Tier 2: tilted importance sampling
----------------------------------

The exact permutation tail of ``S = Σ a`` over a guide's cells, for the (guide, gene) pairs that tier 1 cannot
approximate well. Under the null, in each stratum ``h`` the guide's ``n_h`` cells are a uniformly random subset of
the stratum's pool of ``M_h`` cells (the guide's cells and the reference cells). The tail on the observed side
is estimated by importance sampling: subsets are drawn exactly with probability ∝ ``exp(s Σ a)``, tilted at the
double saddlepoint ``s`` (Booth & Butler 1990), and reweighted by the normalizing constants, which are elementary
symmetric polynomials of ``exp(s a)`` computed in log space. The estimate is unbiased for any tilt; the saddlepoint
makes its variance small, even far in the tail.

The work is batched over **blocks**, one per (pair, stratum) with guide cells in it: each block's pool cells are a
row of ``(B, M)`` arrays, padded with invalid cells. Everything runs in the dtype of the residuals (float32 by
decision), and the tail comes back as ``log10 p``, which does not underflow.
"""

import math

import numpy as np
import torch

_LN10 = math.log(10.0)


def route_to_tier2(
    log10_p: np.ndarray, skew: np.ndarray, log10_cutoff: float | np.ndarray, floor: float
) -> np.ndarray:
    """
    Which pairs tier 2 tests (decision 14): those with tier-1 ``p < max(2c, floor)`` and ``|skew| > 0.25``, those with
    ``p < 0.05`` and ``|skew| ≥ 0.5``, and every pair with ``p < 1e-6``. ``c`` is the BH cutoff of the pair's family
    on tier-1 p-values (``log10_cutoff``, one or one per pair; ``-inf`` if BH rejects nothing). NaN p-values (pairs
    that fail QC) are never routed.
    """
    bound = np.log10(np.maximum(2 * 10.0 ** np.asarray(log10_cutoff), floor))
    skew = np.abs(skew)
    with np.errstate(invalid="ignore"):
        return ((skew > 0.25) & (log10_p < bound)) | ((skew >= 0.5) & (log10_p < np.log10(0.05))) | (log10_p < -6)


def pool_blocks(
    tested_s: torch.Tensor,
    tested_start_p: torch.Tensor,
    tested_n_ph: torch.Tensor,
    reference_s: torch.Tensor,
    reference_start_p: torch.Tensor,
    reference_n_h: torch.Tensor,
    reference_group_m: torch.Tensor,
    excluded_pk: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    The input of :func:`tier2_log10_p` from gathered residuals: one block per (pair, stratum) with guide cells, its
    pool the pair's guide cells in the stratum and the stratum's reference cells.

    Args:
        tested_s: The residuals of the guide cells: pair ``p``'s from ``tested_start_p[p]`` on, by stratum, with
            ``tested_n_ph[p, h]`` in stratum ``h``.
        tested_start_p: See ``tested_s``.
        tested_n_ph: See ``tested_s``.
        reference_s: The residuals of the reference cells: pair ``p``'s (those of its gene) from
            ``reference_start_p[p]`` on, by stratum, with ``reference_n_h[h]`` in stratum ``h`` (the same cells for
            every gene).
        reference_start_p: See ``reference_s``.
        reference_n_h: See ``reference_s``.
        reference_group_m: The group of each reference cell, in their order within a gene's residuals.
        excluded_pk: Which groups are left out of the reference of each pair, if any are.

    Returns:
        ``a_bm``, ``valid_bm``, ``tested_bm`` and ``pair_b``.
    """
    pair_b, h_b = torch.nonzero(tested_n_ph > 0, as_tuple=True)
    n_b, ref_n_b = tested_n_ph[pair_b, h_b], reference_n_h[h_b]
    tested_off_b = tested_start_p[pair_b] + (tested_n_ph.cumsum(1) - tested_n_ph)[pair_b, h_b]
    ref_first_b = (reference_n_h.cumsum(0) - reference_n_h)[h_b]  # within a gene's residuals
    col_m = torch.arange(int((n_b + ref_n_b).max()) if len(n_b) else 0, device=tested_s.device)
    tested_bm = col_m < n_b.unsqueeze(1)
    valid_bm = col_m < (n_b + ref_n_b).unsqueeze(1)
    # the position of each reference cell within its gene's residuals (clamped where it is not a reference cell)
    ref_m_bm = (ref_first_b.unsqueeze(1) + col_m - n_b.unsqueeze(1)).clamp(0, max(len(reference_group_m) - 1, 0))
    a_bm = torch.where(
        tested_bm,
        tested_s[(tested_off_b.unsqueeze(1) + col_m).clamp(max=max(len(tested_s) - 1, 0))],
        reference_s[(reference_start_p[pair_b].unsqueeze(1) + ref_m_bm).clamp(max=max(len(reference_s) - 1, 0))],
    )
    if excluded_pk is not None:
        excluded_bm = excluded_pk[pair_b.unsqueeze(1), reference_group_m[ref_m_bm]]
        valid_bm = valid_bm & (tested_bm | ~excluded_bm)
    return a_bm, valid_bm, tested_bm, pair_b


def tier2_log10_p(
    a_bm: torch.Tensor,
    valid_bm: torch.Tensor,
    tested_bm: torch.Tensor,
    pair_b: torch.Tensor,
    n_pairs: int,
    n_samples: int = 2000,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Two-sided tier-2 ``log10 p`` of each pair, by tilted importance sampling.

    Args:
        a_bm: The residuals of each block's pool cells, ``(B, M)``.
        valid_bm: Which entries of ``a_bm`` are cells (the others are padding).
        tested_bm: Which cells are the guide's.
        pair_b: The pair of each block, in ``[0, n_pairs)``. Every pair needs at least one block.
        n_pairs: The number of pairs.
        n_samples: Draws per pair.
        generator: The random number generator (on the device of ``a_bm``).

    Returns:
        ``log10 p``, with ``p = min(1, 2 · tail)`` on the observed side of the permutation mean, and the relative
        standard error of the tail estimate, each ``(n_pairs,)``. Where no draw reaches the observed value, ``log10
        p`` is NaN and the relative error infinite.
    """
    a_bm = torch.where(valid_bm, a_bm, 0.0)
    n_b, m_b = tested_bm.sum(1), valid_bm.sum(1)
    keep = n_b > 0  # a stratum without guide cells adds nothing to S nor to its weights
    a_bm, valid_bm, n_b, m_b, pair_b = a_bm[keep], valid_bm[keep], n_b[keep], m_b[keep], pair_b[keep]
    tested_bm = tested_bm[keep]

    # the observed side: a lower tail is the upper tail of -a
    x_p = _per_pair((a_bm * tested_bm).sum(1), pair_b, n_pairs)
    mean_p = _per_pair(n_b.to(a_bm.dtype) * a_bm.sum(1) / m_b.to(a_bm.dtype), pair_b, n_pairs)
    sign_p = torch.where(x_p >= mean_p, 1.0, -1.0).to(a_bm.dtype)
    a_bm, x_p = a_bm * sign_p[pair_b].unsqueeze(1), x_p * sign_p

    s_p = saddlepoint_tilt(a_bm, valid_bm, n_b, m_b, pair_b, x_p, n_pairs)
    S_bd, log_w_bd = _tilted_draws(a_bm, valid_bm, n_b, m_b, s_p[pair_b], n_samples, generator)
    S_pd = torch.zeros(n_pairs, n_samples, dtype=a_bm.dtype, device=a_bm.device).index_add_(0, pair_b, S_bd)
    log_w_pd = torch.zeros_like(S_pd).index_add_(0, pair_b, log_w_bd)

    # the draws in the tail, up to rounding: a draw of the observed cells must count, whatever its summation order
    tol_p = torch.finfo(a_bm.dtype).eps * _per_pair(n_b * (a_bm.abs() * tested_bm).sum(1), pair_b, n_pairs)
    log_w_pd = torch.where(S_pd >= (x_p - tol_p).unsqueeze(1), log_w_pd, -math.inf)
    m_p = log_w_pd.max(1).values
    v_pd = torch.exp(log_w_pd - torch.where(m_p.isfinite(), m_p, 0.0).unsqueeze(1))
    mean_v, sd_v = v_pd.mean(1), v_pd.std(1)
    hits = m_p.isfinite()
    log_tail = torch.where(hits, m_p + mean_v.log(), torch.nan)
    rse = torch.where(hits, sd_v / math.sqrt(n_samples) / mean_v, math.inf)
    return ((math.log(2.0) + log_tail) / _LN10).clamp(max=0.0), rse


def _per_pair(values_b: torch.Tensor, pair_b: torch.Tensor, n_pairs: int) -> torch.Tensor:
    return torch.zeros(n_pairs, dtype=values_b.dtype, device=values_b.device).index_add_(0, pair_b, values_b)


def saddlepoint_tilt(
    a_bm: torch.Tensor,
    valid_bm: torch.Tensor,
    n_b: torch.Tensor,
    m_b: torch.Tensor,
    pair_b: torch.Tensor,
    x_p: torch.Tensor,
    n_pairs: int,
    max_iter: int = 100,
    rtol: float | None = None,
) -> torch.Tensor:
    """
    The double-saddlepoint tilt ``s`` of each pair: the solution of ``∂K/∂s = x``, ``∂K/∂t_b = n_b`` for

    .. math::

        K(s, t) = \\sum_b \\sum_{i \\in b} \\log(1 - π_b + π_b e^{s a_i + t_b}), \\quad π_b = n_b / M_b,

    the cumulant generating function of independent Bernoulli(π_b) cells, whose conditional law given ``n_b`` cells
    per block is the permutation null. Blocks whose pool is all guide cells are constant and are left out.

    The Hessian is an arrow matrix (a diagonal over the blocks, and the row and column of ``s``), so each damped
    Newton step is solved in closed form. A pair whose solve does not converge keeps its last tilt: importance
    sampling is unbiased for any tilt, so this costs variance only.

    Args:
        rtol: Convergence, relative to ``1 + |x|``. By default 1e-5 in float32 (its resolution) and 1e-10 in
            float64.

    Returns:
        ``s``, ``(n_pairs,)``.
    """
    dtype, device = a_bm.dtype, a_bm.device
    rtol = rtol if rtol is not None else (1e-5 if dtype == torch.float32 else 1e-10)
    free = n_b < m_b
    x_p = x_p - _per_pair((a_bm * valid_bm)[~free].sum(1), pair_b[~free], n_pairs)  # all of a full block is in S
    a_bm, valid_bm, n_b, m_b, pair_b = a_bm[free], valid_bm[free], n_b[free], m_b[free], pair_b[free]
    n_b, m_b = n_b.to(dtype), m_b.to(dtype)
    logit_pi_b = n_b.log() - (m_b - n_b).log()
    tiny = torch.finfo(dtype).tiny

    def gradient(s_p: torch.Tensor, t_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        p_bm = torch.sigmoid(s_p[pair_b].unsqueeze(1) * a_bm + (t_b + logit_pi_b).unsqueeze(1)) * valid_bm
        return _per_pair((a_bm * p_bm).sum(1), pair_b, n_pairs) - x_p, p_bm.sum(1) - n_b

    def norm(g_p: torch.Tensor, g_b: torch.Tensor) -> torch.Tensor:
        return g_p.abs().scatter_reduce(0, pair_b, g_b.abs(), "amax")

    s_p = torch.zeros(n_pairs, dtype=dtype, device=device)
    t_b = torch.zeros(len(n_b), dtype=dtype, device=device)
    for _ in range(max_iter):
        g_p, g_b = gradient(s_p, t_b)
        g_norm = norm(g_p, g_b)
        done = g_norm < rtol * (1 + x_p.abs())
        if bool(done.all()):
            break
        # the arrow Hessian: K_ss per pair, K_st and K_tt (diagonal) per block
        p_bm = torch.sigmoid(s_p[pair_b].unsqueeze(1) * a_bm + (t_b + logit_pi_b).unsqueeze(1)) * valid_bm
        v_bm = p_bm * (1 - p_bm)
        k_st, k_tt = (a_bm * v_bm).sum(1), (v_bm.sum(1)).clamp(min=tiny)
        k_ss = _per_pair((a_bm**2 * v_bm).sum(1), pair_b, n_pairs)
        schur_p = (k_ss - _per_pair(k_st**2 / k_tt, pair_b, n_pairs)).clamp(min=tiny)
        step_p = (g_p - _per_pair(k_st * g_b / k_tt, pair_b, n_pairs)) / schur_p
        step_b = (g_b - k_st * step_p[pair_b]) / k_tt
        # damped: halve the step of each pair until its gradient norm decreases; a pair with no such step stays
        lam_p = torch.ones_like(s_p)
        for _ in range(30):
            s_new, t_new = s_p - lam_p * step_p, t_b - lam_p[pair_b] * step_b
            better = (norm(*gradient(s_new, t_new)) < g_norm) & ~done
            if bool((better | done).all()):
                break
            lam_p = torch.where(better, lam_p, lam_p / 2)
        s_p, t_b = torch.where(better, s_new, s_p), torch.where(better[pair_b], t_new, t_b)
        if not bool(better.any()):
            break
    return s_p


def _tilted_draws(
    a_bm: torch.Tensor,
    valid_bm: torch.Tensor,
    n_b: torch.Tensor,
    m_b: torch.Tensor,
    s_b: torch.Tensor,
    n_samples: int,
    generator: torch.Generator | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Exact draws of ``n_b`` of each block's cells with probability ∝ ``Π exp(s a)``: the sum of each draw and its log
    importance weight, each ``(B, n_samples)``.

    With ``E_k(i) = e_k(w_i, ..., w_{M-1})``, the elementary symmetric polynomials of the weights from cell ``i`` on,
    when ``k`` cells are still to be taken from cell ``i`` on, the next one taken, ``j``, has
    ``P(j ≥ l) = E_k(l) / E_k(i)``. So it is found by inverse CDF, a binary search in the nonincreasing column
    ``log E_k(.)``: one uniform per cell taken, and the draws of a block are vectorized together. Padding cells have
    weight 0 and are never taken.
    """
    dtype, device = a_bm.dtype, a_bm.device
    B, M = a_bm.shape
    n_max = int(n_b.max()) if B else 0
    log_w_bm = torch.where(valid_bm, s_b.unsqueeze(1) * a_bm, -math.inf)
    # the backward table log E_k(i), built from the last cell (one row of i at a time, contiguous), then (b, k, i)
    table = torch.full((M + 1, B, n_max + 1), -math.inf, dtype=dtype, device=device)
    table[:, :, 0] = 0.0
    log_w_mb1 = log_w_bm.T.contiguous().unsqueeze(2)
    for i in range(M - 1, -1, -1):
        torch.logaddexp(table[i + 1, :, 1:], log_w_mb1[i] + table[i + 1, :, :-1], out=table[i, :, 1:])
    table = table.permute(1, 2, 0).contiguous()
    n, m = n_b.to(dtype), m_b.to(dtype)
    log_binom_b = torch.lgamma(m + 1) - torch.lgamma(n + 1) - torch.lgamma(m - n + 1)
    log_norm_b = table[torch.arange(B, device=device), n_b, 0] - log_binom_b

    # blocks sorted by n, largest first, so that the blocks still drawing at step t are a prefix
    order = torch.argsort(n_b, descending=True)
    table_o, a_o, n_o = table[order], a_bm[order], n_b[order]
    S_o = torch.zeros(B, n_samples, dtype=dtype, device=device)
    position = torch.zeros(B, n_samples, dtype=torch.long, device=device)
    for t in range(n_max):
        count = int((n_o > t).sum())
        column = table_o[torch.arange(count, device=device), n_o[:count] - t]  # log E_k(.), k = n - t
        log_u = torch.log1p(-torch.rand(count, n_samples, generator=generator, dtype=dtype, device=device))
        target = column.gather(1, position[:count]) + log_u
        taken = torch.searchsorted(-column, -target, right=True) - 1  # the last cell with log E_k ≥ target
        S_o[:count] += a_o[:count].gather(1, taken)
        position[:count] = taken + 1
    S_bd = torch.empty_like(S_o)
    S_bd[order] = S_o
    return S_bd, log_norm_b.unsqueeze(1) - s_b.unsqueeze(1) * S_bd
