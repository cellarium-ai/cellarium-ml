# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

import itertools

import numpy as np
import pytest
import torch
from scipy import optimize, special

from cellarium.ml.utilities import perturb_seek as ps

DTYPES = [torch.float64, torch.float32]

# a pair's strata: (pool residuals, which of them are the guide's cells)
Strata = list[tuple[np.ndarray, np.ndarray]]


def as_blocks(pairs: list[Strata], dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The padded block arrays of :func:`tier2_log10_p`, with junk in the padding, shuffled among the cells."""
    rng = np.random.default_rng(1)
    rows = [(p, a, tested) for p, strata in enumerate(pairs) for a, tested in strata]
    width = max(len(a) for _, a, _ in rows) + 3
    a_bm = np.full((len(rows), width), 1e3)
    valid_bm, tested_bm = np.zeros((2, len(rows), width), dtype=bool)
    for b, (_, a, tested) in enumerate(rows):
        cols = rng.permutation(width)[: len(a)]
        a_bm[b, cols], valid_bm[b, cols], tested_bm[b, cols] = a, True, tested
    pair_b = torch.tensor([p for p, _, _ in rows])
    return torch.tensor(a_bm, dtype=dtype), torch.tensor(valid_bm), torch.tensor(tested_bm), pair_b


def observed_side(strata: Strata) -> tuple[float, int]:
    x = sum(a[tested].sum() for a, tested in strata)
    mean = sum(tested.sum() * a.mean() for a, tested in strata)
    return x, 1 if x >= mean else -1


def enumerated_log10_p(strata: Strata) -> float:
    """Two-sided log10 p by enumerating every combination of the guide's cells across the strata."""
    x, sign = observed_side(strata)
    sums = np.zeros(1)
    for a, tested in strata:
        per_stratum = [sum(c) for c in itertools.combinations(sign * a, tested.sum())]
        sums = np.add.outer(sums, per_stratum).ravel()
    return np.log10(min(1.0, 2 * float(np.mean(sums >= sign * x - 1e-9 * (1 + abs(x))))))


def lattice_log10_p(strata: Strata) -> float:
    """Two-sided log10 p for nonnegative integer residuals on the upper side, by counting the subsets of each sum."""
    x, sign = observed_side(strata)
    assert sign == 1
    counts = np.ones(1)
    for a, tested in strata:
        a, n = a.astype(int), int(tested.sum())
        by_size = np.zeros((n + 1, a.sum() + 1))  # subsets by size and sum, one cell at a time
        by_size[0, 0] = 1
        for v in a:
            by_size[1:, v:] = by_size[1:, v:] + by_size[:-1, : by_size.shape[1] - v]
        counts = np.convolve(counts, by_size[n])
    return np.log10(min(1.0, 2 * counts[int(x) :].sum() / counts.sum()))


def check_against(exact: list[float], log10_p: torch.Tensor, rse: torch.Tensor) -> None:
    ratio = 10.0 ** (log10_p.double().numpy() - np.array(exact))
    error = rse.double().numpy()
    assert (error < 0.1).all()
    np.testing.assert_array_less(np.abs(ratio - 1), 5 * error + 1e-3)


@pytest.mark.parametrize("dtype", DTYPES)
def test_tier2_matches_enumeration(dtype: torch.dtype):
    rng = np.random.default_rng(0)
    pairs = []
    for choice in ["random", "random", "top", "top", "bottom", "top_but_one"]:
        strata = []
        for m, n in [(10, 3), (12, 4), (3, 3), (5, 0)]:  # a stratum all guide cells, and one with none
            a = rng.gamma(0.5, 2.0, size=m) - 1.0
            order = {"random": rng.permutation(m), "top": np.argsort(-a), "bottom": np.argsort(a)}.get(
                choice, np.r_[np.argsort(-a)[1:], np.argsort(-a)[:1]]
            )
            tested = np.zeros(m, dtype=bool)
            tested[order[:n]] = True
            strata.append((a, tested))
        pairs.append(strata)

    log10_p, rse = ps.tier2_log10_p(
        *as_blocks(pairs, dtype), n_pairs=len(pairs), n_samples=4000, generator=torch.Generator().manual_seed(0)
    )
    assert log10_p.dtype == rse.dtype == dtype
    check_against([enumerated_log10_p(strata) for strata in pairs], log10_p, rse)


@pytest.mark.parametrize("dtype", DTYPES)
def test_tier2_matches_a_lattice_in_the_deep_tail(dtype: torch.dtype):
    rng = np.random.default_rng(2)
    pairs = []
    for top in [15, 13, 10]:  # the guide's cells: the top ones and the rest at random
        strata = []
        for m, n in [(60, 15), (40, 8)]:
            a = rng.integers(0, 7, size=m).astype(float)  # many ties, whose sums are exact in float32
            order, k = np.argsort(-a), min(top, n)
            tested = np.zeros(m, dtype=bool)
            tested[np.r_[order[:k], rng.permutation(order[top:])[: n - k]]] = True
            strata.append((a, tested))
        pairs.append(strata)

    log10_p, rse = ps.tier2_log10_p(
        *as_blocks(pairs, dtype), n_pairs=len(pairs), n_samples=4000, generator=torch.Generator().manual_seed(0)
    )
    exact = [lattice_log10_p(strata) for strata in pairs]
    assert max(exact) < -8
    check_against(exact, log10_p, rse)


def test_saddlepoint_tilt_solves_the_saddlepoint_equations():
    rng = np.random.default_rng(3)
    sizes = [(30, 5), (20, 12), (25, 1)]
    pools = [rng.gamma(0.5, 2.0, size=m) - 1.0 for m, _ in sizes]
    mean = sum(n * pool.mean() for pool, (_, n) in zip(pools, sizes))
    x = mean + 0.6 * (sum(np.sort(pool)[-n:].sum() for pool, (_, n) in zip(pools, sizes)) - mean)

    def equations(st: np.ndarray) -> np.ndarray:
        s, t = st[0], st[1:]
        p = [special.expit(s * pool + t_b + special.logit(n / m)) for pool, t_b, (m, n) in zip(pools, t, sizes)]
        return np.r_[
            sum(pool @ p_b for pool, p_b in zip(pools, p)) - x, [p_b.sum() - n for p_b, (_, n) in zip(p, sizes)]
        ]

    solution = optimize.fsolve(equations, np.zeros(1 + len(sizes)), xtol=1e-13)
    assert np.abs(equations(solution)).max() < 1e-9
    strata = [(pool, np.zeros(m, dtype=bool)) for pool, (m, _) in zip(pools, sizes)]
    a_bm, valid_bm, _, pair_b = as_blocks([strata], torch.float64)
    n_b, x_p = torch.tensor([n for _, n in sizes]), torch.tensor([x], dtype=torch.float64)
    s = ps.saddlepoint_tilt(torch.where(valid_bm, a_bm, 0.0), valid_bm, n_b, valid_bm.sum(1), pair_b, x_p, 1)
    np.testing.assert_allclose(s.numpy(), solution[:1], rtol=1e-8)


def test_tier2_without_a_hit_is_nan():
    rng = np.random.default_rng(4)
    pairs = []
    for _ in range(40):
        a = rng.normal(size=30)
        tested = np.zeros(30, dtype=bool)
        tested[:6] = True  # at random: the tilted draws reach the observed sum about half of the time
        pairs.append([(a, tested)])
    log10_p, rse = ps.tier2_log10_p(
        *as_blocks(pairs, torch.float64), n_pairs=len(pairs), n_samples=2, generator=torch.Generator().manual_seed(0)
    )
    missed = log10_p.isnan()
    assert missed.any() and not missed.all()
    assert (rse[missed] == torch.inf).all() and rse[~missed].isfinite().all()
