# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

import itertools

import numpy as np
import pytest
import torch
from scipy import integrate, optimize, special, stats

from cellarium.ml.utilities import perturb_seek as ps


def enumerated_moments(pools: list[np.ndarray], sizes: list[int]) -> tuple[float, float, float]:
    """Mean, variance and third central moment of the sum of independent uniform subsets, one per stratum, by
    enumerating every combination of subsets."""
    per_stratum = [[sum(c) for c in itertools.combinations(pool, n)] for pool, n in zip(pools, sizes)]
    sums = np.array([sum(s) for s in itertools.product(*per_stratum)])
    d = sums - sums.mean()
    return sums.mean(), (d**2).mean(), (d**3).mean()


def test_permutation_moments_match_enumeration():
    rng = np.random.default_rng(0)
    pool = rng.gamma(0.5, 2.0, size=7) - 1.0
    for n in range(8):
        expected = enumerated_moments([pool], [n])
        got = ps.permutation_moments(
            *(torch.tensor(float(v), dtype=torch.float64) for v in (n, 7, pool.sum(), (pool**2).sum(), (pool**3).sum()))
        )
        np.testing.assert_allclose([float(g) for g in got], expected, atol=1e-10)


def test_tier1_statistics_match_enumeration():
    """Two strata and two genes with different reference sizes (as with exclusions). The guide's cells in each
    stratum have the same values, so spreading its totals over strata (the hybrid sums) is exact."""
    rng = np.random.default_rng(1)
    guide = rng.normal(size=(2, 2))  # (cells per stratum, genes)
    ref_sizes = np.array([[4, 3], [5, 4]])  # (stratum, gene)
    refs = [[rng.normal(size=ref_sizes[h, g]) for g in range(2)] for h in range(2)]
    n_kh = torch.tensor([[2.0, 2.0]], dtype=torch.float64)
    sums_kg = tuple(torch.tensor(2 * (guide**p).sum(0, keepdims=True)) for p in (1, 2, 3))
    ref_sums_hg = tuple(
        torch.tensor([[(refs[h][g] ** p).sum() for g in range(2)] for h in range(2)]) for p in (1, 2, 3)
    )
    T, skew = ps.tier1_statistics(n_kh, sums_kg, torch.tensor(ref_sizes, dtype=torch.float64), ref_sums_hg)
    for g in range(2):
        pools = [np.concatenate([guide[:, g], refs[h][g]]) for h in range(2)]
        mean, var, third = enumerated_moments(pools, [2, 2])
        np.testing.assert_allclose(float(T[0, g]), (2 * guide[:, g].sum() - mean) / np.sqrt(var), rtol=1e-10)
        np.testing.assert_allclose(float(skew[0, g]), third / var**1.5, rtol=1e-8, atol=1e-12)


def test_tier1_statistics_empty_stratum_and_no_variance():
    n_kh = torch.tensor([[0.0, 3.0], [2.0, 0.0]], dtype=torch.float64)
    sums_kg = tuple(torch.ones(2, 1, dtype=torch.float64) for _ in range(3))
    ref_sums_hg = tuple(torch.zeros(2, 1, dtype=torch.float64) for _ in range(3))
    ref_n_hg = torch.tensor([[5.0], [0.0]], dtype=torch.float64)
    T, _ = ps.tier1_statistics(n_kh, sums_kg, ref_n_hg, ref_sums_hg)
    # row 0 sits in a stratum with no reference cells: S is fixed; row 1 has a pool of 7
    assert torch.isnan(T[0, 0]) and torch.isfinite(T[1, 0])


def standardized_skewnorm(a: float):
    """scipy's skew-normal with shape ``a``, shifted and scaled to mean 0 and sd 1, and its skewness."""
    mean, var, skew = (float(v) for v in stats.skewnorm.stats(a, moments="mvs"))
    return stats.skewnorm(a, loc=-mean / np.sqrt(var), scale=1 / np.sqrt(var)), skew


@pytest.mark.parametrize("a", [-8.0, -2.0, -0.5, -0.05, 0.0, 0.3, 1.0, 4.0])
def test_skew_normal_log10_p_matches_scipy(a):
    dist, skew = standardized_skewnorm(a)
    T = np.linspace(-20, 20, 81)
    log10_p, clamped = ps.skew_normal_log10_p(T, np.full_like(T, skew))
    expected = np.minimum(1, 2 * np.minimum(dist.cdf(T), dist.sf(T)))
    keep = expected > 1e-12  # beyond, scipy's numerical integration of the light tail drifts (~1e-3 at 1e-240)
    np.testing.assert_allclose(10 ** log10_p[keep], expected[keep], rtol=1e-6)
    assert not clamped.any()


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("a", [-8.0, -0.5, 0.0, 0.3, 4.0])
def test_skew_normal_log10_p_tails_beyond_float64(a, side):
    """Both tails, down to 1e-1000, against adaptive quadrature of the density scaled by its value at the point (an
    independent method). This covers the light tail, where Owen's T cancels, and p-values below float64's range."""
    dist, skew = standardized_skewnorm(a)
    s = 1 if side == "left" else -1  # P(Z >= z) = P(-Z <= -z), with -Z ~ SN(-a): mirror the tail to the left
    loc, scale = dist.kwds["loc"], dist.kwds["scale"]

    def log_f(t):
        return np.log(2) + stats.norm.logpdf(t) + special.log_ndtr(s * a * t)

    T = -s * np.linspace(3, 80, 3000)
    log10_p, _ = ps.skew_normal_log10_p(T, np.full_like(T, skew))
    tail = np.flatnonzero((log10_p > -1000) & (log10_p < -6))  # where the quadrature replaces Owen's T
    pick = tail[np.linspace(0, len(tail) - 1, 20).astype(int)]
    expected = []
    for h in s * (T[pick] - loc) / scale:
        lam = -h + s * a * np.exp(stats.norm.logpdf(s * a * h) - special.log_ndtr(s * a * h))  # decay rate below h
        val, _ = integrate.quad(lambda t: np.exp(log_f(t) - log_f(h)), h - 50 / lam, h, epsabs=0, epsrel=1e-12)
        expected.append((np.log(2) + log_f(h) + np.log(val)) / np.log(10))
    np.testing.assert_allclose(log10_p[pick], expected, rtol=1e-9)


def test_skew_normal_log10_p_clamps():
    log10_p, clamped = ps.skew_normal_log10_p(np.array([0.5, 0.5]), np.array([0.5, 1.5]))
    assert list(clamped) == [False, True] and np.isfinite(log10_p).all()


def test_bh_matches_scipy():
    rng = np.random.default_rng(2)
    # with a NaN (not a test) and a p-value of 1e-400, below float64's range: 0 as p, -400 as log10 p
    log10_p = np.log10(np.concatenate([rng.uniform(size=900), rng.uniform(0, 1e-3, size=100)]))
    log10_p = np.append(log10_p, [np.nan, -400])
    rng.shuffle(log10_p)
    p = 10**log10_p
    tested = ~np.isnan(p)
    expected = np.zeros(len(p), dtype=bool)
    expected[tested] = stats.false_discovery_control(p[tested]) <= 0.1
    np.testing.assert_array_equal(ps.bh(log10_p, 0.1), expected)
    # the cutoff from the p-values <= alpha alone, as read back from disk
    m = int(tested.sum())
    assert ps.bh_cutoff(log10_p[tested & (p <= 0.1)], m, 0.1) == ps.bh_cutoff(log10_p[tested], m, 0.1)
    assert not ps.bh(np.log10([0.5, 0.9]), 0.1).any()


def test_theta_profile_matches_scipy():
    """The grid + bracketed Newton search, run as the null-model fit runs it, against a dense maximisation."""
    rng = np.random.default_rng(3)
    n, thetas = 4000, np.array([0.3, 2.0, 30.0])
    mu = rng.gamma(2.0, 1.0, size=(n, 1)) * np.array([1.0, 3.0, 0.5, 2.0])
    x = rng.negative_binomial(thetas, thetas / (thetas + mu[:, :3])).astype(float)
    # the last gene is underdispersed (binomial): the likelihood increases with θ, so θ is the upper bound
    x = np.concatenate([x, rng.binomial(50, mu[:, 3:] / 50)], axis=1)
    thetas = np.append(thetas, np.inf)
    w = (rng.uniform(size=(n, len(thetas))) < 0.9).astype(float)
    X, MU, W = (torch.tensor(v) for v in (x, mu, w))

    grid = ps.theta_log_grid()
    loglik = torch.stack([ps.theta_loglik(X, MU, phi.exp(), W) for phi in grid])
    phi, lo, hi = ps.theta_bracket(grid, loglik)
    for _ in range(60):
        d1, d2 = ps.theta_log_derivatives(X, MU, phi.exp(), W)
        phi, lo, hi, done = ps.theta_newton_update(phi, d1, d2, lo, hi)
        if bool(done.all()):
            break
    theta = phi.exp().numpy()

    for g in range(len(thetas)):

        def neg_loglik(log_t, g=g):
            t = np.exp(log_t)
            y, m = x[:, g], mu[:, g]
            terms = special.gammaln(y + t) - special.gammaln(t) + t * np.log(t) - (y + t) * np.log(m + t)
            return -(w[:, g] * terms).sum()

        bounds = np.log(ps.THETA_BOUNDS)
        best = optimize.minimize_scalar(neg_loglik, bounds=bounds, method="bounded", options={"xatol": 1e-10}).x
        np.testing.assert_allclose(theta[g], np.exp(best), rtol=1e-4)
    assert theta[-1] == pytest.approx(ps.THETA_BOUNDS[1])


def test_nb_mean_matches_dense_design():
    rng = np.random.default_rng(4)
    n, H, C, G = 50, 3, 2, 4
    batch = torch.tensor(rng.integers(0, H, size=n))
    cov = torch.tensor(rng.normal(size=(n, C)))
    beta = torch.tensor(rng.normal(size=(G, H + C)))
    Z = torch.cat([torch.nn.functional.one_hot(batch, H).double(), cov], dim=1)
    torch.testing.assert_close(ps.nb_mean(cov, batch, beta), (Z @ beta.T).exp())
    torch.testing.assert_close(ps.nb_mean(cov[:, :0], batch, beta[:, :H]), (Z[:, :H] @ beta[:, :H].T).exp())


def test_fold_change_matches_direct():
    rng = np.random.default_rng(5)
    y, mu = rng.poisson(3.0, size=(30, 2)).astype(float), rng.uniform(1, 4, size=(30, 2))
    sums = [torch.tensor(v.sum(0)) for v in (y, mu, y * y, y * mu, mu * mu)]
    fc, se = ps.fold_change(*sums)
    fc_direct = y.sum(0) / mu.sum(0)
    np.testing.assert_allclose(fc.numpy(), fc_direct)
    assert se is not None
    np.testing.assert_allclose(se.numpy(), np.sqrt(((y - fc_direct * mu) ** 2).sum(0)) / mu.sum(0))
    assert ps.fold_change(*sums[:2])[1] is None


def test_pass_qc_rules():
    n_k1 = torch.tensor([[10.0], [100.0]])
    nnz_kg = torch.tensor([[1.0], [8.0]])
    ref_n, ref_nnz = torch.tensor([1000.0]), torch.tensor([100.0])
    # invariant: expected nonzeros at the pool's fraction (101/1010 and 108/1100) for the guide and the reference
    assert ps.pass_qc("invariant", 7, n_k1, nnz_kg, ref_n, ref_nnz).flatten().tolist() == [False, True]
    assert ps.pass_qc("observed", 7, n_k1, nnz_kg, ref_n, ref_nnz).flatten().tolist() == [False, True]
    with pytest.raises(ValueError):
        ps.pass_qc("other", 7, n_k1, nnz_kg, ref_n, ref_nnz)
