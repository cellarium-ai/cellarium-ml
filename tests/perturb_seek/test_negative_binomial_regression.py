# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

import os

import numpy as np
import pytest
from scipy import optimize, special

from tests.perturb_seek.common import MIN_NONZERO, N_CELL, N_GENE, N_GROUP, TOL, design_of, fit


def oracle(data: dict, n_batch: int, exclude_kg: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """A dense fit of each gene on its own: R's Poisson IRLS from y + 0.1, then θ as the root of its score."""
    n = N_CELL
    z_nd = design_of(data, n_batch)
    beta_gd = np.full((N_GENE, z_nd.shape[1]), np.nan)
    theta_g = np.full(N_GENE, np.nan)
    for g in range(N_GENE):
        y = data["x_ng"][:, g].astype(np.float64)
        keep = np.ones(n, dtype=bool)
        if exclude_kg is not None:
            k = data["group_index_n"]
            keep[k < N_GROUP] = ~exclude_kg[k[k < N_GROUP], g]
        y, z = y[keep], z_nd[keep]
        if (y > 0).sum() < MIN_NONZERO:
            continue

        def deviance(mu):
            return 2 * np.sum(np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0) - (y - mu))

        mu = y + 0.1
        dev_old = deviance(mu)
        for _ in range(50):
            w = mu
            beta = np.linalg.solve(z.T @ (w[:, None] * z), z.T @ (w * (np.log(mu) + (y - mu) / mu)))
            mu = np.exp(z @ beta)
            dev = deviance(mu)
            if abs(dev - dev_old) / (abs(dev) + 0.1) < TOL:
                break
            dev_old = dev
        beta_gd[g] = beta

        def score(phi):  # d loglik / dθ; a likelihood this flat needs its root, not a minimizer's tolerance
            t = np.exp(phi)
            r = (y + t) / (t + mu)
            return np.sum(special.digamma(y + t) - special.digamma(t) + np.log(t) + 1 - np.log(t + mu) - r)

        lo, hi = np.log(0.01), np.log(1000)
        phi = hi if score(hi) > 0 else lo if score(lo) < 0 else optimize.brentq(score, lo, hi, xtol=1e-12)
        theta_g[g] = np.exp(phi)
    return beta_gd, theta_g


@pytest.mark.parametrize(
    "n_batch,n_log_covariates,n_covariates,exclude",
    [(3, 2, 1, True), (1, 0, 0, False)],
    ids=["batches_covariates_exclusions", "intercept_only"],
)
def test_negative_binomial_regression_multi_device(
    n_batch: int, n_log_covariates: int, n_covariates: int, exclude: bool
):
    devices = int(os.environ.get("TEST_DEVICES", "1"))
    sim, model, trainer = fit(n_batch, n_log_covariates, n_covariates, exclude, devices)
    if trainer.global_rank != 0:
        return

    expected_beta, expected_theta = oracle(sim["data"], n_batch, sim["exclude_kg"])
    assert np.isnan(expected_theta[0])  # gene 0 is not fit
    np.testing.assert_allclose(model.beta_gd.numpy(), expected_beta, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(model.theta_g.numpy(), expected_theta, rtol=1e-6)
    assert model.converged_g.all() and model.theta_converged_g.all()


def test_max_epochs_too_small():
    with pytest.raises(ValueError, match="max_epochs"):
        fit(1, 0, 0, False, max_epochs=10)


def test_unfinished_fit():
    with pytest.raises(RuntimeError, match="before NegativeBinomialRegression finished"):
        fit(1, 0, 0, False, max_steps=30)  # ends on another limit, in IRLS
