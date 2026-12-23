# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

import os

import lightning.pytorch as pl
import numpy as np
import pytest
import torch
from lightning.pytorch.strategies import DDPStrategy
from scipy import optimize, special

from cellarium.ml import CellariumModule
from cellarium.ml.models import NegativeBinomialRegression
from cellarium.ml.utilities.data import collate_fn

N_CELL, N_GENE, N_GROUP = 600, 6, 4
MIN_NONZERO = 3
TOL = 1e-10


class RowDataset(torch.utils.data.Dataset):
    """Each item is one cell: a row of every per-cell array, plus the gene names."""

    def __init__(self, var_names_g: np.ndarray, **arrays: np.ndarray) -> None:
        self.var_names_g = var_names_g
        self.arrays = arrays

    def __len__(self) -> int:
        return len(self.arrays["x_ng"])

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        return {key: value[idx, None] for key, value in self.arrays.items()} | {"var_names_g": self.var_names_g}


def simulate(n_batch: int, n_log_covariates: int, n_covariates: int, exclude: bool) -> dict:
    """NB counts from the model, with gene 0 left with too few nonzero cells to be fit."""
    rng = np.random.default_rng(0)
    batch_n = rng.integers(n_batch, size=N_CELL)
    log_cov_nc = rng.lognormal(0, 0.4, size=(N_CELL, n_log_covariates))
    cov_nc = rng.normal(size=(N_CELL, n_covariates))
    z_nd = design(batch_n, n_batch, log_cov_nc, cov_nc)
    beta_gd = np.concatenate(
        [rng.uniform(-1, 2, size=(N_GENE, n_batch)), rng.normal(0, 0.4, size=(N_GENE, z_nd.shape[1] - n_batch))], 1
    )
    mu_ng = np.exp(z_nd @ beta_gd.T)
    theta_g = rng.uniform(0.5, 20, size=N_GENE)
    x_ng = rng.negative_binomial(theta_g, theta_g / (theta_g + mu_ng)).astype(np.float32)
    x_ng[:, 0] = 0
    x_ng[:2, 0] = 1  # 2 nonzero cells < MIN_NONZERO
    data = {"x_ng": x_ng, "batch_index_n": batch_n}
    if n_log_covariates:
        data["log_covariates_nc"] = log_cov_nc.astype(np.float32)
    if n_covariates:
        data["covariates_nc"] = cov_nc.astype(np.float32)
    exclude_kg = None
    if exclude:
        data["group_index_n"] = rng.integers(N_GROUP + 1, size=N_CELL)  # N_GROUP: in no group, always in the fit
        exclude_kg = rng.random((N_GROUP, N_GENE)) < 0.3
    return {"data": data, "exclude_kg": exclude_kg}


def design(batch_n, n_batch, log_cov_nc, cov_nc) -> np.ndarray:
    return np.concatenate([np.eye(n_batch)[batch_n], np.log(log_cov_nc), cov_nc], 1)


def oracle(data: dict, n_batch: int, exclude_kg: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """A dense fit of each gene on its own: R's Poisson IRLS from y + 0.1, then θ by scipy's bounded Brent search."""
    n = N_CELL
    z_nd = design(
        data["batch_index_n"],
        n_batch,
        data.get("log_covariates_nc", np.ones((n, 0))).astype(np.float64),
        data.get("covariates_nc", np.zeros((n, 0))).astype(np.float64),
    )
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


def fit(n_batch: int, n_log_covariates: int, n_covariates: int, exclude: bool, devices: int = 1, **trainer_kwargs):
    """Simulate, then fit the model with Lightning, by default with the model's own ``max_epochs``."""
    sim = simulate(n_batch, n_log_covariates, n_covariates, exclude)
    var_names_g = np.array([f"gene_{g}" for g in range(N_GENE)])
    loader = torch.utils.data.DataLoader(RowDataset(var_names_g, **sim["data"]), batch_size=50, collate_fn=collate_fn)
    model = NegativeBinomialRegression(
        var_names_g,
        n_batch=n_batch,
        n_log_covariates=n_log_covariates,
        n_covariates=n_covariates,
        exclude_kg=sim["exclude_kg"],
        min_nonzero=MIN_NONZERO,
        tol=TOL,
    )
    trainer = pl.Trainer(
        barebones=True,
        accelerator="cpu",
        devices=devices,
        strategy=DDPStrategy(broadcast_buffers=False) if devices > 1 else "auto",  # type: ignore[arg-type]
        **({"max_epochs": model.max_epochs} | trainer_kwargs),
    )
    trainer.fit(CellariumModule(model=model), train_dataloaders=loader)
    return sim, model, trainer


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
