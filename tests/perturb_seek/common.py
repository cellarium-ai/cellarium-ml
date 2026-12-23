# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

"""Simulated perturb-seq data, and training a model on it with Lightning, for the tests of perturb_seek."""

import lightning.pytorch as pl
import numpy as np
import torch
from lightning.pytorch.strategies import DDPStrategy

from cellarium.ml import CellariumModule
from cellarium.ml.models import CellariumModel, NegativeBinomialRegression
from cellarium.ml.utilities.data import collate_fn

N_CELL, N_GENE, N_GROUP = 600, 6, 4
VAR_NAMES_G = np.array([f"gene_{g}" for g in range(N_GENE)])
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
    """
    NB counts from the model, with gene 0 left with too few nonzero cells to be fit. Each cell has a group (guide)
    code in ``[0, N_GROUP]``, where ``N_GROUP`` is no group; with ``exclude``, some (group, gene) pairs are excluded.
    """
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
    data = {"x_ng": x_ng, "batch_index_n": batch_n, "group_index_n": rng.integers(N_GROUP + 1, size=N_CELL)}
    if n_log_covariates:
        data["log_covariates_nc"] = log_cov_nc.astype(np.float32)
    if n_covariates:
        data["covariates_nc"] = cov_nc.astype(np.float32)
    exclude_kg = rng.random((N_GROUP, N_GENE)) < 0.3 if exclude else None
    return {"data": data, "exclude_kg": exclude_kg}


def design(batch_n, n_batch, log_cov_nc, cov_nc) -> np.ndarray:
    """The dense design: one-hot batches, logged covariates, covariates."""
    return np.concatenate([np.eye(n_batch)[batch_n], np.log(log_cov_nc), cov_nc], 1)


def design_of(data: dict, n_batch: int) -> np.ndarray:
    """The dense design of the cells of simulated ``data``, in float64."""
    n = len(data["x_ng"])
    return design(
        data["batch_index_n"],
        n_batch,
        data.get("log_covariates_nc", np.ones((n, 0))).astype(np.float64),
        data.get("covariates_nc", np.zeros((n, 0))).astype(np.float64),
    )


def residuals_of(data: dict, fit_model: NegativeBinomialRegression) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The counts, means and score residuals of every cell of simulated ``data`` under ``fit_model``, in float64."""
    y = data["x_ng"].astype(np.float64)
    mu = np.exp(design_of(data, fit_model.n_batch) @ fit_model.beta_gd.numpy().T)
    return y, mu, (y - mu) / (1 + mu / fit_model.theta_g.numpy())


def train(model: CellariumModel, data: dict, devices: int = 1, **trainer_kwargs) -> pl.Trainer:
    """Train ``model`` on the cells of ``data`` (50 to a batch) with Lightning, on CPU devices."""
    loader = torch.utils.data.DataLoader(RowDataset(VAR_NAMES_G, **data), batch_size=50, collate_fn=collate_fn)
    trainer = pl.Trainer(
        barebones=True,
        accelerator="cpu",
        devices=devices,
        strategy=DDPStrategy(broadcast_buffers=False) if devices > 1 else "auto",  # type: ignore[arg-type]
        **trainer_kwargs,
    )
    trainer.fit(CellariumModule(model=model), train_dataloaders=loader)
    return trainer


def fit(n_batch: int, n_log_covariates: int, n_covariates: int, exclude: bool, devices: int = 1, **trainer_kwargs):
    """Simulate, then fit a :class:`NegativeBinomialRegression`, by default with the model's own ``max_epochs``."""
    sim = simulate(n_batch, n_log_covariates, n_covariates, exclude)
    model = NegativeBinomialRegression(
        VAR_NAMES_G,
        n_batch=n_batch,
        n_log_covariates=n_log_covariates,
        n_covariates=n_covariates,
        exclude_kg=sim["exclude_kg"],
        min_nonzero=MIN_NONZERO,
        tol=TOL,
    )
    trainer = train(model, sim["data"], devices, **({"max_epochs": model.max_epochs} | trainer_kwargs))
    return sim, model, trainer
