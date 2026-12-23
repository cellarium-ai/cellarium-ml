# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

"""
Negative binomial null model
----------------------------

The per-gene null model of perturb_seek: ``log μ = β_batch[batch] + covariates · β_cov`` and an NB size θ.

The batch enters as one intercept per level (a one-hot block, no global intercept). This spans the same columns as
an intercept plus dummies for all levels but the first, so the fit and μ are the same, and the batch block of
ZᵀWZ is diagonal.

θ is the profile maximum-likelihood estimate given μ: the NB log-likelihood is evaluated on a log-spaced grid, and
the best grid point and its neighbours bracket a Newton search on φ = log θ.
"""

import math

import torch

THETA_BOUNDS = (0.01, 1000.0)


def cell_design(
    n_cells: int,
    batch_index_n: torch.Tensor | None,
    log_covariates_nc: torch.Tensor | None,
    covariates_nc: torch.Tensor | None,
    n_log_covariates: int,
    n_covariates: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    The cells' rows of the design: their batch codes (0 without batches) and their covariates
    ``[log(log_covariates), covariates]``, ``(n, C)`` in ``dtype``.

    Raises:
        ValueError: If a covariate matrix does not have the number of columns the model was made with.
    """
    parts = []
    for name, value, expected, fn in (
        ("log_covariates_nc", log_covariates_nc, n_log_covariates, torch.log),
        ("covariates_nc", covariates_nc, n_covariates, lambda v: v),
    ):
        value = None if value is None else value.reshape(n_cells, -1).to(dtype)
        got = 0 if value is None else value.shape[1]
        if got != expected:
            raise ValueError(f"{name} has {got} columns, but the model was made with {expected}.")
        if value is not None:
            parts.append(fn(value))
    covariates = torch.cat(parts, dim=1) if parts else torch.zeros(n_cells, 0, dtype=dtype, device=device)
    batch = torch.zeros(n_cells, dtype=torch.long, device=device) if batch_index_n is None else batch_index_n.long()
    return batch, covariates


def nb_mean(covariates_nc: torch.Tensor, batch_index_n: torch.Tensor, beta_gd: torch.Tensor) -> torch.Tensor:
    """
    The NB mean μ for every cell and gene.

    Args:
        covariates_nc: The cells' covariates (log-transformed where intended), ``(n, C)``.
        batch_index_n: The cells' batch codes, ``(n,)``.
        beta_gd: Coefficients, ``(G, H + C)``: the ``H`` batch intercepts, then the ``C`` covariate coefficients.

    Returns:
        μ, ``(n, G)``.
    """
    n_cov = covariates_nc.shape[1]
    eta_ng = beta_gd[:, : beta_gd.shape[1] - n_cov].T[batch_index_n]
    if n_cov:
        eta_ng = eta_ng + covariates_nc @ beta_gd[:, -n_cov:].T
    return eta_ng.exp()


def score_residual(x_ng: torch.Tensor, mu_ng: torch.Tensor, theta_g: torch.Tensor) -> torch.Tensor:
    """The NB score residual ``a = (x - μ) / (1 + μ/θ)``, SCEPTRE's test statistic summand."""
    return (x_ng - mu_ng) / (1 + mu_ng / theta_g)


def theta_log_grid(n_grid: int = 41, dtype: torch.dtype = torch.float64, device=None) -> torch.Tensor:
    """``n_grid`` log-spaced values of φ = log θ over :data:`THETA_BOUNDS`."""
    lo, hi = (math.log(b) for b in THETA_BOUNDS)
    return torch.linspace(lo, hi, n_grid, dtype=dtype, device=device)


def theta_loglik(
    x_ng: torch.Tensor, mu_ng: torch.Tensor, theta_g: torch.Tensor, weight_ng: torch.Tensor
) -> torch.Tensor:
    """The θ-dependent part of the weighted NB log-likelihood, summed over cells: ``(G,)``."""
    t = theta_g
    terms = torch.lgamma(x_ng + t) - torch.lgamma(t) + t * torch.log(t) - (x_ng + t) * torch.log(mu_ng + t)
    return (weight_ng * terms).sum(0)


def theta_log_derivatives(
    x_ng: torch.Tensor, mu_ng: torch.Tensor, theta_g: torch.Tensor, weight_ng: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The first and second derivatives of :func:`theta_loglik` in φ = log θ, each ``(G,)``."""
    t = theta_g
    r = (x_ng + t) / (t + mu_ng)
    d1 = torch.digamma(x_ng + t) - torch.digamma(t) + torch.log(t) + 1 - torch.log(t + mu_ng) - r
    d2 = torch.polygamma(1, x_ng + t) - torch.polygamma(1, t) + 1 / t - 2 / (t + mu_ng) + r / (t + mu_ng)
    s1, s2 = (weight_ng * d1).sum(0), (weight_ng * d2).sum(0)
    return t * s1, t * s1 + t * t * s2


def theta_bracket(grid: torch.Tensor, loglik_jg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Start of the Newton search: the best grid point per gene and its neighbours.

    Args:
        grid: The φ grid, ``(J,)``.
        loglik_jg: :func:`theta_loglik` at each grid point, ``(J, G)``.

    Returns:
        φ, lower and upper bracket, each ``(G,)``. At an end of the grid the bracket's outer side is that end.
    """
    i = loglik_jg.argmax(0)
    return grid[i], grid[(i - 1).clamp(min=0)], grid[(i + 1).clamp(max=len(grid) - 1)]


def theta_newton_update(
    phi: torch.Tensor,
    d1: torch.Tensor,
    d2: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    rtol: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    One bracketed Newton step on φ = log θ, given the derivatives at ``phi``.

    The bracket shrinks to the side where the likelihood increases. A step that is not an ascent step inside the
    bracket is replaced by bisection. A gene whose best grid point is an end of the range, with the likelihood still
    increasing beyond it, has its bracket collapse to that end, so θ is the bound.

    Returns:
        The new φ, lower and upper bracket, and whether each gene has converged (step or bracket below ``rtol``,
        which is relative in θ).
    """
    up = d1 > 0
    lo, hi = torch.where(up, phi, lo), torch.where(up, hi, phi)
    step = phi - d1 / d2
    new = torch.where((d2 < 0) & (step > lo) & (step < hi), step, (lo + hi) / 2)
    done = ((new - phi).abs() < rtol) | ((hi - lo) < rtol)
    return new, lo, hi, done
