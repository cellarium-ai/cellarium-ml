# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

import lightning.pytorch as pl
import numpy as np
import torch
import torch.distributed as dist
from lightning.pytorch.strategies import DDPStrategy

from cellarium.ml.models.model import CellariumModel
from cellarium.ml.utilities.perturb_seek import (
    THETA_BOUNDS,
    nb_mean,
    theta_bracket,
    theta_log_derivatives,
    theta_log_grid,
    theta_loglik,
    theta_newton_update,
)
from cellarium.ml.utilities.testing import assert_arrays_equal, assert_columns_and_array_lengths_equal

IRLS, THETA_GRID, THETA_NEWTON, DONE = range(4)


class NegativeBinomialRegression(CellariumModel):
    """
    A negative binomial regression of each gene's counts on the cells' covariates, fit in passes over the cells.

    The model of gene ``g`` in cell ``i`` is ``y_ig ~ NB(μ_ig, θ_g)`` with

    .. math::

        \\log \\mu_{ig} = \\beta_{g,b(i)} + \\sum_c \\beta_{gc} z_{ic},

    one intercept per batch ``b(i)``, and covariates ``z = [log(log_covariates), covariates]``. It is fit as SCEPTRE
    fits its per-gene null model: ``β`` by Poisson IRLS (as R's ``glm.fit``, from its start ``η = log(y + 0.1)``),
    then ``θ`` by profile maximum likelihood given ``μ``. There is no NB refit of ``β``.

    Each epoch is one pass over the cells. The phase advances at the end of an epoch, and training stops once every
    gene has converged (no callback needed). The trainer's ``max_epochs`` must be at least :attr:`max_epochs`, and
    training must not end on another limit; both are checked.

    * **IRLS**, at most ``max_iter + 1`` epochs. Each accumulates the normal equations and the Poisson deviance at the
      current ``β``. A gene converges when its deviance changes by less than ``tol`` relative; it is then frozen.
    * **θ grid**, one epoch: the NB log-likelihood at 41 log-spaced ``θ`` in ``[0.01, 1000]``.
    * **θ Newton**, at most ``max_theta_iter`` epochs: bracketed Newton steps on ``log θ`` from the best grid point.

    One intercept per batch spans the same columns as an intercept plus dummies for all batches but one, so the fit is
    the same. It makes the batch block of :math:`Z^T W Z` diagonal, and the batch-by-covariate block a sum per batch:
    each cell and gene costs about ``C²`` instead of ``(H + C)²`` multiply-adds. The equations are solved by the Schur
    complement of the diagonal block. A batch with no cells in a gene's fit gets a coefficient of 0.

    The fit runs in float64: in float32 the IRLS and the θ likelihood lose too much precision. MPS has no float64,
    so there the fit must run on the CPU.

    Args:
        var_names_g: The names of the genes.
        n_batch: The number of batches (``batch_index_n`` in ``[0, n_batch)``); 1 without batches.
        n_log_covariates: The number of columns of ``log_covariates_nc``, which enter the model logged.
        n_covariates: The number of columns of ``covariates_nc``, which enter as they are.
        exclude_kg: Optional ``(K, G)`` booleans: the cells of group ``k`` (``group_index_n``) are left out of the fit
            of gene ``g`` where it is ``True``. Cells whose group is outside ``[0, K)`` are always in the fit.
        min_nonzero: Genes with fewer nonzero cells in their fit are not fit (``NaN``).
        max_iter: The maximum number of IRLS iterations.
        tol: IRLS convergence: ``|Δdeviance| / (|deviance| + 0.1) < tol``. R's ``glm.fit`` uses 1e-8.
        max_theta_iter: The maximum number of Newton steps for ``θ``.
        theta_rtol: Convergence of ``θ``, relative.
    """

    # results
    beta_gd: torch.Tensor  # (G, H + C): the H batch intercepts, then the C covariate coefficients
    theta_g: torch.Tensor
    n_nonzero_g: torch.Tensor  # nonzero cells in each gene's fit
    converged_g: torch.Tensor  # IRLS converged; also True for genes that are not fit, whose β and θ are NaN
    theta_converged_g: torch.Tensor
    # sums and state of the phases
    ztwz_hg: torch.Tensor
    ztwz_hcg: torch.Tensor
    ztwz_gcc: torch.Tensor
    ztwr_hg: torch.Tensor
    ztwr_gc: torch.Tensor
    deviance_g: torch.Tensor
    previous_deviance_g: torch.Tensor
    loglik_jg: torch.Tensor
    log_theta_g: torch.Tensor
    log_theta_lo_g: torch.Tensor
    log_theta_hi_g: torch.Tensor
    d1_g: torch.Tensor
    d2_g: torch.Tensor
    phase: torch.Tensor
    iteration: torch.Tensor
    exclude_kg: torch.Tensor

    def __init__(
        self,
        var_names_g: np.ndarray,
        n_batch: int = 1,
        n_log_covariates: int = 0,
        n_covariates: int = 0,
        exclude_kg: np.ndarray | None = None,
        min_nonzero: int = 1,
        max_iter: int = 50,
        tol: float = 1e-10,
        max_theta_iter: int = 60,
        theta_rtol: float = 1e-8,
    ) -> None:
        super().__init__()
        self.var_names_g = var_names_g
        self.n_batch = n_batch
        self.n_log_covariates = n_log_covariates
        self.n_covariates = n_covariates
        self.min_nonzero = max(min_nonzero, 1)
        self.max_iter = max_iter
        self.tol = tol
        self.max_theta_iter = max_theta_iter
        self.theta_rtol = theta_rtol
        G, H, C = len(var_names_g), n_batch, n_log_covariates + n_covariates
        self._exclude_kg = None if exclude_kg is None else np.asarray(exclude_kg, dtype=bool)
        if self._exclude_kg is not None and self._exclude_kg.shape[1] != G:
            raise ValueError(f"exclude_kg has {self._exclude_kg.shape[1]} genes, but there are {G}.")

        f64 = torch.float64
        shapes = {
            # the fit
            "beta_gd": (G, H + C),
            "theta_g": (G,),
            "n_nonzero_g": (G,),
            # IRLS: the blocks of Z^T W Z (batch diagonal, batch x covariate, covariate x covariate), Z^T W z, deviance
            "ztwz_hg": (H, G),
            "ztwz_hcg": (H, C, G),
            "ztwz_gcc": (G, C, C),
            "ztwr_hg": (H, G),
            "ztwr_gc": (G, C),
            "deviance_g": (G,),
            "previous_deviance_g": (G,),
            # θ: grid log-likelihoods, the Newton bracket and derivatives
            "loglik_jg": (len(theta_log_grid()), G),
            "log_theta_g": (G,),
            "log_theta_lo_g": (G,),
            "log_theta_hi_g": (G,),
            "d1_g": (G,),
            "d2_g": (G,),
        }
        for name, shape in shapes.items():
            self.register_buffer(name, torch.zeros(shape, dtype=f64))
        for name in ("converged_g", "theta_converged_g"):
            self.register_buffer(name, torch.zeros(G, dtype=torch.bool))
        self.register_buffer("phase", torch.zeros((), dtype=torch.int64))
        self.register_buffer("iteration", torch.zeros((), dtype=torch.int64))
        if self._exclude_kg is not None:
            self.register_buffer("exclude_kg", torch.zeros(self._exclude_kg.shape, dtype=torch.bool))

        # DDP requires at least one parameter with requires_grad=True even when no optimizer is used
        self._dummy_param = torch.nn.Parameter(torch.empty(()))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for buffer in self.buffers():
            buffer.zero_()
        if self._exclude_kg is not None:  # kept as an array, so that a model made on the meta device keeps it
            self.exclude_kg.copy_(torch.from_numpy(self._exclude_kg))
        self._dummy_param.data.zero_()

    @torch.no_grad()
    def forward(
        self,
        x_ng: torch.Tensor,
        var_names_g: np.ndarray,
        batch_index_n: torch.Tensor | None = None,
        log_covariates_nc: torch.Tensor | None = None,
        covariates_nc: torch.Tensor | None = None,
        group_index_n: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """
        Accumulate the sums of the current phase over a minibatch.

        Args:
            x_ng: Counts, dense.
            var_names_g: The names of the genes.
            batch_index_n: Each cell's batch, if ``n_batch > 1``.
            log_covariates_nc: The covariates that enter logged, if ``n_log_covariates > 0``.
            covariates_nc: The covariates that enter as they are, if ``n_covariates > 0``.
            group_index_n: Each cell's group, if ``exclude_kg`` is given.

        Returns:
            An empty dictionary.
        """
        assert_columns_and_array_lengths_equal("x_ng", x_ng, "var_names_g", var_names_g)
        assert_arrays_equal("var_names_g", var_names_g, "self.var_names_g", self.var_names_g)
        y = x_ng.to(torch.float64)
        z_nc = self._covariates(y, log_covariates_nc, covariates_nc)
        b_n = y.new_zeros(y.shape[0], dtype=torch.long) if batch_index_n is None else batch_index_n.long()
        w_ng = self._weights(y, group_index_n)
        phase = int(self.phase)

        if phase == IRLS:
            if int(self.iteration) == 0:  # R's start for the Poisson family
                mu = y + 0.1
                self.n_nonzero_g += (w_ng * (y > 0)).sum(0)
            else:
                mu = nb_mean(z_nc, b_n, self.beta_gd)
            eta = mu.log()
            ylogy = torch.where(y > 0, y * torch.log(y / mu), 0.0)
            self.deviance_g += 2 * (w_ng * (ylogy - (y - mu))).sum(0)
            w = w_ng * mu  # working weights
            wr = w * (eta + (y - mu) / mu)  # times the working response
            onehot_nh = torch.nn.functional.one_hot(b_n, self.n_batch).to(torch.float64)
            self.ztwz_hg += onehot_nh.T @ w
            self.ztwr_hg += onehot_nh.T @ wr
            self.ztwz_hcg += torch.einsum("nh,nc,ng->hcg", onehot_nh, z_nc, w)
            self.ztwz_gcc += torch.einsum("nc,nd,ng->gcd", z_nc, z_nc, w)
            self.ztwr_gc += wr.T @ z_nc
        elif phase in (THETA_GRID, THETA_NEWTON):
            mu = nb_mean(z_nc, b_n, self.beta_gd)
            if phase == THETA_GRID:
                for j, log_theta in enumerate(theta_log_grid(device=y.device)):
                    self.loglik_jg[j] += theta_loglik(y, mu, log_theta.exp(), w_ng)
            else:
                d1, d2 = theta_log_derivatives(y, mu, self.log_theta_g.exp(), w_ng)
                self.d1_g += d1
                self.d2_g += d2
        return {}

    def _covariates(
        self, y: torch.Tensor, log_covariates_nc: torch.Tensor | None, covariates_nc: torch.Tensor | None
    ) -> torch.Tensor:
        n, parts = y.shape[0], []
        for name, value, expected, fn in (
            ("log_covariates_nc", log_covariates_nc, self.n_log_covariates, torch.log),
            ("covariates_nc", covariates_nc, self.n_covariates, lambda v: v),
        ):
            got = 0 if value is None else value.reshape(n, -1).shape[1]
            if got != expected:
                raise ValueError(f"{name} has {got} columns, but the model was made with {expected}.")
            if value is not None:
                parts.append(fn(value.reshape(n, -1).to(torch.float64)))
        return torch.cat(parts, dim=1) if parts else y.new_zeros(n, 0)

    def _weights(self, y: torch.Tensor, group_index_n: torch.Tensor | None) -> torch.Tensor:
        if self._exclude_kg is None:
            return torch.ones_like(y)
        if group_index_n is None:
            raise ValueError("The model was made with exclude_kg, so the batches must have group_index_n.")
        K = self.exclude_kg.shape[0]
        k = group_index_n.long()
        excluded = torch.zeros_like(y, dtype=torch.bool)
        inside = k < K
        excluded[inside] = self.exclude_kg[k[inside]]
        return (~excluded).to(y.dtype)

    def _sums(self) -> list[torch.Tensor]:
        """The sums that the current phase accumulates, which are zeroed after each step."""
        phase = int(self.phase)
        if phase == IRLS:
            return [self.ztwz_hg, self.ztwz_hcg, self.ztwz_gcc, self.ztwr_hg, self.ztwr_gc, self.deviance_g]
        return [self.loglik_jg] if phase == THETA_GRID else [self.d1_g, self.d2_g]

    @property
    def max_epochs(self) -> int:
        """The most epochs the fit can take: ``max_iter + 1`` IRLS, one θ grid and ``max_theta_iter`` Newton epochs.
        The trainer's ``max_epochs`` must be at least this; the fit usually stops sooner."""
        return self.max_iter + 2 + self.max_theta_iter

    def on_train_start(self, trainer: pl.Trainer) -> None:
        """Checks that the trainer can run the whole fit, and that DDP leaves each device's sums alone."""
        if 0 <= trainer.max_epochs < self.max_epochs:  # -1: no limit
            raise ValueError(
                f"NegativeBinomialRegression can take up to {self.max_epochs} epochs, but the trainer's max_epochs is "
                f"{trainer.max_epochs}. Use the model's max_epochs."
            )
        if trainer.world_size > 1:
            if not isinstance(trainer.strategy, DDPStrategy):
                raise ValueError("NegativeBinomialRegression requires the DDP strategy.")
            if trainer.strategy._ddp_kwargs.get("broadcast_buffers") is not False:
                raise ValueError("NegativeBinomialRegression requires broadcast_buffers=False.")

    def on_train_end(self, trainer: pl.Trainer) -> None:
        """Checks that the fit finished: training can also end on another of the trainer's limits."""
        if int(self.phase) != DONE:
            raise RuntimeError(
                f"Training ended before NegativeBinomialRegression finished its fit (epoch {trainer.current_epoch}, "
                f"phase {int(self.phase)}). Check the trainer's limits: max_steps, max_time, limit_train_batches."
            )

    @torch.no_grad()
    def on_train_epoch_end(self, trainer: pl.Trainer) -> None:
        """Combine the sums of all devices, take the step of the current phase, and stop once every gene is done."""
        sums = self._sums()
        if trainer.world_size > 1:
            first = int(self.phase) == IRLS and int(self.iteration) == 0
            for s in sums + ([self.n_nonzero_g] if first else []):
                dist.all_reduce(s, op=dist.ReduceOp.SUM)
        {IRLS: self._irls_step, THETA_GRID: self._theta_start, THETA_NEWTON: self._theta_step}[int(self.phase)]()
        for s in sums:
            s.zero_()
        trainer.should_stop = int(self.phase) == DONE

    def _irls_step(self) -> None:
        if int(self.iteration) == 0:
            unfit = self.n_nonzero_g < self.min_nonzero
            self.converged_g |= unfit
            self.beta_gd[unfit] = torch.nan
        else:
            change = (self.deviance_g - self.previous_deviance_g).abs() / (self.deviance_g.abs() + 0.1)
            self.converged_g |= change < self.tol
        self.previous_deviance_g.copy_(self.deviance_g)
        if bool(self.converged_g.all()) or int(self.iteration) == self.max_iter:
            self._next_phase(THETA_GRID)
            return
        active = torch.nonzero(~self.converged_g).squeeze(1)
        self.beta_gd[active] = self._solve(active)
        self.iteration += 1

    def _solve(self, g: torch.Tensor) -> torch.Tensor:
        """The weighted least-squares coefficients of the genes ``g``, by the Schur complement of the diagonal batch
        block."""
        d_hg, b_hcg, r_hg = self.ztwz_hg[:, g], self.ztwz_hcg[..., g], self.ztwr_hg[:, g]
        inv_hg = torch.where(d_hg > 0, 1 / d_hg, 0.0)
        if b_hcg.shape[1]:
            schur_gcc = self.ztwz_gcc[g] - torch.einsum("hcg,hg,heg->gce", b_hcg, inv_hg, b_hcg)
            rhs_gc = self.ztwr_gc[g] - torch.einsum("hcg,hg,hg->gc", b_hcg, inv_hg, r_hg)
            beta_gc = torch.linalg.solve(schur_gcc, rhs_gc.unsqueeze(-1)).squeeze(-1)
            r_hg = r_hg - torch.einsum("hcg,gc->hg", b_hcg, beta_gc)
        else:
            beta_gc = self.ztwr_gc[g]
        return torch.cat([(inv_hg * r_hg).T, beta_gc], dim=1)

    def _theta_start(self) -> None:
        log_theta, lo, hi = theta_bracket(theta_log_grid(device=self.loglik_jg.device), self.loglik_jg)
        self.log_theta_g.copy_(log_theta)
        self.log_theta_lo_g.copy_(lo)
        self.log_theta_hi_g.copy_(hi)
        self.theta_converged_g.copy_(self.n_nonzero_g < self.min_nonzero)
        self._next_phase(THETA_NEWTON)

    def _theta_step(self) -> None:
        new, lo, hi, done = theta_newton_update(
            self.log_theta_g, self.d1_g, self.d2_g, self.log_theta_lo_g, self.log_theta_hi_g, self.theta_rtol
        )
        keep = self.theta_converged_g
        for buffer, value in ((self.log_theta_g, new), (self.log_theta_lo_g, lo), (self.log_theta_hi_g, hi)):
            buffer.copy_(torch.where(keep, buffer, value))
        self.theta_converged_g |= done
        self.iteration += 1
        if bool(self.theta_converged_g.all()) or int(self.iteration) == self.max_theta_iter:
            fit = self.n_nonzero_g >= self.min_nonzero
            self.theta_g.copy_(torch.where(fit, self.log_theta_g.exp().clamp(*THETA_BOUNDS), torch.nan))
            self._next_phase(DONE)

    def _next_phase(self, phase: int) -> None:
        self.phase.fill_(phase)
        self.iteration.zero_()
