# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import warnings
from typing import Literal

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import skmisc.loess
import torch
import torch.distributed as dist
from lightning.pytorch.strategies import DDPStrategy

from cellarium.ml.core.datamodule import CellariumAnnDataDataModule
from cellarium.ml.models.model import CellariumModel
from cellarium.ml.models.onepass_mean_var_std import GroupedMinibatch, OnePassMeanVarStd, SparseFormatCheck
from cellarium.ml.utilities.testing import (
    assert_arrays_equal,
    assert_columns_and_array_lengths_equal,
)


def _fit_loess_with_jitter(
    x: np.ndarray,
    y: np.ndarray,
    span: float,
    max_jitter: float = 1e-6,
    initial_jitter: float = 1e-18,
    seed: int = 0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    jitter = 0.0

    while jitter <= max_jitter:
        x_fit = x if jitter == 0 else x + rng.uniform(-jitter, jitter, size=x.shape[0])

        try:
            model = skmisc.loess.loess(x_fit, y, span=span, degree=2)
            model.fit()
            return model.outputs.fitted_values
        except ValueError:
            jitter = initial_jitter if jitter == 0 else jitter * 10

    raise ValueError(f"LOESS fit failed after retrying with jitter up to {max_jitter}.")


class HVGSeuratV3(CellariumModel):
    """
    Compute highly variable genes using the Seurat v3 method in two Lightning epochs, or in one if the per-batch
    means and variances of the counts are given (see ``onepass``).

    **Epoch 0** — streams data to accumulate the per-batch mean and variance of the counts, in a
    :class:`OnePassMeanVarStd` (``self.onepass``). Skipped if ``onepass`` or ``onepass_checkpoint`` gives them.

    Between epochs — fits a LOESS model of ``log10(var) ~ log10(mean)`` per batch
    to estimate a regularized standard deviation and per-cell clip value.

    **Epoch 1** — streams data again, clips counts per cell at the batch-level
    ``clip_val``, and accumulates the sum of squared deviations of the clipped counts from the batch mean.

    After epoch 1 (``on_train_epoch_end``) — computes normalized variance per
    batch, ranks genes, and writes ``self.hvg_dfs`` (and optionally a CSV
    file at ``output_path``).

    Both epochs use only sums of nonnegative terms (deviations from means), so the accumulators can be float32
    (see ``accumulator_dtype``) with little loss of accuracy.

    ``x_ng`` can be dense, or sparse (a CSR or COO tensor in canonical format, with no
    :class:`~cellarium.ml.transforms.Densify` in front of the model), which is much faster: both epochs then sum
    over the stored entries, and add the known contribution of the zeros (a zero is never clipped). See
    :class:`OnePassMeanVarStd`.

    The given statistics must be those of the raw counts that this model is trained on (with no transforms but
    :class:`~cellarium.ml.transforms.Densify` in front of it), of the same genes. They are per batch, with the same
    batches as this model, or, if this model has a single batch (``n_batch=1``), of any batches (which are then
    pooled). The model can not check what the statistics were computed from: statistics of normalized counts give
    wrong genes.

    The ``flavor`` argument controls how genes are ranked across batches when
    ``n_batch > 1``, matching the two multi-batch modes in Scanpy:

    * ``"seurat_v3"`` *(default)* — sorts by ``highly_variable_rank`` ascending first, then
      by ``highly_variable_nbatches`` descending as tiebreaker.  Genes with the
      lowest median rank across batches are preferred.  This matches Scanpy's
      ``flavor='seurat_v3'``.

    * ``"seurat_v3_paper"`` — sorts by ``highly_variable_nbatches``
      descending first, then by ``highly_variable_rank`` ascending as tiebreaker.
      Genes that are highly variable in more batches are preferred, regardless
      of their exact rank.  This matches Scanpy's ``flavor='seurat_v3_paper'``.

    Usage::

        model = HVGSeuratV3(var_names_g=gene_names, n_top_genes=2000, n_batch=4,
                            flavor="seurat_v3_paper", span=0.3)
        trainer = pl.Trainer(max_epochs=2)
        trainer.fit(module, datamodule)
        df = model.hvg_df  # pandas DataFrame, Scanpy-compatible columns

    Args:
        var_names_g: Array of gene names, length ``n_genes``.
        n_top_genes: Number of highly variable genes to select. Can be a list of ints
            to produce multiple gene sets in a single training run.
        n_batch: Number of batches (use 1 when no batch information is given).
        flavor: Multi-batch gene ranking strategy.  ``"seurat_v3_paper"`` (default)
            prioritises batch consistency; ``"seurat_v3"`` prioritises median rank.
        use_batch_key: Whether to expect a ``batch_index_n`` batch key in the dataloader output.
            If False, the model will ignore batch keys and treat all data as a single batch.
        span: LOESS span (fraction of data used per local fit).  Default 0.3.
        output_path: If given, the result DataFrame is written to this CSV filepath after training.
            (Ends with ``.csv``). If ``None``, no file is written, but you really want to
            write this output, as it would require manually calling _compute_hvg_df() later.
        batch_n_cell_minimum: Minimum number of cells required for a batch to be considered valid.
        n_batch_minimum: Minimum number of batches in which the gene is in n_top_genes highly variable
            for a gene to make the final list.
        accumulator_dtype: The dtype of the accumulators, ``"float64"`` (default) or ``"float32"``. Use
            ``"float32"`` on devices without float64 support (MPS).
        onepass: A trained :class:`OnePassMeanVarStd` of the raw counts (see above), whose statistics replace
            epoch 0. For use in Python; the command line passes ``onepass_checkpoint`` instead.
        onepass_checkpoint: The path of a checkpoint (local or remote) of a :class:`OnePassMeanVarStd` trained on the
            raw counts (see above), whose statistics replace epoch 0. It is read when the model is initialized
            for training.
        genes_included: The genes to select from (names among ``var_names_g``), as if the others were not in the
            data: the LOESS fit of each batch is of these genes only, and only they are ranked. The others are not
            highly variable, and have no rank or normalized variance (``NaN``). All of the genes by default.
    """

    _VALID_FLAVORS = frozenset({"seurat_v3", "seurat_v3_paper"})
    accepts_sparse_x_ng = True

    def __init__(
        self,
        var_names_g: np.ndarray,
        n_top_genes: int | list[int],
        n_batch: int = 1,
        flavor: Literal["seurat_v3", "seurat_v3_paper"] = "seurat_v3",
        use_batch_key: bool = False,
        span: float = 0.3,
        output_path: str | None = "hvg_seurat_v3_output.csv",
        batch_n_cell_minimum: int = 2,
        n_batch_minimum: int = 1,
        accumulator_dtype: Literal["float32", "float64"] = "float64",
        onepass: OnePassMeanVarStd | None = None,
        onepass_checkpoint: str | None = None,
        genes_included: list[str] | np.ndarray | None = None,
    ) -> None:
        super().__init__()
        if flavor not in self._VALID_FLAVORS:
            raise ValueError(f"flavor must be one of {sorted(self._VALID_FLAVORS)}, got {flavor!r}")
        if onepass is not None and onepass_checkpoint is not None:
            raise ValueError("Pass onepass or onepass_checkpoint, not both.")
        # the statistics of epoch 0 (this also checks accumulator_dtype)
        self.onepass = OnePassMeanVarStd(
            var_names_g=var_names_g,
            n_batch=n_batch,
            output_path=None,
            accumulator_dtype=accumulator_dtype,
        )
        self.accumulator_dtype = accumulator_dtype
        dtype = getattr(torch, accumulator_dtype)
        self.var_names_g = var_names_g
        n_vars = len(var_names_g)
        self.n_vars = n_vars
        if genes_included is None:
            self.included_g = np.ones(n_vars, dtype=bool)
        else:
            wanted = pd.Index(np.asarray(genes_included).astype(str))
            names = pd.Index(np.asarray(var_names_g).astype(str))
            unknown = wanted.difference(names)
            if len(unknown):
                raise ValueError(f"genes_included has names that are not genes, for example {unknown[:5].tolist()}.")
            self.included_g = np.asarray(names.isin(wanted), dtype=bool)
            if not self.included_g.any():
                raise ValueError("genes_included is empty.")
        if isinstance(n_top_genes, int):
            self.n_top_genes_list = [n_top_genes]
        else:
            self.n_top_genes_list = sorted(set(n_top_genes))
        self.n_batch = n_batch
        self.flavor = flavor
        self.use_batch_key = use_batch_key
        if use_batch_key and n_batch < 2:
            raise ValueError(
                "n_batch must be at least 2 when use_batch_key is True. This error may also be triggered "
                "if your dataloader is not providing the expected `batch_index_n` key: check your dataloader "
                "batch_keys and ensure `batch_index_n` is included when use_batch_key=True --"
                "data:"
                "  ..."
                "  batch_keys:"
                "    ..."
                "    batch_index_n:"
                "      attr: obs"
                "      key: my_categorical_batch_column"
                "      convert_fn: cellarium.ml.utilities.data.categories_to_codes"
            )
        self.span = span
        if (output_path is not None) and (not output_path.endswith(".csv")):
            raise ValueError("output_path must end with .csv")
        self.output_path = output_path
        self.batch_n_cell_minimum = batch_n_cell_minimum
        if n_batch_minimum > n_batch:
            raise ValueError(f"n_batch_minimum ({n_batch_minimum}) cannot exceed n_batch ({n_batch}).")
        self.n_batch_minimum = n_batch_minimum

        # the statistics of epoch 0 are given: they are in self.onepass from now on (onepass), or are read into it
        # when the model is initialized for training (onepass_checkpoint: the model may be built on the meta device,
        # and the checkpoint is not kept with the model's hyperparameters)
        self.onepass_checkpoint = onepass_checkpoint
        if onepass is not None:
            if self.onepass.x_mean_bg.device.type == "meta":
                raise ValueError(
                    "onepass can not be given to a model that is built on the meta device (as the command line "
                    "builds it): pass onepass_checkpoint instead."
                )
            self.onepass.load_moments_from(onepass)
        self._moments_given = onepass is not None or onepass_checkpoint is not None
        # the first phase of training: 0 accumulates the statistics of epoch 0, 1 those of epoch 1
        self._first_phase = 1 if self._moments_given else 0
        self._phase = self._first_phase

        # Set between epochs by on_train_epoch_end after epoch 0: shape (n_batch, n_vars)
        self.mean_bg: torch.Tensor
        self.clip_val_bg: torch.Tensor
        self.reg_std_bg: torch.Tensor
        self.register_buffer("mean_bg", torch.zeros(n_batch, n_vars, dtype=dtype))
        self.register_buffer("clip_val_bg", torch.zeros(n_batch, n_vars, dtype=dtype))
        self.register_buffer("reg_std_bg", torch.zeros(n_batch, n_vars, dtype=dtype))

        # Epoch-1 buffer: shape (n_batch, n_vars), the sum over cells of (clipped count - batch mean) ** 2
        self.clipped_sq_dev_sum_bg: torch.Tensor
        self.register_buffer("clipped_sq_dev_sum_bg", torch.zeros(n_batch, n_vars, dtype=dtype))
        # the format of sparse counts in epoch 1 (epoch 0 is checked by self.onepass)
        self.format_check = SparseFormatCheck(type(self).__name__)

        # Dummy parameter so Lightning treats this as a trainable module
        self._dummy_param = torch.nn.Parameter(torch.empty(()))
        self._dummy_param.data.zero_()

        self.hvg_dfs: dict[int, pd.DataFrame] | None = None

    def reset_parameters(self) -> None:
        if self.onepass_checkpoint is not None:
            self.onepass.load_moments_from(self._read_onepass_checkpoint(self.onepass_checkpoint))
        elif not self._moments_given:
            self.onepass.reset_parameters()
        # (statistics given as `onepass` were put in self.onepass when the model was built, and stay there)
        self.onepass.format_check.reset()
        self.format_check.reset()
        self.mean_bg.zero_()
        self.clip_val_bg.zero_()
        self.reg_std_bg.zero_()
        self.clipped_sq_dev_sum_bg.zero_()
        self._dummy_param.data.zero_()
        self._phase = self._first_phase

    @staticmethod
    def _read_onepass_checkpoint(path: str) -> OnePassMeanVarStd:
        from cellarium.ml.core.module import CellariumModule  # the core imports the models

        model = CellariumModule.load_from_checkpoint(path, map_location="cpu").model
        if not isinstance(model, OnePassMeanVarStd):
            raise TypeError(f"onepass_checkpoint {path} holds a {type(model).__name__}, not a OnePassMeanVarStd.")
        return model

    def on_train_epoch_start(self, trainer: pl.Trainer) -> None:
        """Cache the phase of training so forward() can branch on it."""
        self._phase = self._first_phase + trainer.current_epoch

    def forward(
        self,
        x_ng: torch.Tensor,
        var_names_g: np.ndarray,
        batch_index_n: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        assert_columns_and_array_lengths_equal("x_ng", x_ng, "var_names_g", var_names_g)
        assert_arrays_equal("var_names_g", var_names_g, "var_names_g", self.var_names_g)

        # help users avoid unintentional errors in configuring the use of batch_key
        if self.use_batch_key and (batch_index_n is None):
            raise ValueError(
                "batch_index_n is required when use_batch_key is True: add `batch_index_n` to your "
                "dataloader batch_keys."
            )
        if (not self.use_batch_key) and (batch_index_n is not None):
            raise ValueError(
                "batch_index_n was given but use_batch_key is False: either set use_batch_key=True or remove "
                "batch_index_n from your dataloader batch_keys."
            )

        if self._phase == 0:
            self.onepass(x_ng=x_ng, var_names_g=var_names_g, batch_index_n=batch_index_n)
        elif self._phase == 1:
            self._accumulate_epoch1(x_ng, batch_index_n)
        else:
            raise RuntimeError(
                f"HVGSeuratV3 trains for {2 - self._first_phase} epoch(s), but this is phase {self._phase}."
            )

        return {}

    def _accumulate_epoch1(self, x_ng: torch.Tensor, batch_index_n: torch.Tensor | None) -> None:
        """Add the squared deviations of the clipped counts from their batch's mean."""
        if x_ng.shape[0] == 0:
            return
        chunk = GroupedMinibatch(x_ng, batch_index_n, self.n_batch, self.clipped_sq_dev_sum_bg.dtype, self.format_check)
        mean_pg = self.mean_bg[chunk.present_p]
        clip_val_pg = self.clip_val_bg[chunk.present_p]
        dev = torch.minimum(chunk.values, chunk.at_values(clip_val_pg)) - chunk.at_values(mean_pg)
        # the clip values are nonnegative (or infinite), so a zero is not clipped
        sq_dev_pg = chunk.sum_squares_pg(dev, -mean_pg)
        self.clipped_sq_dev_sum_bg = self.clipped_sq_dev_sum_bg.index_add(0, chunk.present_p, sq_dev_pg)

    def on_train_start(self, trainer: pl.Trainer) -> None:
        """
        Validation: if in a distributed setting, use DDP with broadcast_buffers=False. With the statistics of
        epoch 0 given, fit the LOESS models now, as epoch 1 is the first.
        """
        if trainer.world_size > 1:
            if not isinstance(trainer.strategy, DDPStrategy):
                raise ValueError("HVGSeuratV3 requires the DDP strategy.")
            if trainer.strategy._ddp_kwargs.get("broadcast_buffers") is not False:
                raise ValueError("HVGSeuratV3 requires broadcast_buffers=False.")
        if self._first_phase == 1:
            self._finish_moments(trainer)

    def on_train_epoch_end(self, trainer: pl.Trainer) -> None:
        """Implement the two-step Seurat v3 HVG method using hooks at the end of first and second phases.
        After phase 0, combine the statistics of the processes and fit LOESS to set clip_val_bg and reg_std_bg.
        After phase 1, reduce buffers and compute hvg_df.
        """
        if self._phase == 0:
            self.onepass.format_check.raise_if_failed()
            if trainer.world_size > 1:
                self.onepass.merge_across_processes()
            self._finish_moments(trainer)
        elif self._phase == 1:
            self.format_check.raise_if_failed()
            self._finish_epoch1(trainer)

    def _finish_moments(self, trainer: pl.Trainer) -> None:
        """Fit LOESS to the statistics of epoch 0 (which every process has), and set clip_val_bg and reg_std_bg."""
        # 1. Rank 0: compute mean/var per batch; fit LOESS; set clip_val_bg and reg_std_bg
        if trainer.global_rank == 0:
            self._compute_clip_val()

        # 2. Broadcast mean_bg, clip_val_bg and reg_std_bg to all ranks so epoch-1 can use them
        if trainer.world_size > 1:
            dist.broadcast(self.mean_bg, src=0)
            dist.broadcast(self.clip_val_bg, src=0)
            dist.broadcast(self.reg_std_bg, src=0)

    def _compute_clip_val(self) -> None:
        # Default to +inf so any batch skipped below (N < batch_n_cell_minimum) acts as a no-op clip.
        self.clip_val_bg.fill_(float("inf"))
        n_vars = self.n_vars
        # the statistics are computed on the host in float64
        n_b, mean_bg, m2_bg = (tensor.cpu().numpy() for tensor in self.onepass.batch_moments())
        mean_bg, m2_bg = mean_bg.astype(np.float64), m2_bg.astype(np.float64)
        for b in range(self.n_batch):
            N = int(n_b[b])
            if N < self.batch_n_cell_minimum:
                continue
            mean_g = mean_bg[b]
            # Unbiased (sample) variance with Bessel's correction, matching Scanpy's correction=1
            var_g = m2_bg[b] / (N - 1)

            # the fit is of the genes that are included, as if the others were not in the data
            not_const = (var_g > 0) & self.included_g
            estimated_var = np.zeros(n_vars, dtype=np.float64)

            if not_const.any():
                x = np.log10(mean_g[not_const])
                y = np.log10(var_g[not_const])
                estimated_var[not_const] = _fit_loess_with_jitter(x, y, span=self.span)

            reg_std = np.sqrt(10**estimated_var)  # shape (n_vars,)
            clip_val = reg_std * np.sqrt(N) + mean_g
            clip_val[~self.included_g] = np.inf  # (their sums are not used)

            dtype, device = self.reg_std_bg.dtype, self.reg_std_bg.device
            self.mean_bg[b] = torch.as_tensor(mean_g, dtype=dtype, device=device)
            self.reg_std_bg[b] = torch.as_tensor(reg_std, dtype=dtype, device=device)
            self.clip_val_bg[b] = torch.as_tensor(clip_val, dtype=dtype, device=device)

    def _finish_epoch1(self, trainer: pl.Trainer) -> None:
        trainer.should_stop = True

        # 1. Reduce epoch-1 buffers to rank 0
        if trainer.world_size > 1:
            dist.reduce(self.clipped_sq_dev_sum_bg, dst=0, op=dist.ReduceOp.SUM)

        # 2. Rank 0: compute norm_var, rank, select top genes, build DataFrame and optionally save to CSV
        if trainer.global_rank == 0:
            # Retrieve adata.var annotation columns to enrich the output DataFrame.
            var_df: pd.DataFrame | None = None
            datamodule = getattr(trainer, "datamodule", None)
            if isinstance(datamodule, CellariumAnnDataDataModule):
                var_df = datamodule.dadc.var
            else:
                warnings.warn(
                    "HVGSeuratV3: trainer.datamodule is not a CellariumAnnDataDataModule; "
                    "adata.var annotations will not be added to the output DataFrame.",
                    UserWarning,
                    stacklevel=2,
                )
            self.hvg_dfs = {}
            for n in self.n_top_genes_list:
                df = self._compute_hvg_df(n_top_genes=n, var_df=var_df)
                self.hvg_dfs[n] = df
                if self.output_path is not None:
                    path = self.output_path.replace(".csv", f"__top{n}.csv")
                    self._save(df=df, output_path=path)

    def _compute_hvg_df(self, n_top_genes: int, var_df: pd.DataFrame | None = None) -> pd.DataFrame:
        n_vars = self.n_vars
        norm_gene_var_bg = np.zeros((self.n_batch, n_vars), dtype=np.float64)
        n_b = self.onepass.x_size_b.cpu().numpy()

        for b in range(self.n_batch):
            N = int(n_b[b])
            if N < self.batch_n_cell_minimum:
                continue
            reg_std_g = self.reg_std_bg[b].cpu().numpy().astype(np.float64)
            sq_dev_sum_g = self.clipped_sq_dev_sum_bg[b].cpu().numpy().astype(np.float64)

            denom_g = (N - 1) * reg_std_g**2
            with np.errstate(divide="ignore", invalid="ignore"):
                norm_gene_var_g = sq_dev_sum_g / denom_g
            norm_gene_var_g[np.isnan(norm_gene_var_g)] = 0.0
            norm_gene_var_bg[b] = norm_gene_var_g

        # Only rank over batches with sufficient data (N >= batch_n_cell_minimum); invalid batches
        # have norm_gene_vars == 0 and would otherwise pollute num_batches_high_var
        # and median_ranked with arbitrary rankings of equal values.
        valid_b = n_b >= self.batch_n_cell_minimum
        # only the included genes are ranked
        included_g = self.included_g
        norm_gene_vars_valid_vk = norm_gene_var_bg[valid_b][:, included_g]

        # Rank genes within each valid batch v
        # (genes with identical counts in a batch tie exactly; a stable sort breaks the tie by gene order, instead of
        # by whatever the unstable sort does with the rounding noise of the other genes)
        hvg_rank_vk = np.argsort(np.argsort(-norm_gene_vars_valid_vk, axis=1, kind="stable"), axis=1).astype(np.float32)
        num_batches_high_var_k = (hvg_rank_vk < n_top_genes).sum(axis=0).astype(int)
        hvg_rank_vk[hvg_rank_vk >= n_top_genes] = np.nan
        masked_hvg_rank_vk = np.ma.masked_invalid(hvg_rank_vk)
        median_hvg_rank_k = np.ma.median(masked_hvg_rank_vk, axis=0).filled(np.nan)

        # the genes that are not included have no rank, no normalized variance, and are high-variance in no batch
        num_batches_high_var_v = np.zeros(n_vars, dtype=int)
        num_batches_high_var_v[included_g] = num_batches_high_var_k
        median_hvg_rank_g = np.full(n_vars, np.nan, dtype=median_hvg_rank_k.dtype)
        median_hvg_rank_g[included_g] = median_hvg_rank_k
        variances_norm_g = np.full(n_vars, np.nan)
        variances_norm_g[included_g] = norm_gene_vars_valid_vk.mean(axis=0)

        df = pd.DataFrame(
            index=pd.Index(self.var_names_g, name="gene"),
            data={
                "highly_variable_nbatches": num_batches_high_var_v,
                "highly_variable_rank": median_hvg_rank_g,
                "variances_norm": variances_norm_g,
            },
        )

        # Use integer-position sort so duplicate gene names don't cause
        # df.loc to mark more than n_top_genes rows as highly variable.
        rank_vals_g = df["highly_variable_rank"].fillna(np.inf).values
        nbatches_vals_g = df["highly_variable_nbatches"].values
        # np.lexsort: LAST key = primary sort key.
        if self.flavor == "seurat_v3":
            # Primary: rank ascending; tiebreaker: nbatches descending.
            sort_positions_g = np.lexsort((-nbatches_vals_g, rank_vals_g))
        else:  # seurat_v3_paper
            # Primary: nbatches descending; tiebreaker: rank ascending.
            sort_positions_g = np.lexsort((rank_vals_g, -nbatches_vals_g))
        eligible_g = (df["highly_variable_nbatches"].values >= self.n_batch_minimum) & included_g
        eligible_in_sort_order_g = sort_positions_g[eligible_g[sort_positions_g]]
        hvg_flags = np.zeros(len(df), dtype=bool)
        hvg_flags[eligible_in_sort_order_g[:n_top_genes]] = True
        df["highly_variable"] = hvg_flags

        if self.n_batch == 1:
            df = df.drop(columns=["highly_variable_nbatches"])

        # Append any extra columns from adata.var (e.g. gene_id, gene_name).
        # df.index values are var_names_g; var_df.index is adata.var_names.
        # pandas .join() aligns on label values, so index *name* differences
        # are harmless, and genes absent from var_df receive NaN.
        if var_df is not None:
            extra_cols = var_df.columns.difference(df.columns)
            if len(extra_cols) > 0:
                df = df.join(var_df[extra_cols], how="left")

        df = df.iloc[sort_positions_g]  # reorder rows by rank
        return df

    def _save(self, df: pd.DataFrame, output_path: str) -> None:
        df.to_csv(output_path)
        hvg_df = df[df["highly_variable"]]
        hvg_df.to_csv(output_path.replace(".csv", "__hvg_only.csv"), index=True, header=True)
