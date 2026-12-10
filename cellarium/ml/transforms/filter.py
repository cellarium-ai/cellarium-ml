# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

import warnings
from collections.abc import Callable, Sequence
from functools import cache
from typing import Any

import numpy as np
import scipy.sparse
import torch
from torch import nn

from cellarium.ml.utilities.data import (
    sparse_rows_cols_values,
    sparse_tensor_to_scipy_csr,
    to_torch_sparse_coo,
    to_torch_sparse_csr,
)
from cellarium.ml.utilities.testing import (
    assert_columns_and_array_lengths_equal,
)


class Filter(nn.Module):
    """
    Filter gene counts by a list of features.

    When ``ordering=False``, the output columns follow the order genes appear in the input
    ``var_names_g``:

    .. math::

        \\mathrm{mask}_g = \\mathrm{feature}_g \\in \\mathrm{filter\\_list}

        y_{ng} = x_{ng}[:, \\mathrm{mask}_g]

    When ``ordering=True`` (default), the output columns follow the order of :attr:`filter_list`:

    .. math::

        y_{ng} = x_{ng}[:, \\sigma(\\mathrm{filter\\_list})]

    where :math:`\\sigma` maps each entry in :attr:`filter_list` to its column index in the input.

    Args:
        filter_list:
            A list of features to filter by.
        ordering:
            If ``True`` (default), output columns are ordered to match :attr:`filter_list`.
            If ``False``, output columns follow the order genes appear in the input ``var_names_g``.
            Use ``ordering=True`` when running inference on data with a different gene ordering
            than seen during training.
        allow_missing:
            If ``True``, genes in :attr:`filter_list` that are absent from the input are
            zero-filled in the output. Requires ``ordering=True``. If ``False`` (default),
            all genes in :attr:`filter_list` must be present in the input.
    """

    def __init__(self, filter_list: Sequence[str], ordering: bool = True, allow_missing: bool = False) -> None:
        super().__init__()
        self.filter_list = np.array(filter_list)
        if len(self.filter_list) == 0:
            raise ValueError(f"`filter_list` must not be empty. Got {self.filter_list}")
        if allow_missing and not ordering:
            raise ValueError("`allow_missing=True` requires `ordering=True`.")
        self.ordering = ordering
        self.allow_missing = allow_missing

    @cache
    def filter(
        self, var_names_g: tuple
    ) -> (
        np.ndarray[Any, np.dtype[np.intp]]
        | tuple[np.ndarray[Any, np.dtype[np.intp]], np.ndarray[Any, np.dtype[np.intp]]]
    ):
        """
        Args:
            var_names_g: The list of the variable names in the input data.

        Returns:
            When ``ordering=False``: a 1-D array of source indices in input order.

            When ``ordering=True`` and ``allow_missing=False``: a 1-D array of source indices
            ordered to match :attr:`filter_list`.

            When ``ordering=True`` and ``allow_missing=True``: a tuple
            ``(src_indices, out_indices)`` where ``src_indices`` indexes columns in
            ``var_names_g`` and ``out_indices`` gives the corresponding destination column in
            the output (which always has ``len(filter_list)`` columns).
        """
        if not self.ordering:
            mask = np.isin(var_names_g, self.filter_list)
            if not np.any(mask):
                raise AssertionError("No features in `var_names_g` matched the `filter_list`")
            return np.where(mask)[0]

        # ordering=True: iterate over filter_list to enforce its order in the output.
        var_names_index = {name: idx for idx, name in enumerate(var_names_g)}
        src_indices: list[int] = []
        out_indices: list[int] = []
        missing: list[str] = []
        for out_idx, gene in enumerate(self.filter_list):
            if gene in var_names_index:
                src_indices.append(var_names_index[gene])
                out_indices.append(out_idx)
            else:
                missing.append(gene)

        if not src_indices:
            raise AssertionError("No features in `var_names_g` matched the `filter_list`")
        if missing and not self.allow_missing:
            raise AssertionError(f"The following features in `filter_list` were not found in `var_names_g`: {missing}")

        src_indices_ordered = np.array(src_indices, dtype=np.intp)
        if self.allow_missing:
            return src_indices_ordered, np.array(out_indices, dtype=np.intp)
        return src_indices_ordered

    def forward(
        self, x_ng: torch.Tensor | scipy.sparse.spmatrix, var_names_g: np.ndarray
    ) -> dict[str, torch.Tensor | np.ndarray]:
        """
        .. note::

            When used with :class:`~cellarium.ml.core.CellariumModule` or :class:`~cellarium.ml.core.CellariumPipeline`,
            ``x_ng`` and ``var_names_g`` keys in the input dictionary will be overwritten with the filtered values.

            When ``x_ng`` is a :class:`scipy.sparse.spmatrix` (e.g. when this transform is used as a
            ``cpu_transform`` operating on data from
            :func:`~cellarium.ml.utilities.data.keep_sparse`), a CPU
            :class:`torch.sparse_csr_tensor` (e.g. from
            :func:`~cellarium.ml.utilities.data.to_torch_sparse_csr`), or a CPU
            :class:`torch.sparse_coo_tensor` (e.g. from
            :func:`~cellarium.ml.utilities.data.to_torch_sparse_coo`, used on the ``mps``
            accelerator since it has no sparse CSR support), column filtering is performed with
            scipy (torch has no efficient sparse column indexing) and the result is returned in
            the same torch sparse layout it arrived in (CSR stays CSR, COO stays COO; plain scipy
            input becomes CSR).  The ``allow_missing=True`` path always returns a dense
            :class:`torch.Tensor`.

        Args:
            x_ng:
                Gene counts.  A dense :class:`torch.Tensor`, a scipy sparse matrix, or a CPU
                :class:`torch.sparse_csr_tensor` or :class:`torch.sparse_coo_tensor`.
            var_names_g:
                The list of the variable names in the input data.

        Returns:
            A dictionary with the following keys:

            - ``x_ng``: Gene counts filtered (and reordered if ``ordering=True``) to match
              :attr:`filter_list`. Shape ``(n, len(filter_list))`` when ``ordering=True``,
              otherwise ``(n, num_matched)``.
            - ``var_names_g``: Gene names corresponding to the output columns.
        """
        if scipy.sparse.issparse(x_ng):
            return self._forward_sparse(x_ng, var_names_g, to_torch_sparse_fn=to_torch_sparse_csr)

        if isinstance(x_ng, torch.Tensor) and x_ng.layout in (torch.sparse_csr, torch.sparse_coo):
            if x_ng.device.type != "cpu":
                return self._forward_torch_sparse(x_ng, var_names_g)
            # Torch has no efficient column indexing for sparse tensors; delegate to scipy, which does (CSR is a
            # zero-copy view; scipy's coo_matrix has no column indexing, so COO is converted to CSR for the filtering).
            # The output has the layout the input arrived in: COO is the only sparse layout the mps accelerator
            # (the source of COO x_ng) can hold.
            to_torch_sparse_fn = to_torch_sparse_csr if x_ng.layout == torch.sparse_csr else to_torch_sparse_coo
            return self._forward_sparse(
                sparse_tensor_to_scipy_csr(x_ng), var_names_g, to_torch_sparse_fn=to_torch_sparse_fn
            )

        assert_columns_and_array_lengths_equal("x_ng", x_ng, "var_names_g", var_names_g)

        result = self.filter(tuple(var_names_g.tolist()))

        if self.allow_missing:
            src_indices, out_indices = result
            assert isinstance(src_indices, np.ndarray) and isinstance(out_indices, np.ndarray)
            x_out = torch.zeros(x_ng.shape[0], len(self.filter_list), dtype=x_ng.dtype, device=x_ng.device)
            x_out[:, out_indices] = x_ng[:, src_indices]
            x_ng = x_out
            var_names_g = self.filter_list.copy()
        elif self.ordering:
            assert isinstance(result, np.ndarray)
            x_ng = x_ng[:, result]
            var_names_g = self.filter_list.copy()
        else:
            assert isinstance(result, np.ndarray)
            ndx = torch.arange(x_ng.shape[0])
            x_ng = x_ng[ndx[:, None], result]
            var_names_g = var_names_g[result]

        return {"x_ng": x_ng, "var_names_g": var_names_g}

    def _forward_sparse(
        self,
        x_ng: scipy.sparse.spmatrix,
        var_names_g: np.ndarray,
        to_torch_sparse_fn: Callable[[scipy.sparse.spmatrix], torch.Tensor],
    ) -> dict[str, torch.Tensor | np.ndarray]:
        """
        Sparse-input path for :meth:`forward`.

        Filters columns using scipy (no dense allocation for the full gene set), then converts
        the result to a torch sparse tensor via ``to_torch_sparse_fn`` (CSR or COO, matching
        the layout ``x_ng`` arrived in) so that dataloader workers can place it in shared memory
        for zero-copy transfer to the main process.

        The ``allow_missing=True`` path densifies after filtering because zero-fill semantics
        require allocating the full output width.
        """
        if x_ng.shape[1] != len(var_names_g):
            raise ValueError(
                f"The number of `x_ng` columns must match the `var_names_g` length. "
                f"Got {x_ng.shape[1]} != {len(var_names_g)}"
            )

        result = self.filter(tuple(var_names_g.tolist()))

        if self.allow_missing:
            src_indices, out_indices = result
            assert isinstance(src_indices, np.ndarray) and isinstance(out_indices, np.ndarray)
            # Column selection with scipy avoids densifying the full gene set.
            x_filtered = np.asarray(x_ng[:, src_indices].todense(), dtype=np.float32)
            x_out = torch.zeros(x_ng.shape[0], len(self.filter_list), dtype=torch.float32)
            x_out[:, out_indices] = torch.from_numpy(x_filtered)
            return {"x_ng": x_out, "var_names_g": self.filter_list.copy()}
        elif self.ordering:
            assert isinstance(result, np.ndarray)
            return {
                "x_ng": to_torch_sparse_fn(x_ng[:, result]),
                "var_names_g": self.filter_list.copy(),
            }
        else:
            assert isinstance(result, np.ndarray)
            return {
                "x_ng": to_torch_sparse_fn(x_ng[:, result]),
                "var_names_g": var_names_g[result],
            }

    def _forward_torch_sparse(
        self, x_ng: torch.Tensor, var_names_g: np.ndarray
    ) -> dict[str, torch.Tensor | np.ndarray]:
        """
        Sparse-tensor path for :meth:`forward` on an accelerator (where scipy can not reach the data): the stored
        entries of the kept columns are renumbered to their output columns, on the device, and the result has the
        layout of ``x_ng``, in canonical order (the columns of each row increasing). The ``allow_missing=True`` path
        densifies, as on the CPU.
        """
        if self.allow_missing:
            return self.forward(x_ng.to_dense(), var_names_g)
        if x_ng.shape[1] != len(var_names_g):
            raise ValueError(
                f"The number of `x_ng` columns must match the `var_names_g` length. "
                f"Got {x_ng.shape[1]} != {len(var_names_g)}"
            )
        source = self.filter(tuple(var_names_g.tolist()))
        assert isinstance(source, np.ndarray)
        n_rows, n_out, device = x_ng.shape[0], len(source), x_ng.device
        output_column_of = torch.full((x_ng.shape[1],), -1, dtype=torch.long, device=device)
        output_column_of[torch.as_tensor(source, dtype=torch.long, device=device)] = torch.arange(n_out, device=device)
        row, col, values = sparse_rows_cols_values(x_ng)
        new_col = output_column_of[col.long()]
        kept = new_col >= 0
        row, new_col, values = row[kept], new_col[kept], values[kept]
        if np.any(np.diff(source) < 0):  # the columns are reordered: put the entries of each row in column order
            order = torch.argsort(row * n_out + new_col)
            row, new_col, values = row[order], new_col[order], values[order]
        with warnings.catch_warnings(), torch.sparse.check_sparse_tensor_invariants(False):
            warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state")
            if x_ng.layout == torch.sparse_csr:
                crow = torch.zeros(n_rows + 1, dtype=torch.long, device=device)
                crow[1:] = torch.cumsum(torch.bincount(row, minlength=n_rows), dim=0)
                index_dtype = x_ng.col_indices().dtype
                out = torch.sparse_csr_tensor(
                    crow.to(index_dtype), new_col.to(index_dtype), values, size=(n_rows, n_out)
                )
            else:
                out = torch.sparse_coo_tensor(
                    torch.stack([row, new_col]), values, size=(n_rows, n_out), is_coalesced=True
                )
        names = self.filter_list.copy() if self.ordering else var_names_g[source]
        return {"x_ng": out, "var_names_g": names}

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"filter_list={self.filter_list}, "
            f"ordering={self.ordering}, "
            f"allow_missing={self.allow_missing})"
        )
