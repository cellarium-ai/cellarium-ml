# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause


import scipy.sparse
import torch
from torch import nn

from cellarium.ml.utilities.data import sparse_values, sparse_with_values, to_torch_sparse_csr


class Log1p(nn.Module):
    """
    Log1p transform gene counts.

    .. math::

        y_{ng} = \\log(1 + x_{ng})
    """

    def forward(self, x_ng: torch.Tensor | scipy.sparse.spmatrix) -> dict[str, torch.Tensor]:
        """
        .. note::

            When used with :class:`~cellarium.ml.core.CellariumModule` or :class:`~cellarium.ml.core.CellariumPipeline`,
            ``x_ng`` key in the input dictionary will be overwritten with the log1p transformed values.

            ``log1p`` maps zero to zero, so a sparse ``x_ng`` stays sparse: the stored values of a sparse CSR or COO
            tensor are transformed, on its device, and the result has its layout. A scipy sparse matrix becomes a
            :class:`torch.sparse_csr_tensor` (see :func:`~cellarium.ml.utilities.data.to_torch_sparse_csr`). The
            input is not modified.

        Args:
            x_ng: Gene counts. A dense :class:`torch.Tensor`, a sparse CSR or COO :class:`torch.Tensor`, or a scipy
                sparse matrix.

        Returns:
            A dictionary with the following keys:

            - ``x_ng``: The log1p transformed gene counts.
        """
        if scipy.sparse.issparse(x_ng):
            x_ng = to_torch_sparse_csr(x_ng)
        assert isinstance(x_ng, torch.Tensor)
        if x_ng.layout in (torch.sparse_csr, torch.sparse_coo):
            return {"x_ng": sparse_with_values(x_ng, torch.log1p(sparse_values(x_ng)))}
        return {"x_ng": torch.log1p(x_ng)}

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"
