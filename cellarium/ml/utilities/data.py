# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

"""
Data utilities
--------------

This module contains helper functions for data loading and processing.
"""

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from operator import attrgetter
from typing import Any, cast

import numpy as np
import pandas as pd
import scipy
import scipy.sparse
import torch
from anndata import AnnData
from torch.utils._pytree import tree_map


@dataclass
class AnnDataField:
    """
    Helper class for accessing fields of an AnnData-like object.

    Example::

        >>> from cellarium.ml.data import DistributedAnnDataCollection
        >>> from cellarium.ml.utilities.data import AnnDataField, densify

        >>> dadc = DistributedAnnDataCollection(
        ...     "gs://bucket-name/folder/adata{000..005}.h5ad",
        ...     shard_size=10_000,
        ...     max_cache_size=2)

        >>> adata = dadc[:100]
        >>> field_X = AnnDataField(attr="X", convert_fn=densify)
        >>> X = field_X(adata)  # densify(adata.X)

        >>> field_total_mrna_umis = AnnDataField(attr="obs", key="total_mrna_umis")
        >>> total_mrna_umis = field_total_mrna_umis(adata)  # np.asarray(adata.obs["total_mrna_umis"])

    Args:
        attr:
            The attribute of the AnnData-like object to access.
        key:
            The key of the attribute to access. If ``None``, the entire attribute is returned.
        convert_fn:
            A function to apply to the attribute before returning it.
            If ``None``, :func:`np.asarray` is used.
    """

    attr: str
    key: list[str] | str | None = None
    convert_fn: Callable[[Any], np.ndarray] | None = None

    def __call__(self, adata: AnnData) -> np.ndarray:
        value = attrgetter(self.attr)(adata)
        if self.key is not None:
            value = value[self.key]

        if self.convert_fn is not None:
            value = self.convert_fn(value)
        else:
            value = np.asarray(value)

        return value


def convert_to_tensor_or_array(
    value: np.ndarray | scipy.sparse.spmatrix | torch.Tensor | pd.Series,
) -> np.ndarray | torch.Tensor:
    if isinstance(value, pd.Series):
        value = value.to_numpy()  # oom without this potentially because copying clears the reference
    if isinstance(value, torch.Tensor) or scipy.sparse.issparse(value):
        return value
    if np.issubdtype(value.dtype, np.str_) or np.issubdtype(value.dtype, np.object_):
        return value
    return torch.tensor(value, device="cpu")


def collate_fn(
    batch: list[dict[str, dict[str, np.ndarray] | np.ndarray]],
) -> dict[str, dict[str, np.ndarray | torch.Tensor] | np.ndarray | torch.Tensor]:
    """
    Collate function for the ``DataLoader``. This function assumes that the batch is a list of
    dictionaries, where each dictionary has the same keys. If the key ends with ``_g`` or
    ``_categories``, the value of that key is checked to be the same across all dictionaries in the
    batch and then taken from the first dictionary. Otherwise, the value of that key is concatenated
    along the first dimension.  Then the values which are not strings are converted to
    a :class:`torch.Tensor` and returned in a dictionary.

    Args:
        batch: List of dictionaries.

    Returns:
        Dictionary with the same keys as the input dictionaries, but with values concatenated along
        the batch dimension.
    """
    keys = batch[0].keys()
    collated_batch: dict[str, dict[str, np.ndarray] | np.ndarray] = {}
    if len(batch) > 1 and not all(keys == data.keys() for data in batch[1:]):
        raise ValueError("All dictionaries in the batch must have the same keys.")
    for key in keys:
        if key.endswith("_g") or key.endswith("_categories"):
            # Check that all values are the same
            if len(batch) > 1:
                if not all(np.array_equal(batch[0][key], data[key]) for data in batch[1:]):  # type: ignore[arg-type]
                    raise ValueError(f"All dictionaries in the batch must have the same {key}.")
            # If so, just take the first one
            value = batch[0][key]
        elif isinstance(batch[0][key], dict):
            subkeys = batch[0][key].keys()  # type: ignore[union-attr]
            if len(batch) > 1 and not all(subkeys == data[key].keys() for data in batch[1:]):  # type: ignore[union-attr]
                raise ValueError(f"All '{key}' sub-dictionaries in the batch must have the same subkeys.")
            value = {subkey: np.concatenate([data[key][subkey] for data in batch], axis=0) for subkey in subkeys}
        elif scipy.sparse.issparse(batch[0][key]):
            value = scipy.sparse.vstack([data[key] for data in batch]) if len(batch) > 1 else batch[0][key]
        elif isinstance(batch[0][key], torch.Tensor):
            # Sparse CSR tensors cannot be passed to np.concatenate. Since IterableDataset
            # always yields complete batches (len == 1 here), a direct passthrough is safe.
            # For the rare len > 1 dense case, fall back to torch.cat.
            if len(batch) == 1:
                value = batch[0][key]
            else:
                value = torch.cat(  # type: ignore[assignment]
                    [cast(torch.Tensor, data[key]) for data in batch],
                    dim=0,
                )
        else:
            value = np.concatenate([data[key] for data in batch], axis=0)

        collated_batch[key] = value

    return tree_map(convert_to_tensor_or_array, collated_batch)


def densify(x: scipy.sparse.csr_matrix) -> np.ndarray:
    """
    Convert a sparse matrix to a dense matrix.

    Args:
        x: Sparse matrix.

    Returns:
        Dense matrix.
    """
    return x.toarray()


def series_to_str_list(x: pd.Series) -> list[str]:
    """
    Convert a pandas Series of strings to a list of strings.
    Args:
        x: Pandas Series object.

    Returns:
        List of strings.
    """
    return x.astype(str).to_list()


def read_indexed_csv_as_dataframe(file_path: str) -> pd.DataFrame:
    """
    Read a CSV file into a pandas DataFrame with the first column as the index.

    Args:
        file_path: Path to the CSV file.

    Returns:
        A pandas DataFrame with the first column as the index.
    """
    return pd.read_csv(file_path, index_col=0)


def keep_sparse(x: scipy.sparse.spmatrix) -> scipy.sparse.spmatrix:
    """
    Identity function for scipy sparse matrices.

    Use as ``convert_fn`` for :class:`~cellarium.ml.utilities.data.AnnDataField` when the
    sparse matrix should remain sparse inside the dataloader worker. A
    :class:`~cellarium.ml.transforms.Filter` cpu_transform will then filter the columns and
    convert to :class:`torch.sparse_csr_tensor` — keeping the transferred data volume small
    before it reaches the main process and the PCIe bus.

    Args:
        x: Sparse matrix.

    Returns:
        The same sparse matrix, unchanged.
    """
    return x


def to_float_tensor(s: pd.Series) -> torch.Tensor:
    return torch.from_numpy(s.to_numpy()).float()


def to_torch_sparse_csr(x: scipy.sparse.spmatrix) -> torch.Tensor:
    """
    Convert a scipy sparse matrix to a :class:`torch.sparse_csr_tensor` (float32, CPU).

    Use as ``convert_fn`` for :class:`~cellarium.ml.utilities.data.AnnDataField` when no
    :class:`~cellarium.ml.transforms.Filter` cpu_transform is in the pipeline and the full
    (unfiltered) gene set should still be transferred sparsely.  The resulting
    :class:`torch.sparse_csr_tensor` is placed in shared memory by dataloader workers
    for zero-copy transfer to the main process, then moved to GPU and either densified by
    :class:`~cellarium.ml.transforms.Densify` or used as it is by the transforms and models that take
    sparse counts (:class:`~cellarium.ml.transforms.NormalizeTotal`, :class:`~cellarium.ml.transforms.Log1p`,
    :class:`~cellarium.ml.models.OnePassMeanVarStd`, :class:`~cellarium.ml.models.HVGSeuratV3`).

    Args:
        x: Sparse matrix.  Converted to CSR format if not already.

    Returns:
        A :class:`torch.sparse_csr_tensor` on CPU.
    """
    csr = x.tocsr().astype(np.float32, copy=False)
    # Suppress two PyTorch warnings that fire on every sparse tensor creation:
    #   - "Sparse CSR tensor support is in beta state" (from SparseCsrTensorImpl.cpp)
    #   - "Sparse invariant checks are implicitly disabled" (Mac-specific, Context.cpp)
    with (
        warnings.catch_warnings(),
        torch.sparse.check_sparse_tensor_invariants(False),
    ):
        warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state")
        return torch.sparse_csr_tensor(
            torch.from_numpy(csr.indptr.astype(np.int32, copy=False)),
            torch.from_numpy(csr.indices.astype(np.int32, copy=False)),
            torch.from_numpy(csr.data),
            size=csr.shape,
            dtype=torch.float32,
            device="cpu",
        )


def to_torch_sparse_coo(x: scipy.sparse.spmatrix) -> torch.Tensor:
    """
    Convert a scipy sparse matrix to a coalesced :class:`torch.sparse_coo_tensor` (float32, CPU).

    Use as ``convert_fn`` for :class:`~cellarium.ml.utilities.data.AnnDataField` on the MPS
    accelerator, which has no kernel to move a :class:`torch.sparse_csr_tensor` onto an ``mps``
    device (``to_torch_sparse_csr`` raises ``NotImplementedError`` there). Sparse COO tensors,
    by contrast, can be moved to ``mps`` and densified on-device, so this keeps the dataloader
    -> GPU transfer sparse instead of densifying on CPU. Densified by
    :class:`~cellarium.ml.transforms.Densify`, same as ``to_torch_sparse_csr``.

    The matrix must be in scipy's canonical format (the column indices of each row strictly increasing: sorted, and
    without duplicates), as the matrices of deltacells datasets and of h5ad files normally are. Its entries are then
    already in the order of a coalesced tensor, so the tensor is marked coalesced rather than coalesced by sorting
    them (which takes ten times longer). The models that read the sparse counts check the format (see
    :class:`~cellarium.ml.models.OnePassMeanVarStd`).

    Args:
        x: Sparse matrix in canonical format.  Converted to CSR (which it normally is already) and then to COO, so
            that the entries are in row-major order.

    Returns:
        A :class:`torch.sparse_coo_tensor` on CPU, marked coalesced.
    """
    coo = x.tocsr().tocoo()
    indices = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64))
    values = torch.from_numpy(coo.data.astype(np.float32, copy=False))
    return torch.sparse_coo_tensor(
        indices, values, size=coo.shape, dtype=torch.float32, device="cpu", is_coalesced=True
    )


def sparse_rows_cols_values(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    The row index, column index and value of each stored entry of a sparse CSR or COO tensor, on its device, in the
    order that they are stored (for a COO tensor that is not coalesced, its entries as they are).

    Args:
        x: A 2-d tensor with ``torch.sparse_csr`` or ``torch.sparse_coo`` layout.

    Returns:
        ``(row, col, values)``, each of length ``nnz``. ``row`` is int64; ``col`` has the dtype of the tensor's
        column indices (int32 for :func:`to_torch_sparse_csr`).
    """
    values = sparse_values(x)
    if x.layout == torch.sparse_csr:
        crow = x.crow_indices()
        if x.device.type == "cpu":
            # numpy's repeat is several times faster than torch's repeat_interleave on the cpu (and is not copied)
            row = torch.from_numpy(np.repeat(np.arange(x.shape[0], dtype=np.int64), np.diff(crow.numpy())))
        else:
            row = torch.repeat_interleave(torch.arange(x.shape[0], device=x.device), crow[1:] - crow[:-1])
        return row, x.col_indices(), values
    indices = x._indices()
    return indices[0], indices[1], values


def sparse_values(x: torch.Tensor) -> torch.Tensor:
    """
    The stored values of a sparse CSR or COO tensor (for a COO tensor that is not coalesced, its entries as they are),
    in the order of :func:`sparse_rows_cols_values`.

    Args:
        x: A 2-d tensor with ``torch.sparse_csr`` or ``torch.sparse_coo`` layout.
    """
    if x.layout == torch.sparse_csr:
        return x.values()
    if x.layout == torch.sparse_coo:
        return x._values()
    raise ValueError(f"Expected a tensor with `torch.sparse_csr` or `torch.sparse_coo` layout. Got {x.layout}")


def sparse_with_values(x: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """
    A sparse tensor with the layout, shape and indices of ``x`` and the stored values ``values`` (in the order of
    :func:`sparse_rows_cols_values`). Use it for an operation that maps zero to zero, done on the values only.

    Args:
        x: A 2-d tensor with ``torch.sparse_csr`` or ``torch.sparse_coo`` layout.
        values: The new values, one for each stored entry of ``x``.
    """
    with warnings.catch_warnings(), torch.sparse.check_sparse_tensor_invariants(False):
        warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state")
        if x.layout == torch.sparse_csr:
            return torch.sparse_csr_tensor(x.crow_indices(), x.col_indices(), values, size=x.shape)
        if x.layout == torch.sparse_coo:
            return torch.sparse_coo_tensor(x._indices(), values, size=x.shape, is_coalesced=x.is_coalesced())
    raise ValueError(f"Expected a tensor with `torch.sparse_csr` or `torch.sparse_coo` layout. Got {x.layout}")


def to_scipy_csr(x: torch.Tensor) -> scipy.sparse.csr_matrix:
    """
    Convert a CPU :class:`torch.sparse_csr_tensor` to a :class:`scipy.sparse.csr_matrix`.

    The underlying ``crow_indices``, ``col_indices``, and ``values`` buffers are wrapped as
    numpy arrays without copying, so this is cheap enough to use as a stepping stone for
    operations (e.g. column indexing) that torch's sparse CSR support does not implement.

    Args:
        x: A CPU tensor with ``torch.sparse_csr`` layout.

    Returns:
        A :class:`scipy.sparse.csr_matrix` view of ``x``.
    """
    if x.layout != torch.sparse_csr:
        raise ValueError(f"Expected a tensor with `torch.sparse_csr` layout. Got {x.layout}")
    if x.device.type != "cpu":
        raise ValueError(f"`to_scipy_csr` only supports CPU tensors. Got device {x.device}")
    return scipy.sparse.csr_matrix(
        (x.values().numpy(), x.col_indices().numpy(), x.crow_indices().numpy()),
        shape=tuple(x.shape),
    )


def to_scipy_coo(x: torch.Tensor) -> scipy.sparse.coo_matrix:
    """
    Convert a CPU, coalesced :class:`torch.sparse_coo_tensor` to a :class:`scipy.sparse.coo_matrix`.

    The underlying ``indices`` and ``values`` buffers are wrapped as numpy arrays without
    copying, so this is cheap enough to use as a stepping stone for operations (e.g. column
    indexing) that torch's sparse COO support does not implement.

    Args:
        x: A CPU, coalesced tensor with ``torch.sparse_coo`` layout.

    Returns:
        A :class:`scipy.sparse.coo_matrix` view of ``x``.
    """
    if x.layout != torch.sparse_coo:
        raise ValueError(f"Expected a tensor with `torch.sparse_coo` layout. Got {x.layout}")
    if x.device.type != "cpu":
        raise ValueError(f"`to_scipy_coo` only supports CPU tensors. Got device {x.device}")
    if not x.is_coalesced():
        x = x.coalesce()
    indices = x.indices().numpy()
    return scipy.sparse.coo_matrix(
        (x.values().numpy(), (indices[0], indices[1])),
        shape=tuple(x.shape),
    )


def sparse_tensor_to_scipy_csr(x: torch.Tensor) -> scipy.sparse.csr_matrix:
    """
    Convert a CPU sparse torch tensor, in either layout a dataloader produces, to a
    :class:`scipy.sparse.csr_matrix`.

    A :class:`torch.sparse_csr_tensor` (:func:`to_torch_sparse_csr`) is wrapped without copying, see
    :func:`to_scipy_csr`. A :class:`torch.sparse_coo_tensor` (:func:`to_torch_sparse_coo`, used on the
    ``mps`` accelerator, which has no sparse CSR support) is converted, which copies the data once.
    Use this when the code should not care which of the two layouts it receives.

    Args:
        x: A CPU tensor with ``torch.sparse_csr`` or ``torch.sparse_coo`` layout.

    Returns:
        A :class:`scipy.sparse.csr_matrix` with the contents of ``x``.
    """
    if x.layout == torch.sparse_csr:
        return to_scipy_csr(x)
    if x.layout == torch.sparse_coo:
        return to_scipy_coo(x).tocsr()
    raise ValueError(f"Expected a tensor with `torch.sparse_csr` or `torch.sparse_coo` layout. Got {x.layout}")


def categories_to_codes(x: pd.Series | pd.DataFrame) -> np.ndarray:
    """
    Convert a pandas Series or DataFrame of categorical data to a numpy array of codes.
    Returned array is always a copy.

    Args:
        x: Pandas Series object or a pandas DataFrame containing multiple categorical Series.

    Returns:
        Numpy array.
    """
    if isinstance(x, pd.DataFrame):
        return x.apply(lambda col: col.cat.codes).to_numpy(dtype=np.int32)
    else:
        return np.asarray(x.cat.codes, dtype=np.int32)


def batch_categories_to_codes(x: pd.Series) -> np.ndarray:
    """
    The codes of a categorical batch column, like :func:`categories_to_codes`, but with a clear error if the column is
    not categorical, or if some of these cells have no batch (a missing value, which would be code ``-1``). The check
    is on the cells of each batch as they are read, so it costs no pass of its own.

    Args:
        x: The batch column of some cells (a pandas Series, named after the ``obs`` column).

    Returns:
        Numpy array of the codes.

    Raises:
        ValueError: If ``x`` is not categorical, or has missing values.
    """
    if not isinstance(x.dtype, pd.CategoricalDtype):
        raise ValueError(f"The batch column obs[{x.name!r}] is of dtype {x.dtype}, not categorical.")
    codes = np.asarray(x.cat.codes, dtype=np.int32)
    n_missing = int((codes < 0).sum())
    if n_missing:
        raise ValueError(
            f"The batch column obs[{x.name!r}] has no value for {n_missing} of {len(codes)} cells that were read "
            "together, but every cell needs a batch. Give those cells a batch (e.g. a category of their own), or leave "
            "them out."
        )
    return codes


def categories_to_product_codes(x: pd.Series | pd.DataFrame) -> np.ndarray:
    """
    Convert a pandas Series or DataFrame of categorical data to a numpy array of codes.
    If the input is a DataFrame, the output is created by first combining the codes of each
    column into a single code representing the Cartesian product of the categories.

    Args:
        x: Pandas Series object or a pandas DataFrame containing multiple categorical Series.

    Returns:
        Numpy array.
    """
    if isinstance(x, pd.DataFrame):
        codes = x.apply(lambda col: col.cat.codes)
        n_cats = x.apply(lambda col: len(col.cat.categories))
        # compute codes as product of number of categories
        # like the code [1, 1] if there are 3 categories in the first column and 2 in the second
        # would be 1 + 1*3 = 4
        n_cats = n_cats.cumprod().shift(1).fillna(1)
        return np.array((n_cats.values[None, :] * codes).sum(axis=1).values).astype(int)
    else:
        return np.array(x.cat.codes).astype(int)


def get_categories(x: pd.Series) -> np.ndarray:
    """
    Get the categories of a pandas Series object.

    Args:
        x: Pandas Series object.

    Returns:
        Numpy array.
    """
    return np.asarray(x.cat.categories)


def to_float_column(x: pd.Series) -> np.ndarray:
    """
    Convert a pandas Series to a float32 numpy column vector of shape ``(n, 1)``.

    Useful as a ``convert_fn`` when a single continuous ``obs`` column is used as a
    regression target (``y_nk`` with ``k=1``).

    Args:
        x: Pandas Series object.

    Returns:
        Float32 numpy array of shape ``(n, 1)``.
    """
    return x.to_numpy(dtype=np.float32)[:, None]


def get_var_names_g_indices(
    input_var_names_g: np.ndarray,
    stored_var_names_g: np.ndarray,
) -> np.ndarray:
    """
    Return integer indices that map each gene in ``input_var_names_g`` to its position in
    ``stored_var_names_g``.

    This allows parametric transforms (e.g. :class:`~cellarium.ml.transforms.ZScore`,
    :class:`~cellarium.ml.transforms.DivideByScale`) to accept any subset or reordering of
    the gene space they were initialized with, by looking up the per-gene statistics for only
    the genes present in the current batch.

    Args:
        input_var_names_g:
            Gene names arriving at the transform (may be a subset or reordering of
            ``stored_var_names_g``).
        stored_var_names_g:
            The full gene-name schema the transform was initialized with.

    Returns:
        A 1-D integer array of length ``len(input_var_names_g)`` where element ``i`` is the
        index of ``input_var_names_g[i]`` in ``stored_var_names_g``.

    Raises:
        ValueError: If any gene in ``input_var_names_g`` is absent from ``stored_var_names_g``.
    """
    stored_index: dict[str, int] = {name: idx for idx, name in enumerate(stored_var_names_g)}
    indices: list[int] = []
    missing: list[str] = []
    for gene in input_var_names_g:
        if gene in stored_index:
            indices.append(stored_index[gene])
        else:
            missing.append(gene)
    if missing:
        raise ValueError(f"The following genes in `var_names_g` are not present in the stored schema: {missing}")
    return np.array(indices, dtype=np.intp)


def _get_classes_from_owl(owl_uri: str, prefix: str = "CL_") -> list:
    """
    Load an OWL file and return classes with a given prefix and a singleton label.
    """
    import owlready2

    cl = owlready2.get_ontology(owl_uri).load()

    # only keep CL classes with a singleton label
    classes = list(_class for _class in cl.classes() if _class.name.startswith(prefix) and len(_class.label) == 1)
    return classes


def get_cl_classes_from_owl(owl_uri: str) -> list:
    """
    Get CL classes from an OWL file: the ontology IDs, e.g. CL_0000123.

    Args:
        owl_uri: The URI of the OWL file.
    Returns: A list of CL classes
    """
    return _get_classes_from_owl(owl_uri, prefix="CL_")


def get_cl_descendant_tensor_from_owl(owl_uri: str) -> torch.Tensor:
    """
    Get a descendant tensor from an OWL file. Include "unknown" a new disconnected category at the end.

    Args:
        owl_uri: The URI of the OWL file.
    Returns:
        A descendant tensor, where the entry at index (i, j) is True if i=j or cell type j is a descendant of
        cell type i, and False otherwise.
    """

    cl_classes = get_cl_classes_from_owl(owl_uri)

    cell_type_to_index = {cell_type: idx for idx, cell_type in enumerate(cl_classes)}
    descendant_tensor = torch.zeros((len(cl_classes) + 1, len(cl_classes) + 1), dtype=torch.bool)
    for cl_class in cl_classes:
        idx = cell_type_to_index[cl_class]
        descendant_tensor[idx, idx] = True  # identity is included in this tensor
        for descendant in cl_class.descendants():
            descendant_idx = cell_type_to_index[descendant]
            descendant_tensor[idx, descendant_idx] = True
    descendant_tensor[-1, -1] = True  # "unknown" is a descendant of itself and no other cell types
    return descendant_tensor


def get_cl_names_from_owl(owl_uri: str) -> list[str]:
    """
    Get cell type names (e.g., CL:0000123) from an OWL file, with "unknown" appended as a new disconnected category.

    Args:
        owl_uri: The URI of the OWL file.
    Returns:
        A list of cell type names, where the name at index i corresponds to the cell type
        at index i in the descendant tensor.
    """
    cl_classes = get_cl_classes_from_owl(owl_uri)
    underscore_names = [_class.name for _class in cl_classes]
    colon_names = [name.replace("CL_", "CL:") for name in underscore_names]
    return colon_names + ["unknown"]


def compute_cl_distance_matrix(owl_uri: str) -> pd.DataFrame:
    """
    Compute an all-pairs shortest-path distance matrix over the Cell Ontology (CL).

    Nodes are all CL classes found in the OWL file. Distances are computed on the
    **undirected** ontology graph, so sibling cell types separated by a common parent
    get a finite distance (2 hops) rather than infinity.

    This is a slow, one-time offline pre-computation (typically ~1 minute for the full
    CL ontology). Save the result to disk and pass it to the scVI model constructor via
    ``ontology_distance_matrix``. Example::

        df = compute_cl_distance_matrix(
            "https://github.com/obophenotype/cell-ontology/releases/download/v2024-01-04/cl.owl"
        )
        df.to_parquet("cl_distance_matrix.parquet")

    Args:
        owl_uri: URI or local path of the CL OWL file (passed to
            ``owlready2.get_ontology(...).load()``).

    Returns:
        A symmetric square :class:`pandas.DataFrame` of ``float32`` values with CL ID
        strings (e.g. ``"CL:0000540"``) as both index and columns. Diagonal entries are
        ``0.0``; disconnected pairs have ``inf``.

    Raises:
        ImportError: If ``owlready2`` or ``networkx`` are not installed.
            Install with ``pip install cellarium-ml[ontology]``.
    """
    try:
        import networkx as nx
        import owlready2
    except ImportError as e:
        raise ImportError(
            "owlready2 and networkx are required for compute_cl_distance_matrix. "
            "Install them with: pip install cellarium-ml[ontology]"
        ) from e

    ontology = owlready2.get_ontology(owl_uri).load()
    all_classes = list(ontology.classes())

    # Filter to CL classes that have exactly one label
    cl_prefix = "CL_"
    classes = [c for c in all_classes if c.name.startswith(cl_prefix) and len(c.label) == 1]
    cl_ids = [c.name.replace("_", ":") for c in classes]
    name_to_idx: dict[str, int] = {cl_id: i for i, cl_id in enumerate(cl_ids)}
    classes_set = set(classes)

    # Build directed graph using parent/child relationships
    graph = nx.DiGraph()
    for cl_id in cl_ids:
        graph.add_node(cl_id)
    for cls in classes:
        cl_id = cls.name.replace("_", ":")
        for parent in ontology.get_parents_of(cls):
            if parent not in classes_set:
                continue
            parent_id = parent.name.replace("_", ":")
            graph.add_edge(parent_id, cl_id)
        for child in ontology.get_children_of(cls):
            if child not in classes_set:
                continue
            child_id = child.name.replace("_", ":")
            graph.add_edge(cl_id, child_id)

    # Use undirected graph so sibling pairs are reachable
    undirected = graph.to_undirected()

    n = len(cl_ids)
    dist_matrix = np.full((n, n), np.inf, dtype=np.float32)
    np.fill_diagonal(dist_matrix, 0.0)

    for source, lengths in nx.all_pairs_shortest_path_length(undirected):
        src_idx = name_to_idx[source]
        for target, d in lengths.items():
            tgt_idx = name_to_idx[target]
            dist_matrix[src_idx, tgt_idx] = float(d)

    df = pd.DataFrame(dist_matrix, index=cl_ids, columns=cl_ids)

    # Append an "unknown" label with inf distance to all other labels (and 0 to itself).
    # This allows datasets that include an "unknown" cell type to pass through the constructor
    # without errors; the inf distances will be excluded from all finite-only metric calculations.
    df.loc["unknown", :] = np.inf
    df.loc[:, "unknown"] = np.inf
    df.loc["unknown", "unknown"] = 0.0

    return df
