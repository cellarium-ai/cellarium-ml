# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

import itertools

import numpy as np
import pandas as pd
import pytest
import scipy.sparse
import torch

from cellarium.ml.utilities.data import (
    batch_categories_to_codes,
    categories_to_codes,
    categories_to_product_codes,
    sparse_rows_cols_values,
    sparse_tensor_to_scipy_csr,
    sparse_with_values,
    to_torch_sparse_coo,
    to_torch_sparse_csr,
)


@pytest.mark.parametrize("to_torch_sparse", [to_torch_sparse_csr, to_torch_sparse_coo])
def test_sparse_tensor_to_scipy_csr(to_torch_sparse):
    x = scipy.sparse.random(6, 5, density=0.4, format="csr", dtype=np.float32, random_state=0)
    result = sparse_tensor_to_scipy_csr(to_torch_sparse(x))
    assert isinstance(result, scipy.sparse.csr_matrix)
    np.testing.assert_array_equal(result.toarray(), x.toarray())


def test_to_torch_sparse_coo_of_a_canonical_matrix_is_coalesced():
    """The tensor is marked coalesced without sorting, so its entries must be those that coalescing would give."""
    x = scipy.sparse.random(7, 9, density=0.4, format="csr", dtype=np.float32, random_state=1)
    coo = to_torch_sparse_coo(x)

    assert coo.is_coalesced()
    coalesced = torch.sparse_coo_tensor(coo._indices(), coo._values(), size=coo.shape).coalesce()
    torch.testing.assert_close(coo.indices(), coalesced.indices())
    torch.testing.assert_close(coo.values(), coalesced.values())
    np.testing.assert_array_equal(coo.to_dense().numpy(), x.toarray())


@pytest.mark.parametrize("to_torch_sparse", [to_torch_sparse_csr, to_torch_sparse_coo])
def test_sparse_rows_cols_values_and_with_values(to_torch_sparse):
    x = scipy.sparse.random(5, 4, density=0.5, format="csr", dtype=np.float32, random_state=2)
    tensor = to_torch_sparse(x)

    row, col, values = sparse_rows_cols_values(tensor)
    coo = x.tocoo()
    np.testing.assert_array_equal(row.numpy(), coo.row)
    np.testing.assert_array_equal(col.numpy(), coo.col)
    np.testing.assert_array_equal(values.numpy(), coo.data)

    doubled = sparse_with_values(tensor, 2 * values)
    assert doubled.layout == tensor.layout
    np.testing.assert_array_equal(doubled.to_dense().numpy(), 2 * x.toarray())


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_sparse_rows_of_a_csr_tensor_with_empty_rows(index_dtype):
    x = scipy.sparse.csr_matrix(np.array([[0, 0, 0], [1, 0, 2], [0, 0, 0], [0, 3, 0], [0, 0, 0]], dtype=np.float32))
    tensor = torch.sparse_csr_tensor(
        torch.as_tensor(x.indptr, dtype=index_dtype), torch.as_tensor(x.indices, dtype=index_dtype), x.data, x.shape
    )
    row, _, _ = sparse_rows_cols_values(tensor)
    assert row.dtype == torch.int64
    np.testing.assert_array_equal(row.numpy(), x.tocoo().row)


def test_sparse_tensor_to_scipy_csr_rejects_dense_tensors():
    with pytest.raises(ValueError):
        sparse_tensor_to_scipy_csr(torch.zeros(2, 3))


def test_categories_to_codes():
    df = pd.DataFrame(
        {
            "A": ["a", "b", "a", "c", "b"],
            "B": ["x", "y", "x", "z", "y"],
            "C": [1, 2, 1, 3, 2],
        }
    ).apply(pd.Categorical)
    df_codes = categories_to_codes(df)
    np.testing.assert_array_equal(df_codes, np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0], [2, 2, 2], [1, 1, 1]]))


def test_batch_categories_to_codes():
    batch = pd.Series(pd.Categorical(["b", "a", "b"], categories=["a", "b"]), name="donor")
    codes = batch_categories_to_codes(batch)
    np.testing.assert_array_equal(codes, [1, 0, 1])
    assert codes.dtype == np.int32
    # not categorical, or with cells of no batch: a clear error that names the column
    with pytest.raises(ValueError, match=r"obs\['donor'\] is of dtype int64, not categorical"):
        batch_categories_to_codes(pd.Series([3, 1, 3], name="donor"))
    with pytest.raises(ValueError, match=r"obs\['donor'\] has no value for 1 of 3 cells"):
        batch_categories_to_codes(pd.Series(pd.Categorical(["a", None, "b"]), name="donor"))


def enumerate_combinations(categories_per_column: list[int]) -> pd.DataFrame:
    categories_per_column = categories_per_column[::-1]

    # Generate the range of values for each column based on the number of categories
    category_ranges = [range(c) for c in categories_per_column]

    # Use itertools.product to get all possible combinations
    combinations = list(itertools.product(*category_ranges))

    # Convert to DataFrame for easy handling and return
    df = pd.DataFrame(combinations, columns=[f"col_{i}" for i in range(len(categories_per_column))])
    df = df[reversed(df.columns)]
    df.columns = reversed(df.columns)
    return df


def test_categories_to_product_codes():
    """
    This is the case where we are using (potentially multiple) categoricals
    to create a single code for each cell. This involves on-the-fly
    computation of new categorical identities.
    """
    n_cats = [3, 2, 2]
    df = enumerate_combinations([3, 2, 2]).apply(pd.Categorical)
    print(df)

    # all categories present in the dataframe slice presented
    df_codes = categories_to_product_codes(df)
    print(df_codes)
    np.testing.assert_array_equal(df_codes, np.arange(len(df)))

    # skip last column
    sub_df = df[df.columns[:-1]].iloc[: len(df) // n_cats[-1]]
    print(sub_df)
    df_codes2 = categories_to_product_codes(sub_df)
    print(df_codes2)
    np.testing.assert_array_equal(df_codes2, np.arange(len(sub_df)))

    # same as above but brute force compute categorical codes using pandas
    sub_df["brute_force"] = (sub_df["col_1"].astype(str) + "__" + sub_df["col_0"].astype(str)).astype("category")
    print(sub_df)
    print("brute force codes", sub_df["brute_force"].cat.codes.values)
    np.testing.assert_array_equal(df_codes2, sub_df["brute_force"].cat.codes.values)

    # some categories are missing from the slice presented
    df2 = enumerate_combinations([2, 2]).apply(pd.Categorical)
    print(df2)
    df2["col_0"] = df2["col_0"].cat.add_categories([2])
    print("modified col_0 categories:")
    print(df2["col_0"].cat.categories)
    df_codes4 = categories_to_product_codes(df2)
    print(df_codes4)
    lookup_df = enumerate_combinations([3, 2]).apply(pd.Categorical)
    inds = []
    for ind in range(len(df2)):
        # figure out where the row of df2 is in lookup_df
        row = df2.iloc[ind]
        lookup = lookup_df[(lookup_df["col_0"] == row["col_0"]) & (lookup_df["col_1"] == row["col_1"])]
        inds.append(lookup.index[0])
    print(inds)
    np.testing.assert_array_equal(df_codes4, np.array(inds))

    # dataframe with one column versus series
    df = pd.DataFrame({"A": ["a", "b", "a", "c", "b"]}).apply(pd.Categorical)
    df_codes5 = categories_to_product_codes(df)
    print("dataframe", df_codes5)
    df_codes6 = categories_to_product_codes(df["A"])
    print("series", df_codes6)
    np.testing.assert_array_equal(df_codes5, df_codes6)
