# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import pandas as pd
import pytest

from cellarium.ml.api import _sampling

# the `cdata` fixture (tests/api/conftest.py): 40 cells with a categorical "cell_type" (3 categories) and an integer
# "n_counts", as h5ad files or as a deltacells dataset


def _lowest_per_group_by_sorting(ids: np.ndarray, priorities: np.ndarray, n: int) -> np.ndarray:
    """The reference: sort all the cells by group, priority and position, and keep the first n of each group."""
    order = np.lexsort((np.arange(len(ids)), priorities, ids))
    rank = pd.Series(ids[order]).groupby(ids[order]).cumcount().to_numpy()
    return np.sort(order[rank < n])


@pytest.mark.parametrize("n", [1, 3, 10, 1000])
def test_lowest_per_group_keeps_the_n_cells_of_lowest_priority_of_each_group(n):
    rng = np.random.default_rng(0)
    sizes = rng.integers(1, 300, size=50)
    ids = rng.permutation(np.repeat(np.arange(50), sizes))
    priorities = rng.integers(0, 2**64, size=len(ids), dtype=np.uint64)
    priorities[::7] = priorities[0]  # ties, broken by position
    np.testing.assert_array_equal(
        _sampling.lowest_per_group(ids, priorities, n), _lowest_per_group_by_sorting(ids, priorities, n)
    )


def test_lowest_per_group_is_exact_when_a_group_has_too_few_candidates(monkeypatch):
    # thresholds far below the n-th lowest priority leave every capped group short of candidates
    monkeypatch.setattr(_sampling, "_MARGIN_SDS", -50.0)
    rng = np.random.default_rng(1)
    ids = rng.integers(0, 5, size=2000)
    priorities = rng.integers(0, 2**64, size=len(ids), dtype=np.uint64)
    np.testing.assert_array_equal(
        _sampling.lowest_per_group(ids, priorities, 100), _lowest_per_group_by_sorting(ids, priorities, 100)
    )


def test_group_ids_number_the_combinations_that_occur_even_past_int64():
    rng = np.random.default_rng(2)
    sizes = [2**40, 2**40, 3]  # the combinations of all the codes would overflow int64
    codes = [rng.integers(-1, 4, size=500) * (2**38) // 4 for _ in sizes[:2]] + [rng.integers(-1, 3, size=500)]
    expected, _ = pd.factorize(pd.MultiIndex.from_arrays(codes))
    np.testing.assert_array_equal(_sampling.group_ids(codes, sizes), expected)


def _labels(cdata) -> pd.Series:
    """Per-cell string labels with missing values, as an obs_computed entry has them."""
    labels = np.array(["a", "b", None, "c"], dtype=object)[np.arange(cdata.n_obs) % 4]
    return pd.Series(labels, index=cdata.cell_ids, dtype="string")


def _groups(cdata, dropna: bool) -> pd.DataFrame:
    """The cell_type and the labels of the cells, indexed by cell ID, for pandas to group as the reference."""
    return pd.DataFrame({"cell_type": cdata.obs["cell_type"], "label": cdata.obs_computed["label"]}).loc[
        lambda df: df.notna().all(axis=1) if dropna else slice(None)
    ]


@pytest.mark.parametrize("dropna", [True, False])
def test_count_per_group_counts_the_combinations_that_occur(cdata, dropna):
    cdata.obs_computed["label"] = _labels(cdata)
    counts = cdata.count_per_group(["cell_type", "label"], dropna=dropna)
    expected = _groups(cdata, dropna).groupby(["cell_type", "label"], observed=True, dropna=dropna).size()
    assert list(counts.columns) == ["cell_type", "label", "n_cells"]
    assert counts["n_cells"].sum() == expected.sum()
    pd.testing.assert_series_equal(
        counts.set_index(["cell_type", "label"])["n_cells"].sort_index(),
        expected.rename("n_cells").sort_index(),
        check_index_type=False,
        check_dtype=False,
    )


def test_count_per_group_keeps_only_the_categories_that_occur(cdata):
    cdata.obs_computed["many"] = pd.Categorical(
        np.full(cdata.n_obs, "used"), categories=[f"unused{i}" for i in range(1000)] + ["used"]
    )
    counts = cdata.count_per_group(["many", "cell_type"])
    assert list(counts["many"].cat.categories) == ["used"]
    assert len(counts) == cdata.obs["cell_type"].nunique()


@pytest.mark.parametrize("dropna", [True, False])
def test_sample_per_group_keeps_the_n_cells_of_lowest_priority_of_each_group(cdata, dropna):
    cdata.obs_computed["label"] = _labels(cdata)
    view = cdata.sample_per_group(["cell_type", "label"], n=2, seed=3, dropna=dropna)
    groups = _groups(cdata, dropna)
    priorities = pd.Series(_sampling.cell_priorities(groups.index.to_numpy(), 3), index=groups.index)
    expected = (
        groups.assign(priority=priorities)
        .sort_values("priority", kind="stable")
        .groupby(["cell_type", "label"], observed=True, dropna=dropna)
        .head(2)
        .index
    )
    assert sorted(view.cell_ids) == sorted(expected)
    sizes = view.count_per_group(["cell_type", "label"], dropna=dropna)["n_cells"]
    assert sizes.max() <= 2


def test_sample_per_group_is_reproducible_nested_and_the_same_in_a_view(cdata):
    same = cdata.sample_per_group("cell_type", n=3, seed=0)
    assert same.cell_ids.equals(cdata.sample_per_group("cell_type", n=3, seed=0).cell_ids)
    assert not same.cell_ids.equals(cdata.sample_per_group("cell_type", n=3, seed=1).cell_ids)
    assert set(same.cell_ids) <= set(cdata.sample_per_group("cell_type", n=6, seed=0).cell_ids)
    view = cdata[np.arange(cdata.n_obs) % 3 != 0]
    in_view = set(same.cell_ids) & set(view.cell_ids)
    assert in_view <= set(view.sample_per_group("cell_type", n=3, seed=0).cell_ids)


def test_sample_per_group_keeps_small_groups_whole_and_groups_by_any_values(cdata):
    view = cdata.sample_per_group("n_counts", n=cdata.n_obs)  # an integer column: every cell
    assert view.n_obs == cdata.n_obs
    cdata.obs_computed["flag"] = np.arange(cdata.n_obs) < 5
    sizes = cdata.sample_per_group("flag", n=10).count_per_group("flag").set_index("flag")["n_cells"]
    assert sizes[True] == 5 and sizes[False] == 10


def test_sample_per_group_checks_what_it_is_given(cdata):
    with pytest.raises(KeyError, match="neither"):
        cdata.sample_per_group("nope", n=1)
    cdata.obs_computed["cell_type"] = np.zeros(cdata.n_obs, dtype=np.int64)
    with pytest.raises(ValueError, match="ambiguous"):
        cdata.sample_per_group("cell_type", n=1)
    with pytest.raises(ValueError, match="positive"):
        cdata.sample_per_group("n_counts", n=0)
    cdata.obs_computed["missing"] = np.full(cdata.n_obs, np.nan)
    with pytest.raises(ValueError, match="dropna=False"):
        cdata.sample_per_group("missing", n=1)
    assert cdata.sample_per_group("missing", n=1, dropna=False).n_obs == 1
