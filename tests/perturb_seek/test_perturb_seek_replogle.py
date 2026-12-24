# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

"""
:func:`~cellarium.ml.api.tools.perturb_seek` on a frozen subset of public data (Replogle et al. 2022, K562 essential),
against expected values from code independent of it: the null fit, every pair's tier-1 values, and permutation
p-values of pairs that tier 2 tests. The NT exclusions and the discoveries are frozen from perturb_seek itself: a
change in them is a regression to explain, not necessarily an error. ``scripts/build_perturb_seek_fixture.py`` made
the three files, which are served from a public bucket.
"""

import urllib.request

import numpy as np
import pandas as pd
import pytest

from cellarium.ml.api import CellariumData
from cellarium.ml.api.tools import perturb_seek

URL = "https://storage.googleapis.com/dsp-cellarium-cas-public/test-data/perturb_seek_replogle_k562"


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """The fixture (h5ad) and its expected values (CSV), downloaded."""
    tmp = tmp_path_factory.mktemp("replogle")
    for suffix in (".h5ad", "_genes.csv", "_pairs.csv"):
        urllib.request.urlretrieve(URL + suffix, tmp / f"perturb_seek_replogle_k562{suffix}")
    return tmp


@pytest.fixture(scope="module")
def run(data, tmp_path_factory):
    """perturb_seek on the fixture (CPU), as the build script runs it."""
    tmp = tmp_path_factory.mktemp("run")
    path = data / "perturb_seek_replogle_k562.h5ad"
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("DELTACELLS_CACHE", str(tmp / "cache"))
        cdata = CellariumData(h5ad_paths=[str(path)], feature_type_column="feature_type", batch_size=2048)
        yield perturb_seek(
            cdata,
            str(tmp / "run"),
            "guide",
            "grna_target",
            ["non-targeting"],
            batch_key="gem_group",
            log_covariates=("response_n_nonzero", "response_n_umis"),
            accelerator="cpu",
        )


@pytest.fixture(scope="module")
def expected(data):
    genes = pd.read_csv(data / "perturb_seek_replogle_k562_genes.csv", index_col="response_id")
    genes["excluded_guides"] = genes["excluded_guides"].fillna("")
    return genes, pd.read_csv(data / "perturb_seek_replogle_k562_pairs.csv")


def test_fit_and_exclusions(run, expected):
    genes, _ = expected
    found = run.genes().set_index("response_id").loc[genes.index]
    beta = [column for column in genes if column.startswith("beta_")]
    np.testing.assert_allclose(found[beta], genes[beta], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(found["theta"], genes["theta"], rtol=1e-6)
    exclusions = run.nt_exclusions().astype(str).groupby("response_id")["grna_id"].apply(lambda s: ",".join(sorted(s)))
    pd.testing.assert_series_equal(
        exclusions.reindex(genes.index, fill_value=""), genes["excluded_guides"], check_names=False
    )


def test_pairs(run, expected):
    _, pairs = expected
    found = run.pairs().astype({"grna_id": str, "response_id": str})
    merged = found.merge(pairs, on=["grna_id", "response_id"], suffixes=("", "_expected"))
    assert len(merged) == len(pairs) == len(found)
    for column in ("n_trt", "pass_qc"):
        np.testing.assert_array_equal(merged[column], merged[f"{column}_expected"], err_msg=column)
    for column in ("T", "skew", "log_2_fold_change", "log10_p_tier1"):
        np.testing.assert_allclose(merged[column], merged[f"{column}_expected"], rtol=1e-4, atol=1e-4, err_msg=column)


def test_tier2_matches_permutations(run, expected):
    _, pairs = expected
    checked = pairs[pairs["log10_p_permutations"].notna()]
    found = run.pairs(columns=["grna_id", "response_id", "is_rse", "tier"]).astype({"grna_id": str, "response_id": str})
    merged = found.merge(checked, on=["grna_id", "response_id"])
    assert len(merged) == len(checked) > 0 and (merged["tier"] == 2).all()
    ratio = 10 ** (merged["log10_p_value"] - merged["log10_p_permutations"])
    assert (np.abs(ratio - 1) < 4 * np.hypot(merged["is_rse"], merged["permutations_rse"]) + 0.02).all()


def test_discoveries(run, expected):
    _, pairs = expected
    found = run.discoveries()[["grna_id", "response_id"]].astype(str)
    frozen = pairs.loc[pairs["discovery"], ["grna_id", "response_id"]]
    assert set(map(tuple, found.to_numpy())) == set(map(tuple, frozen.to_numpy()))
    on_target = run.discoveries()["on_target"].sum()
    assert on_target >= 8  # the four targets with two constructs, at least
