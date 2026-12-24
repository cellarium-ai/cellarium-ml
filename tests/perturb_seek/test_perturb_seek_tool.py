# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

"""
The tests of :func:`~cellarium.ml.api.tools.perturb_seek` on simulated screens: its stored values against an oracle
computed from the cells (with the run's own fit and NT exclusions), its tier 2 against brute-force permutations, its
outputs, resume and union by target, and its calibration on NT-like guides relabelled as targeting guides.
"""

import shutil
from typing import Any

import anndata
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch
from scipy.stats import ks_1samp, uniform

from cellarium.ml.api import CellariumData
from cellarium.ml.api.tools import PerturbSeekOutput, perturb_seek
from cellarium.ml.utilities import perturb_seek as ps

N_CELL, N_BATCH = 4000, 2
GENES = np.array([f"G{g}" for g in range(16)])
# moderate genes, then sparse ones (skewed residual sums, so that null pairs reach tier 2), then the NT effect's gene
BASE = np.r_[np.linspace(0.0, 1.5, 8), np.full(7, np.log(0.05)), 1.0]
NT = [f"NT_{i}" for i in range(9)]
TARGETING = [f"T{t}{s}" for t in range(4) for s in "ab"]
# an NT guide with a real, strong effect, which the NT screen must exclude, and only it: it is a large part of the
# other folds' reference, so they look affected too until it is excluded
NT_EFFECT = ("NT_0", "G15")
ARGS: dict[str, Any] = {
    "guide_key": "guide",
    "target_key": "target",
    "non_targeting": ["non-targeting"],
    "target_to_gene": lambda targets: targets.str.split("_").str[0],
    "batch_key": "batch",
    "log_covariates": ("depth",),
    "covariates": ("z",),  # an obs_computed entry
    "min_nonzero": 4,
    "tier2_floor": 1.0,  # every pair with skewness over 0.25 goes to tier 2
    "accelerator": "cpu",
}


def write_screen(path: str, counts: np.ndarray, call: np.ndarray, batch: np.ndarray, depth: np.ndarray, targets: dict):
    """An h5ad of the gene counts and of a guide feature per guide (``targets``: guide to target) with its calls."""
    genes, guides = [f"G{g}" for g in range(counts.shape[1])], list(targets)
    guide_umis = np.zeros((len(call), len(guides)), dtype=np.float32)
    called = call != "none"
    guide_umis[np.flatnonzero(called), [guides.index(c) for c in call[called]]] = 5
    var = pd.DataFrame(
        {
            "feature_type": ["Gene Expression"] * len(genes) + ["CRISPR Guide Capture"] * len(guides),
            "target": [""] * len(genes) + list(targets.values()),
        },
        index=[*genes, *guides],
    )
    obs = pd.DataFrame(
        {"guide": pd.Categorical(call), "batch": pd.Categorical([f"b{b}" for b in batch]), "depth": depth},
        index=[f"cell{i}" for i in range(len(call))],
    )
    data = sp.csr_matrix(np.concatenate([counts.astype(np.float32), guide_umis], 1))
    anndata.AnnData(data, obs=obs, var=var).write_h5ad(path)


def simulate(path: str) -> dict:
    """NB counts with a batch effect and two covariates; each targeting guide knocks down its target 4-fold."""
    rng = np.random.default_rng(0)
    call = rng.choice([*NT, *TARGETING, "none"], size=N_CELL)
    batch = rng.integers(N_BATCH, size=N_CELL)
    depth, z = rng.lognormal(0, 0.3, size=N_CELL), rng.normal(size=N_CELL)
    mu = np.exp(BASE + 0.4 * batch[:, None] + 0.2 * z[:, None]) * depth[:, None]
    for t in range(4):
        mu[np.isin(call, [f"T{t}a", f"T{t}b"]), t] /= 4
    mu[call == NT_EFFECT[0], GENES == NT_EFFECT[1]] *= 4
    theta = rng.uniform(2, 10, size=len(GENES))
    counts = rng.negative_binomial(theta, theta / (theta + mu)).astype(np.float64)
    write_screen(
        path, counts, call, batch, depth, {g: "non-targeting" for g in NT} | {g: f"G{g[1]}_tss" for g in TARGETING}
    )
    return {"counts": counts, "call": call, "batch": batch, "depth": depth, "z": z}


@pytest.fixture(scope="module")
def screen(tmp_path_factory):
    """The simulated screen, its data and a finished run."""
    tmp = tmp_path_factory.mktemp("screen")
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("DELTACELLS_CACHE", str(tmp / "cache"))
        truth = simulate(str(tmp / "screen.h5ad"))
        cdata = CellariumData(h5ad_paths=[str(tmp / "screen.h5ad")], feature_type_column="feature_type", batch_size=500)
        cdata.obs_computed["z"] = pd.Series(truth["z"], index=cdata.cell_ids)
        output = perturb_seek(cdata, str(tmp / "run"), **ARGS)
        yield truth, cdata, output


def residuals(truth: dict, output: PerturbSeekOutput) -> tuple[np.ndarray, np.ndarray]:
    """Every cell's means and score residuals under the run's fit, in float64."""
    fits = output.genes().set_index("response_id").loc[GENES]
    design = np.c_[np.eye(N_BATCH)[truth["batch"]], np.log(truth["depth"]), truth["z"]]
    beta = fits[[*(f"beta_batch_b{b}" for b in range(N_BATCH)), "beta_log_depth", "beta_z"]].to_numpy()
    mu = np.exp(design @ beta.T)
    return mu, (truth["counts"] - mu) / (1 + mu / fits["theta"].to_numpy())


def reference_mask(truth: dict, output: PerturbSeekOutput) -> np.ndarray:
    """``(N, G)``: the reference cells of each gene, the NT cells less the exclusions."""
    reference = np.repeat(np.isin(truth["call"], NT)[:, None], len(GENES), 1)
    for guide, gene in output.nt_exclusions().itertuples(index=False):
        reference[truth["call"] == guide, GENES == gene] = False
    return reference


def expected_tier1(truth: dict, output: PerturbSeekOutput, rows: dict[str, list[str]]) -> pd.DataFrame:
    """The tier-1 values of each row (its guides' cells together) and gene, from the cells."""
    mu, a = residuals(truth, output)
    reference = reference_mask(truth, output)
    one_hot = np.eye(N_BATCH)[truth["batch"]]
    ref_n_hg = torch.as_tensor(one_hot.T @ reference)
    ref_sums_hg = tuple(torch.as_tensor(one_hot.T @ (reference * a**j)) for j in (1, 2, 3))
    frames = []
    for name, members in rows.items():
        tested = np.isin(truth["call"], members)
        n_kh = torch.as_tensor(one_hot[tested].sum(0, keepdims=True))
        sums = tuple(torch.as_tensor(a[tested] ** j).sum(0, keepdim=True) for j in (1, 2, 3))
        T, skew = ps.tier1_statistics(n_kh, sums, ref_n_hg, ref_sums_hg)
        frames.append(
            pd.DataFrame(
                {
                    "grna_id": name,
                    "response_id": GENES,
                    "n_trt": tested.sum(),
                    "T": T[0].numpy(),
                    "skew": skew[0].numpy(),
                    "log_2_fold_change": np.log2(truth["counts"][tested].sum(0) / mu[tested].sum(0)),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def check_tier1(found: pd.DataFrame, expected: pd.DataFrame) -> None:
    merged = found.astype({"grna_id": str, "response_id": str}).merge(expected, on=["grna_id", "response_id"])
    assert len(merged) == len(expected)
    np.testing.assert_array_equal(merged["n_trt_x"], merged["n_trt_y"])
    for column, tol in (("T", 1e-3), ("skew", 1e-3), ("log_2_fold_change", 1e-4)):
        np.testing.assert_allclose(merged[f"{column}_x"], merged[f"{column}_y"], rtol=tol, atol=tol, err_msg=column)
    passed = merged["pass_qc"].to_numpy()
    log10_p = ps.skew_normal_log10_p(merged["T_y"].to_numpy()[passed], merged["skew_y"].to_numpy()[passed])[0]
    np.testing.assert_allclose(merged["log10_p_tier1"][passed], log10_p, rtol=1e-3, atol=1e-3)


def test_tier1_matches_the_cells(screen):
    truth, _, output = screen
    check_tier1(output.pairs(), expected_tier1(truth, output, {g: [g] for g in TARGETING}))


def test_tier2_matches_brute_force_permutations(screen):
    """The routed pairs with a p-value that permutations can reach, against 20000 permutations within the batches."""
    truth, _, output = screen
    _, a = residuals(truth, output)
    reference = reference_mask(truth, output)
    pairs = output.pairs(filters=[("pass_qc", "=", True)])
    pairs = pairs[(pairs["tier"] == 2) & (pairs["log10_p_value"] > -2.5)].sort_values("skew", key=abs, ascending=False)
    assert len(pairs) >= 6
    rng = np.random.default_rng(1)
    for guide, gene, log10_p, rse in pairs[["grna_id", "response_id", "log10_p_value", "is_rse"]].to_numpy()[:6]:
        g = int(np.flatnonzero(GENES == gene)[0])
        tested = truth["call"] == guide
        x, mean, S = a[tested, g].sum(), 0.0, np.zeros(20000)
        for h in range(N_BATCH):
            in_batch = truth["batch"] == h
            pool = a[(tested | reference[:, g]) & in_batch, g]
            n = int((tested & in_batch).sum())
            mean += n * pool.mean()
            S += pool[rng.random((len(S), len(pool))).argpartition(n, axis=1)[:, :n]].sum(1)
        tail = np.mean(S >= x) if x >= mean else np.mean(S <= x)
        p_mc = min(1.0, 2 * tail)
        se = np.sqrt(tail * (1 - tail) / len(S)) / tail
        assert abs(10**log10_p / p_mc - 1) < 4 * np.hypot(rse, se) + 0.02, (guide, gene, 10**log10_p, p_mc)


def test_outputs(screen):
    truth, _, output = screen
    found = output.discoveries()
    on_target = found[found["on_target"]]
    assert sorted(on_target["grna_id"].astype(str)) == sorted(TARGETING)
    assert (on_target["log_2_fold_change"] < -1).all()
    exclusions = output.nt_exclusions()
    assert exclusions.loc[exclusions["response_id"] == NT_EFFECT[1], "grna_id"].tolist() == [NT_EFFECT[0]]

    genes = output.genes()
    assert genes["response_id"].tolist() == GENES.tolist() and genes["converged"].all()
    guides = output.guides().set_index("grna_id")
    np.testing.assert_array_equal(
        guides.loc[NT + TARGETING, "n_cells"], [(truth["call"] == g).sum() for g in NT + TARGETING]
    )
    assert (guides.loc[TARGETING, "target_gene"] == [f"G{t}" for t in range(4) for _ in "ab"]).all()
    assert NT_EFFECT[1] in guides.loc[NT_EFFECT[0], "excluded_genes"].split(",")
    pairs = output.pairs(columns=["grna_id", "pass_qc", "tier"])
    n_pass_qc = pairs.groupby("grna_id", observed=True)["pass_qc"].sum()
    np.testing.assert_array_equal(guides.loc[TARGETING, "n_pairs_pass_qc"], n_pass_qc[TARGETING])
    assert (n_pass_qc > len(GENES) / 2).all() and (pairs["tier"] == 2).sum() > len(TARGETING)

    rotation = output.nt_rotation()
    assert set(rotation["grna_id"].astype(str)) == set(NT) and len(rotation) == len(NT) * len(GENES)
    assert output.run["nt_screen_rounds"] >= 2  # a round found the exclusion, the next one confirmed it


def test_union_by_target(screen):
    truth, cdata, output = screen
    found = output.union_by_target(cdata, accelerator="cpu")
    rows = {f"G{t}_tss": [f"T{t}a", f"T{t}b"] for t in range(4)}
    check_tier1(output.pairs(union="union"), expected_tier1(truth, output, rows))
    on_target = found[found["on_target"]]
    assert sorted(on_target["grna_id"].astype(str)) == sorted(rows)


def test_resume(screen, tmp_path):
    """A run resumes from its files: with all of them, nothing is recomputed; a missing one is made again, the same."""
    _, cdata, output = screen
    path = tmp_path / "run"
    shutil.copytree(output.path, path)
    chunk_files = sorted(path.glob("**/chunk_*.parquet"))
    stamps = [f.stat().st_mtime_ns for f in chunk_files]
    tier2 = path / "discovery" / "tier2" / "chunk_0.parquet"
    before = pd.read_parquet(tier2)
    tier2.unlink()

    again = perturb_seek(cdata, str(path), **ARGS)
    pd.testing.assert_frame_equal(pd.read_parquet(tier2), before)
    assert [f.stat().st_mtime_ns for f in chunk_files if f != tier2] == [
        s for f, s in zip(chunk_files, stamps) if f != tier2
    ]
    pd.testing.assert_frame_equal(again.discoveries(), output.discoveries())

    with pytest.raises(ValueError, match="other arguments"):
        perturb_seek(cdata, str(path), **ARGS, fdr=0.05)


# the calibration screen: NT-like guides relabelled as targeting guides ("fake"), so that every pair is null
NULL_NT, FAKE = [f"NT_{i}" for i in range(24)], [f"F{i}" for i in range(24)]
LOPSIDED = FAKE[::2]  # 80% of their cells in batch 0, whose residuals are far less dispersed than batch 1's


@pytest.fixture(scope="module")
def null_screen(tmp_path_factory):
    """A finished run on a null screen, with batches that differ in dispersion and lopsided fake guides."""
    tmp = tmp_path_factory.mktemp("null_screen")
    rng = np.random.default_rng(3)
    n_cell, n_gene = 8000, 48
    call = rng.choice(NULL_NT + FAKE, size=n_cell)
    batch = rng.integers(2, size=n_cell)
    lopsided = np.isin(call, LOPSIDED)
    batch[lopsided] = rng.random(lopsided.sum()) < 0.2
    depth = rng.lognormal(0, 0.3, size=n_cell)
    # from sparse genes (skewed: tier 2) to moderate ones
    mu = np.exp(rng.uniform(np.log(0.02), np.log(5), n_gene) + 0.3 * batch[:, None]) * depth[:, None]
    theta = np.stack([rng.uniform(5, 20, n_gene), rng.uniform(0.5, 2, n_gene)])[batch]
    counts = rng.negative_binomial(theta, theta / (theta + mu)).astype(np.float64)
    path = str(tmp / "null.h5ad")
    write_screen(
        path, counts, call, batch, depth, {g: "non-targeting" for g in NULL_NT} | {g: f"fake_{g}" for g in FAKE}
    )
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("DELTACELLS_CACHE", str(tmp / "cache"))
        cdata = CellariumData(h5ad_paths=[path], feature_type_column="feature_type", batch_size=1000)
        arguments = {key: ARGS[key] for key in ("guide_key", "target_key", "non_targeting", "batch_key", "min_nonzero")}
        yield perturb_seek(
            cdata, str(tmp / "run"), log_covariates=("depth",), tier2_floor=1.0, accelerator="cpu", **arguments
        )


def test_calibration(null_screen):
    """
    The p-values of the fake guides are uniform: all of them, those of the lopsided guides, and those of tier 2. (Over
    six seeds, every subset was within 4 standard deviations at p < 0.01 and p < 0.05, and KS statistics ≤ 0.036.)
    """
    pairs = null_screen.pairs(filters=[("pass_qc", "=", True)])
    p = 10 ** pairs["log10_p_value"].to_numpy()
    lopsided = pairs["grna_id"].astype(str).isin(LOPSIDED).to_numpy()
    tier2 = (pairs["tier"] == 2).to_numpy()
    assert len(p) > 0.9 * len(FAKE) * 48 and tier2.sum() > 100
    assert ks_1samp(p, uniform.cdf).statistic < 0.05
    for subset in (p, p[lopsided], p[tier2]):
        for alpha in (0.01, 0.05):
            n = len(subset)
            assert abs((subset < alpha).sum() - n * alpha) < 4 * np.sqrt(n * alpha) + 1, alpha
    assert len(null_screen.discoveries()) == 0
