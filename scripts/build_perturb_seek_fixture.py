# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

"""
The public fixture of ``tests/perturb_seek/test_perturb_seek_replogle.py``, and its expected values.

The fixture is a small subset of Replogle et al. 2022, *Cell* 185, 2559–2575, K562 essential
(``K562_essential_raw_singlecell_01.h5ad``, figshare file 35773219), with SCEPTRE's QC'd cells and covariates
(``run_sceptre_replogle.R ... export``):

- 10 targeting constructs: two for each of PSTK, SMARCB1, RSL1D1 and KAT8 (for union by target), and ACTR1A's and
  CLK2's, whose on-target p-values are near the cutoff (~10⁻² and ~10⁻³);
- every NT construct and all 48 GEM groups (the batches);
- 40 genes: the targets; genes with NT off-target effects on the full data (such as APOE, PRSS57 and PTER, for
  ``non-targeting_00634|non-targeting_01548``, which SCEPTRE's calibration check also calls); genes the constructs
  affect most; and 15 at random, 8 of them sparse (tier 2).

The cells are named by their row in the source; ``obs`` holds each cell's construct (``guide``), GEM group and
SCEPTRE's two depth covariates.

The expected values come from the dense, per-gene, per-pair computations below, which share no code with
perturb_seek (which streams, accumulates per guide and stratum, and runs on torch):

- the null fit on the NT cells less the exclusions: Poisson regression by Newton's method, then the NB size θ that
  maximizes the likelihood with μ fixed (a root of the score in log θ, by Brent's method, clamped to [0.01, 1000]);
- per pair: ``n_trt``, the invariant QC, the log2 fold change, ``T`` and the skewness of the sum of score residuals
  under permutation within the GEM groups (hybrid moments), and the tier-1 log10 p by adaptive quadrature of the
  skew-normal's density;
- for up to six pairs that tier 2 tests, the p-value of 200,000 permutations within the GEM groups.

The NT exclusions and the discoveries are perturb_seek's own (on the CPU), frozen: a change in them is a regression
to explain, not necessarily an error.

Writes to ``out_dir``: ``perturb_seek_replogle_k562.h5ad`` (unless it is there already: then it is read, since the
copy in the public bucket must stay the one the expected values were made from), and the expected values
``perturb_seek_replogle_k562_genes.csv`` and ``perturb_seek_replogle_k562_pairs.csv``. The three files are served to
the test from ``gs://dsp-cellarium-cas-public/test-data/``.

Usage (from the repository root):

    python scripts/build_perturb_seek_fixture.py \
        sceptre/data/replogle/k562_essential/replogle_k562_essential.h5ad \
        sceptre/results/replogle_k562_essential/inputs sceptre/data/replogle
"""

import os
import sys
import tempfile
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import integrate, optimize, special

NAME = "perturb_seek_replogle_k562"
NT = "non-targeting"
GENE_TYPE = "Gene Expression"
CONSTRUCTS = [
    "KAT8_+_31141409.23-P2|KAT8_+_31141331.23-P2",
    "KAT8_-_31129050.23-P1|KAT8_-_31129029.23-P1",
    "PSTK_+_124739974.23-P1|PSTK_-_124739917.23-P1",
    "PSTK_-_124714003.23-P2|PSTK_+_124713944.23-P2",
    "RSL1D1_+_11933720.23-P2|RSL1D1_-_11933355.23-P2",
    "RSL1D1_-_11945349.23-P1|RSL1D1_+_11945362.23-P1",
    "SMARCB1_+_24129228.23-P1|SMARCB1_-_24129238.23-P1",
    "SMARCB1_-_24134004.23-P2|SMARCB1_+_24133953.23-P2",
    "ACTR1A_+_104262452.23-P1P2|ACTR1A_+_104262449.23-P1P2",
    "CLK2_+_155243222.23-P1P2|CLK2_+_155243270.23-P1P2",
]
TARGETS = ["KAT8", "PSTK", "RSL1D1", "SMARCB1", "ACTR1A", "CLK2"]
NT_EXCLUDED = ["APOE", "PRSS57", "PTER", "MAGEA6", "MAGEA3", "GFER", "RPS3", "GRK6", "ACTR3"]
TRANS = ["HIST1H1C", "HIST1H2BJ", "MT-ND2", "PRKAR2B", "GANAB", "WDR12", "EVL", "PSMD8", "TCF19", "PSMB10"]
N_SPARSE, N_OTHER, SPARSE = 8, 7, 0.1  # random genes: sparse ones have nonzero counts in < 10% of NT cells
COVARIATES = ["response_n_nonzero", "response_n_umis"]
N_PERMUTATIONS, N_TIER2 = 200_000, 6
THETA_RANGE = (0.01, 1000.0)
MIN_NONZERO = 7  # perturb_seek's default
MAX_SKEW = 0.99 * 0.995  # perturb_seek clamps the skewness to the skew-normal's range


def subset(h5ad: str, inputs: Path) -> anndata.AnnData:
    """The fixture's cells (QC'd by SCEPTRE) and features, with each cell's construct, GEM group and covariates."""
    a = anndata.read_h5ad(h5ad, backed="r")
    in_use = np.zeros(a.n_obs, dtype=bool)
    in_use[pd.read_csv(inputs / "cells_in_use.csv")["cell_idx_1based"].to_numpy() - 1] = True
    covariates = pd.read_csv(inputs / "covariate_data_frame.csv")
    var = a.var[["feature_type", "grna_target"]].copy()
    nt_constructs = var.index[(var["feature_type"] != GENE_TYPE) & (var["grna_target"] == NT)]
    construct = a.obs["assigned_construct"].astype(str).to_numpy()
    rows = np.flatnonzero(in_use & np.isin(construct, [*CONSTRUCTS, *nt_constructs]))
    X = a.X[rows].tocsc()
    is_gene = (var["feature_type"] == GENE_TYPE).to_numpy()
    nt_rows = np.isin(construct[rows], nt_constructs)
    nonzero = np.asarray((X[nt_rows][:, is_gene] > 0).mean(0)).ravel()
    chosen = [*TARGETS, *NT_EXCLUDED, *TRANS]
    others = ~np.isin(var.index[is_gene], chosen)
    rng = np.random.default_rng(0)
    names = var.index[is_gene]
    chosen += sorted(rng.choice(names[others & (nonzero < SPARSE)], N_SPARSE, replace=False))
    chosen += sorted(rng.choice(names[others & (nonzero >= SPARSE)], N_OTHER, replace=False))
    features = [*chosen, *CONSTRUCTS, *nt_constructs]
    obs = covariates.iloc[rows][["gem_group", *COVARIATES]].astype({c: float for c in COVARIATES})
    obs.index = rows.astype(str)  # the cell's row in the source (shorter than its barcode)
    obs.insert(0, "guide", pd.Categorical(construct[rows]))
    obs["gem_group"] = pd.Categorical(obs["gem_group"])
    X = sp.csr_matrix(X[:, var.index.get_indexer(features)], dtype=np.float32)
    return anndata.AnnData(X, obs=obs, var=var.loc[features])


def run_perturb_seek(path: Path):
    """perturb_seek on the fixture (CPU), as the test runs it."""
    from cellarium.ml.api import CellariumData
    from cellarium.ml.api.tools import perturb_seek

    tmp = tempfile.mkdtemp()
    os.environ["DELTACELLS_CACHE"] = f"{tmp}/cache"
    cdata = CellariumData(h5ad_paths=[str(path)], feature_type_column="feature_type", batch_size=2048)
    return perturb_seek(
        cdata,
        f"{tmp}/run",
        "guide",
        "grna_target",
        [NT],
        batch_key="gem_group",
        log_covariates=COVARIATES,
        accelerator="cpu",
    )


def poisson_fit(X: np.ndarray, y: np.ndarray, tol: float = 1e-10, max_iter: int = 100) -> np.ndarray:
    """Poisson regression with log link, by Newton's method from R's start (μ = y + 0.1)."""
    eta, beta = np.log(y + 0.1), np.zeros(X.shape[1])
    for _ in range(max_iter):
        mu = np.exp(eta)
        new = np.linalg.solve(X.T @ (mu[:, None] * X), X.T @ (mu * eta + y - mu))
        if np.abs(new - beta).max() < tol:
            return new
        beta, eta = new, X @ new
    raise RuntimeError("the Poisson regression did not converge")


def nb_theta(y: np.ndarray, mu: np.ndarray) -> float:
    """The NB size θ of maximum likelihood with μ fixed, in ``THETA_RANGE``."""

    def score(log_theta: float) -> float:  # the derivative of the log likelihood in log θ
        t = np.exp(log_theta)
        return t * np.sum(special.digamma(y + t) - special.digamma(t) - np.log1p(mu / t) + (mu - y) / (mu + t))

    lo, hi = np.log(THETA_RANGE)
    if score(hi) >= 0:
        return THETA_RANGE[1]
    if score(lo) <= 0:
        return THETA_RANGE[0]
    return float(np.exp(optimize.brentq(score, lo, hi, xtol=1e-12)))


def sn_log_sf(h: float, alpha: float) -> float:
    """log P(Z > h) for the standard skew-normal with shape α, by quadrature of its density scaled by its value at h."""

    def log_density(t: float) -> float:
        return np.log(2) + special.log_ndtr(alpha * t) - t * t / 2 - np.log(2 * np.pi) / 2

    scale = log_density(h) if h > 0 else 0.0
    tail, _ = integrate.quad(lambda t: np.exp(log_density(t) - scale), h, np.inf, limit=200)
    return float(scale + np.log(tail))


def tier1(a: np.ndarray, y: np.ndarray, mu: np.ndarray, tested: np.ndarray, reference: np.ndarray, strata: np.ndarray):
    """
    One pair's QC and tier-1 values. The guide's sum of score residuals ``a`` is tested against permutations of the
    guide's and the reference's cells within the strata. Its mean, variance and third central moment are those of a
    sample of the guide's size drawn without replacement from each stratum's pool, summed over strata, with the
    guide's own residual power sums spread over its strata in proportion to its cells (hybrid moments).
    """
    n_t, n_r = int(tested.sum()), int(reference.sum())
    guide = np.array([(a[tested] ** j).sum() for j in (1, 2, 3)])
    mean = var = third = 0.0
    for h in np.unique(strata[tested]):
        n, pool = int((tested & (strata == h)).sum()), a[reference & (strata == h)]
        M, A = n + len(pool), n / n_t * guide
        if M < 3:  # the sum is fixed
            mean += A[0]
            continue
        s1, s2, s3 = A + [(pool**j).sum() for j in (1, 2, 3)]
        m1, m2 = s1 / M, s2 / M - (s1 / M) ** 2
        m3 = s3 / M - 3 * m1 * s2 / M + 2 * m1**3
        mean += n * m1
        var += n * (M - n) / (M - 1) * m2
        third += n * (M - n) * (M - 2 * n) / ((M - 1) * (M - 2)) * m3
    with np.errstate(divide="ignore", invalid="ignore"):
        T, skew = (a[tested].sum() - mean) / np.sqrt(var), third / var**1.5
    nonzero = (y[tested] > 0).sum() + (y[reference] > 0).sum()
    pass_qc = bool(min(n_t, n_r) * nonzero / (n_t + n_r) >= MIN_NONZERO and np.isfinite(T))
    log10_p = np.nan
    if pass_qc:  # the skew-normal of mean 0, variance 1 and the (clamped) skewness; two-sided
        b, r = np.sqrt(2 / np.pi), np.cbrt(2 * np.clip(skew, -MAX_SKEW, MAX_SKEW) / (4 - np.pi))
        delta = r / (b * np.sqrt(1 + r * r))
        alpha, omega = delta / np.sqrt(1 - delta * delta), 1 / np.sqrt(1 - (b * delta) ** 2)
        h = T / omega + b * delta
        log10_p = min(0.0, (np.log(2) + min(sn_log_sf(h, alpha), sn_log_sf(-h, -alpha))) / np.log(10))
    return {
        "n_trt": n_t,
        "pass_qc": pass_qc,
        "log_2_fold_change": np.log2(y[tested].sum() / mu[tested].sum()),
        "T": T,
        "skew": skew,
        "log10_p_tier1": log10_p,
    }


def oracle(adata: anndata.AnnData, exclude: dict[str, set[str]]):
    """The null fit and every pair's tier-1 values, dense, gene by gene and pair by pair."""
    genes = adata.var_names[(adata.var["feature_type"] == GENE_TYPE).to_numpy()].to_numpy()
    Y = adata[:, genes].X.toarray().astype(np.float64)
    batches = adata.obs["gem_group"].cat.categories
    strata = adata.obs["gem_group"].cat.codes.to_numpy()
    Z = np.c_[np.eye(len(batches))[strata], np.log(adata.obs[COVARIATES].to_numpy())]
    group = adata.obs["guide"].astype(str).to_numpy()
    reference = np.repeat(~np.isin(group, CONSTRUCTS)[:, None], len(genes), 1)  # (cells, genes): NT less exclusions
    for guide, excluded_genes in exclude.items():
        reference[group == guide] &= ~np.isin(genes, list(excluded_genes))

    beta = np.stack([poisson_fit(Z[ref], y[ref]) for y, ref in zip(Y.T, reference.T)])
    mu = np.exp(Z @ beta.T)
    theta = np.array([nb_theta(y[ref], m[ref]) for y, m, ref in zip(Y.T, mu.T, reference.T)])
    columns = [*(f"beta_batch_{b}" for b in batches), *(f"beta_log_{c}" for c in COVARIATES)]
    fits = pd.DataFrame(beta, columns=columns)
    fits.insert(0, "response_id", genes)
    fits["theta"] = theta
    fits["excluded_guides"] = [",".join(sorted(k for k, names in exclude.items() if g in names)) for g in genes]

    a = (Y - mu) / (1 + mu / theta)
    pairs = pd.DataFrame(
        [
            {"grna_id": guide, "response_id": gene}
            | tier1(a[:, g], Y[:, g], mu[:, g], group == guide, reference[:, g], strata)
            for guide in CONSTRUCTS
            for g, gene in enumerate(genes)
        ]
    )
    return fits, pairs, a, reference, group, strata


def permutation_log10_p(
    a: np.ndarray,
    tested: np.ndarray,
    reference: np.ndarray,
    strata: np.ndarray,
    rng: np.random.Generator,
    chunk: int = 10_000,
) -> tuple[float, float]:
    """
    The two-sided p-value of the guide's sum of ``a`` among ``N_PERMUTATIONS`` permutations within the strata, as
    log10, and its relative standard error.
    """
    x, mean, pools = a[tested].sum(), 0.0, []
    for h in np.unique(strata[tested]):
        in_h = strata == h
        pool, n = a[(tested | reference) & in_h], int((tested & in_h).sum())
        pools.append((pool, n))
        mean += n * pool.mean()
    hits = 0
    for _ in range(N_PERMUTATIONS // chunk):
        S = np.zeros(chunk)
        for pool, n in pools:
            S += pool[rng.random((chunk, len(pool))).argpartition(min(n, len(pool) - 1), axis=1)[:, :n]].sum(1)
        hits += int((S >= x).sum() if x >= mean else (S <= x).sum())
    tail = hits / N_PERMUTATIONS
    return float(np.log10(min(1.0, 2 * tail))), float(np.sqrt((1 - tail) / (tail * N_PERMUTATIONS)))


def main(h5ad: str, inputs: str, out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{NAME}.h5ad"
    if path.exists():
        adata = anndata.read_h5ad(path)
    else:
        adata = subset(h5ad, Path(inputs))
        adata.write_h5ad(path, compression="gzip")
    print(f"{path}: {adata.n_obs} cells, {adata.n_vars} features, {path.stat().st_size / 1e6:.2f} MB", flush=True)

    output = run_perturb_seek(path)
    exclude: dict[str, set[str]] = {}
    for guide, gene in output.nt_exclusions()[["grna_id", "response_id"]].astype(str).to_numpy():
        exclude.setdefault(guide, set()).add(gene)
    print("exclusions", exclude, flush=True)
    fits, pairs, a, reference, group, strata = oracle(adata, exclude)

    found = pd.MultiIndex.from_frame(output.discoveries()[["grna_id", "response_id"]].astype(str))
    pairs["discovery"] = pd.MultiIndex.from_frame(pairs[["grna_id", "response_id"]]).isin(found)
    routed = output.pairs(columns=["grna_id", "response_id", "skew", "tier"], filters=[("pass_qc", "=", True)])
    routed = routed[(routed["tier"] == 2) & routed["log10_p_value"].between(-3, -0.7)]
    routed = routed.sort_values("skew", key=abs, ascending=False).head(N_TIER2)
    pairs["log10_p_permutations"], pairs["permutations_rse"] = np.nan, np.nan
    rng = np.random.default_rng(1)
    genes = fits["response_id"].to_numpy()
    for guide, gene in routed[["grna_id", "response_id"]].astype(str).to_numpy():
        g = int(np.flatnonzero(genes == gene)[0])
        log10_p, rse = permutation_log10_p(a[:, g], group == guide, reference[:, g], strata, rng)
        at = (pairs["grna_id"] == guide) & (pairs["response_id"] == gene)
        pairs.loc[at, ["log10_p_permutations", "permutations_rse"]] = log10_p, rse
        print(f"{guide} {gene}: permutations {log10_p:.3f} (rse {rse:.3f})", flush=True)

    fits.to_csv(out / f"{NAME}_genes.csv", index=False, float_format="%.17g")
    pairs.to_csv(out / f"{NAME}_pairs.csv", index=False, float_format="%.17g")
    print(f"{int(pairs['pass_qc'].sum())} of {len(pairs)} pairs pass QC, {int(pairs['discovery'].sum())} discoveries")


if __name__ == "__main__":
    main(*sys.argv[1:4])
