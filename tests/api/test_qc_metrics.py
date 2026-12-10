# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
import scipy.sparse as sp

from cellarium.ml.api import CellariumData
from cellarium.ml.api._features import HUMAN_MT_GENE_IDS, MOUSE_MT_GENE_IDS, QC_SET_PATTERNS
from cellarium.ml.api.preprocessing import calculate_qc_metrics, highly_variable_genes
from cellarium.ml.api.tools import pca

MT = [f"MT-{name}" for name in ["ND1", "ND2", "CO1", "CO2", "ATP8", "ATP6", "CO3", "ND3", "ND4L", "ND4", "ND5", "CYB"]]
RIBO = ["RPL10", "RPS4X", "RPL13A", "RPLP0", "RPSA", "RPL36AL", "RPS4Y1"]
HB = ["HBA1", "HBB", "HBG2"]
# genes that the usual prefixes catch, which are not ribosomal protein or hemoglobin genes
DECOYS = ["RPS6KA1", "RPL13P5", "RPL13AP5", "HBEGF", "HBS1L", "HBP1"]
OTHER = ["GAPDH", "ACTB", "CD3E", "MS4A1", "NKG7", "LYZ", "MALAT1", "B2M"]
GENES = MT + RIBO + HB + DECOYS + OTHER


def _write(tmp_path, x: np.ndarray, var: pd.DataFrame, n_files: int = 2) -> list[str]:
    """The counts ``x`` (cells by features) as ``n_files`` h5ad files of consecutive cells, with ``var``."""
    paths = []
    for i, rows in enumerate(np.array_split(np.arange(len(x)), n_files)):
        obs = pd.DataFrame(
            {"batch": pd.Categorical(np.where(rows % 2 == 0, "a", "b"), categories=["a", "b"])},
            index=[f"cell{r}" for r in rows],
        )
        path = tmp_path / f"qc_{i}.h5ad"
        ad.AnnData(X=sp.csr_matrix(x[rows].astype(np.float32)), obs=obs, var=var).write_h5ad(path)
        paths.append(str(path))
    return paths


@pytest.fixture
def counts() -> np.ndarray:
    rng = np.random.default_rng(0)
    lam = rng.lognormal(mean=0.0, sigma=1.5, size=len(GENES))
    x = rng.poisson(lam, size=(40, len(GENES))).astype(np.float32)
    x[7] = 0  # a cell without counts
    x[11, :] = 0
    x[11, GENES.index("GAPDH")] = 1  # a cell of a single count
    return x


@pytest.fixture
def qc_cdata(tmp_path, counts) -> CellariumData:
    return CellariumData(h5ad_paths=_write(tmp_path, counts, pd.DataFrame(index=GENES)))


def _chao_shen(x: np.ndarray) -> float:
    """The Chao-Shen entropy estimate of the counts ``x`` of one cell (as R's entropy.ChaoShen computes it)."""
    x = x[x > 0]
    n = x.sum()
    if n == 0:
        return np.nan
    f1 = (x == 1).sum()
    if f1 == n:
        f1 = n - 1
    p = (1 - f1 / n) * x / n
    return float(-(p * np.log(p) / (1 - (1 - p) ** n)).sum())


# ---- the sets of genes ----


def test_the_default_sets_are_detected_from_the_gene_symbols_without_the_decoys(qc_cdata):
    sets = qc_cdata.qc_feature_sets
    assert sorted(sets) == ["hb", "mt", "ribo"]
    assert sets["mt"] == MT and sets["ribo"] == RIBO and sets["hb"] == HB
    assert not sets.notes


@pytest.mark.parametrize("species", ["human", "mouse"])
def test_the_patterns_match_the_genes_and_not_the_decoys(species):
    genes = {
        "human": (
            RIBO + ["RPL26L1", "RPL22L1", "RPLP2"],
            HB + ["HBZ", "HBQ1", "HBM"],
            DECOYS + ["HBBP1", "RPS10-NUDT3"],
        ),
        "mouse": (
            ["Rpl10a", "Rps4x", "Rplp1", "Rpsa", "Rpl36al", "Rpl3l"],
            ["Hba-a1", "Hbb-bs", "Hbb-bt", "Hbb-y", "Hbq1a"],
            ["Rps6ka1", "Rpl13-ps3", "Hba-ps3", "Hbegf", "Hbs1l"],
        ),
    }[species]
    ribo, hb, decoys = genes
    patterns = QC_SET_PATTERNS[species]
    names = pd.Series(ribo + hb + decoys)
    assert names[names.str.contains(patterns["ribo"])].tolist() == ribo
    assert names[names.str.contains(patterns["hb"])].tolist() == hb


def test_the_mitochondrial_ensembl_ids_are_those_of_the_mitochondrial_genome():
    for ids, prefix in ((HUMAN_MT_GENE_IDS, "ENSG"), (MOUSE_MT_GENE_IDS, "ENSMUSG")):
        assert len(ids) == len(set(ids)) == 37  # 13 protein-coding, 2 rRNA and 22 tRNA genes
        assert all(gene_id.startswith(prefix) for gene_id in ids)


def test_the_sets_are_detected_from_a_symbol_column_when_the_genes_are_ensembl_ids(tmp_path, counts):
    ids = [f"ENSG{i:011d}" for i in range(len(GENES))]
    var = pd.DataFrame({"feature_name": GENES}, index=ids)
    cdata = CellariumData(h5ad_paths=_write(tmp_path, counts, var))
    to_id = dict(zip(GENES, ids))
    assert cdata.qc_feature_sets["mt"] == [to_id[g] for g in MT]
    assert cdata.qc_feature_sets["hb"] == [to_id[g] for g in HB]
    assert "var['feature_name']" in cdata.qc_feature_sets.descriptions["mt"]


def test_without_symbols_the_mitochondrial_genes_are_found_by_their_ensembl_ids(tmp_path, counts):
    # versioned IDs: the mitochondrial genes, then others
    ids = [f"{gene_id}.1" for gene_id in HUMAN_MT_GENE_IDS[: len(MT)]] + [
        f"ENSG{i:011d}.2" for i in range(len(GENES) - len(MT))
    ]
    cdata = CellariumData(h5ad_paths=_write(tmp_path, counts, pd.DataFrame(index=ids)))
    assert list(cdata.qc_feature_sets) == ["mt"]
    assert cdata.qc_feature_sets["mt"] == ids[: len(MT)]
    assert set(cdata.qc_feature_sets.notes) == {"ribo", "hb"}
    with pytest.warns(UserWarning, match="'ribo'"):
        calculate_qc_metrics(cdata, accelerator="cpu")
    assert "frac_count_mt" in cdata.obs_computed and "frac_count_ribo" not in cdata.obs_computed


def test_sets_can_be_given_and_must_be_genes(qc_cdata):
    qc_cdata.qc_feature_sets["housekeeping"] = ["GAPDH", "ACTB"]
    del qc_cdata.qc_feature_sets["hb"]
    calculate_qc_metrics(qc_cdata, accelerator="cpu")
    assert "frac_count_housekeeping" in qc_cdata.obs_computed and "frac_count_hb" not in qc_cdata.obs_computed
    with pytest.raises(ValueError, match="letters, digits and underscores"):
        qc_cdata.qc_feature_sets["not a name"] = ["GAPDH"]
    qc_cdata.qc_feature_sets["unknown"] = ["NOT_A_GENE"]
    with pytest.raises(KeyError, match="not features"):
        calculate_qc_metrics(qc_cdata, accelerator="cpu")


# ---- the metrics ----


def test_the_metrics_match_scanpy(qc_cdata, counts):
    calculate_qc_metrics(qc_cdata, accelerator="cpu")

    adata = ad.AnnData(X=sp.csr_matrix(counts), var=pd.DataFrame(index=GENES))
    adata.var["mt"] = adata.var_names.isin(MT)
    with np.errstate(divide="ignore", invalid="ignore"):
        sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
    obs, var = qc_cdata.obs_computed, qc_cdata.var_computed

    np.testing.assert_allclose(obs["total_count"], adata.obs["total_counts"], rtol=1e-6)
    np.testing.assert_array_equal(obs["n_features_nonzero"], adata.obs["n_genes_by_counts"])
    assert obs["n_features_nonzero"].dtype == np.uint16 and obs["entropy"].dtype == np.float32
    np.testing.assert_allclose(obs["frac_count_mt"], adata.obs["pct_counts_mt"] / 100, rtol=1e-5)
    np.testing.assert_allclose(var["total_count"], adata.var["total_counts"], rtol=1e-6)
    np.testing.assert_allclose(var["mean_count_per_cell"], adata.var["mean_counts"], rtol=1e-6)
    np.testing.assert_array_equal(var["n_cells_nonzero"], adata.var["n_cells_by_counts"])
    np.testing.assert_allclose(var["frac_cells_nonzero"], 1 - adata.var["pct_dropout_by_counts"] / 100, rtol=1e-6)

    with np.errstate(divide="ignore", invalid="ignore"):
        totals = counts.sum(1)
        np.testing.assert_allclose(obs["max_feature_frac"], counts.max(1) / totals, rtol=1e-6)
        np.testing.assert_allclose(obs["frac_count_ribo"], counts[:, np.isin(GENES, RIBO)].sum(1) / totals, rtol=1e-5)
    np.testing.assert_allclose(obs["entropy"], [_chao_shen(row) for row in counts], rtol=1e-5)
    assert np.isnan(obs["entropy"][7]) and np.isnan(obs["frac_count_mt"][7])
    assert obs["entropy"][11] == 0  # a single count


def test_the_first_pass_of_any_function_computes_the_per_feature_metrics_only(qc_cdata, counts, fits):
    highly_variable_genes(qc_cdata, n_top_genes=10, flavor="seurat", accelerator="cpu")
    assert "qc_metrics_var" in [recipe.key() for recipe in fits[0]]
    np.testing.assert_array_equal(qc_cdata.var_computed["n_cells_nonzero"], (counts > 0).sum(0))
    assert not qc_cdata.obs_computed

    calculate_qc_metrics(qc_cdata, accelerator="cpu", var_only=True)
    assert len(fits) == 1  # nothing read again

    # the per-cell metrics are computed by calculate_qc_metrics, in a pass of their own (the others are computed)
    calculate_qc_metrics(qc_cdata, accelerator="cpu")
    assert [recipe.key() for recipe in fits[1]] == ["qc_metrics"]
    computed = {key: np.asarray(value).copy() for key, value in qc_cdata.obs_computed.items()}
    assert {"total_count", "entropy", "frac_count_mt"} <= set(computed)

    calculate_qc_metrics(qc_cdata, accelerator="cpu")
    assert len(fits) == 2  # nothing read again
    for key, value in computed.items():
        np.testing.assert_array_equal(np.asarray(qc_cdata.obs_computed[key]), value)

    # changing the sets computes them again
    qc_cdata.qc_feature_sets["housekeeping"] = ["GAPDH", "ACTB"]
    calculate_qc_metrics(qc_cdata, accelerator="cpu")
    assert len(fits) == 3 and "frac_count_housekeeping" in qc_cdata.obs_computed


def test_the_number_of_batches_in_which_a_feature_is_detected(qc_cdata, counts):
    calculate_qc_metrics(qc_cdata, batch_key="batch", accelerator="cpu")
    in_a = np.arange(len(counts)) % 2 == 0
    expected = (counts[in_a] > 0).any(0).astype(int) + (counts[~in_a] > 0).any(0).astype(int)
    np.testing.assert_array_equal(qc_cdata.var_computed["n_batches_nonzero_by_batch"], expected)
    assert "qc_metrics_by_batch" in qc_cdata.trained_modules


def test_var_only_computes_the_per_feature_metrics_alone_in_a_pass_of_their_own(qc_cdata, counts, fits):
    calculate_qc_metrics(qc_cdata, batch_key="batch", accelerator="cpu", var_only=True)
    assert [[recipe.key() for recipe in recipes] for recipes in fits] == [["qc_metrics_var_by_batch"]]
    assert not qc_cdata.obs_computed
    var = qc_cdata.var_computed
    np.testing.assert_allclose(var["total_count"], counts.sum(0), rtol=1e-6)
    np.testing.assert_allclose(var["mean_count_per_cell"], counts.mean(0), rtol=1e-6)
    np.testing.assert_array_equal(var["n_cells_nonzero"], (counts > 0).sum(0))
    in_a = np.arange(len(counts)) % 2 == 0
    expected = (counts[in_a] > 0).any(0).astype(int) + (counts[~in_a] > 0).any(0).astype(int)
    np.testing.assert_array_equal(var["n_batches_nonzero_by_batch"], expected)


def test_var_only_is_served_by_any_metrics_and_serves_no_others(qc_cdata, fits):
    calculate_qc_metrics(qc_cdata, accelerator="cpu")
    calculate_qc_metrics(qc_cdata, accelerator="cpu", var_only=True)
    assert len(fits) == 1  # nothing read again

    # the metrics of no batches do not serve those of batches; the per-feature metrics do not serve the per-cell ones
    calculate_qc_metrics(qc_cdata, batch_key="batch", accelerator="cpu", var_only=True)
    calculate_qc_metrics(qc_cdata, batch_key="batch", accelerator="cpu")
    assert [[recipe.key() for recipe in recipes] for recipes in fits[1:]] == [
        ["qc_metrics_var_by_batch"],
        ["qc_metrics_by_batch"],
    ]


def test_a_view_keeps_the_per_cell_metrics_but_not_the_per_feature_ones(qc_cdata, counts):
    calculate_qc_metrics(qc_cdata, accelerator="cpu")
    view = qc_cdata[np.arange(0, 40, 3)]
    assert not view.var_computed
    np.testing.assert_array_equal(view.obs_computed["total_count"], qc_cdata.obs_computed["total_count"][::3])

    # the cells of the view are read one shard at a time: every one of them once
    calculate_qc_metrics(view, accelerator="cpu")
    np.testing.assert_array_equal(view.var_computed["n_cells_nonzero"], (counts[::3] > 0).sum(0))
    np.testing.assert_allclose(view.obs_computed["entropy"], [_chao_shen(row) for row in counts[::3]], rtol=1e-5)


def test_the_metrics_cover_all_the_cells_whatever_the_training_split(tmp_path, counts):
    cdata = CellariumData(h5ad_paths=_write(tmp_path, counts, pd.DataFrame(index=GENES)), train_size=0.5)
    calculate_qc_metrics(cdata, accelerator="cpu")
    np.testing.assert_array_equal(cdata.var_computed["n_cells_nonzero"], (counts > 0).sum(0))


def test_a_saved_session_has_the_metrics_and_the_sets(qc_cdata, tmp_path):
    qc_cdata.qc_feature_sets["housekeeping"] = ["GAPDH", "ACTB"]
    calculate_qc_metrics(qc_cdata, accelerator="cpu")
    qc_cdata.save(str(tmp_path / "session"))

    loaded = CellariumData.load(str(tmp_path / "session"))
    assert loaded.qc_feature_sets["housekeeping"] == ["GAPDH", "ACTB"]
    pd.testing.assert_series_equal(loaded.var_computed["n_cells_nonzero"], qc_cdata.var_computed["n_cells_nonzero"])
    np.testing.assert_allclose(loaded.obs_computed["entropy"], qc_cdata.obs_computed["entropy"])


# ---- features that are not genes ----

FEATURES = GENES[:20] + ["ADT_CD3", "ADT_CD19", "guide_A", "guide_B", "guide_C"]
TYPES = ["Gene Expression"] * 20 + ["Antibody Capture"] * 2 + ["CRISPR Guide Capture"] * 3


@pytest.fixture
def multimodal(tmp_path) -> tuple[CellariumData, np.ndarray]:
    rng = np.random.default_rng(1)
    x = rng.poisson(2.0, size=(30, len(FEATURES))).astype(np.float32)
    x[:, 20:22] *= 50  # antibodies have many counts
    x[:, 22:] = 0
    x[0, 22:] = [5, 2, 1]  # guide A, then B
    x[1, 22:] = [0, 3, 3]  # a tie: B (first), then C
    x[2, 22:] = [0, 0, 4]  # C alone
    var = pd.DataFrame({"feature_type": pd.Categorical(TYPES)}, index=FEATURES)
    return CellariumData(h5ad_paths=_write(tmp_path, x, var), feature_type_column="feature_type"), x


def test_the_metrics_of_genes_other_features_and_guides(multimodal):
    cdata, x = multimodal
    assert cdata.gene_feature_names.tolist() == GENES[:20]
    calculate_qc_metrics(cdata, accelerator="cpu")
    obs = cdata.obs_computed

    np.testing.assert_allclose(obs["total_count"], x[:, :20].sum(1))
    np.testing.assert_allclose(obs["total_count_antibody_capture"], x[:, 20:22].sum(1))
    np.testing.assert_array_equal(obs["n_features_nonzero_crispr_guide_capture"][:4], [3, 2, 1, 0])
    np.testing.assert_allclose(obs["max_feature_frac"], x[:, :20].max(1) / x[:, :20].sum(1), rtol=1e-6)

    assert obs["top_guide"].iloc[:3].tolist() == ["guide_A", "guide_B", "guide_C"]
    assert pd.isna(obs["top_guide"].iloc[3])
    np.testing.assert_array_equal(obs["top_guide_count"][:4], [5, 3, 4, 0])
    np.testing.assert_array_equal(obs["second_guide_count"][:4], [2, 3, 0, 0])
    np.testing.assert_allclose(obs["top_guide_frac"][:3], [5 / 8, 3 / 6, 1])
    assert np.isnan(obs["top_guide_frac"][3])


def test_the_normalized_statistics_and_the_hvgs_are_of_the_genes(multimodal):
    cdata, x = multimodal
    hvg_df = highly_variable_genes(cdata, n_top_genes=5, flavor="seurat", accelerator="cpu")
    assert hvg_df.index.tolist() == FEATURES  # aligned with var
    assert not hvg_df.loc[FEATURES[20:], "highly_variable"].any()
    assert hvg_df["highly_variable"].sum() >= 5  # (the seurat flavor keeps the genes tied at the cutoff)

    normalized = cdata.trained_modules["onepass_norm1e4_genes"].module.model
    assert list(normalized.var_names_g) == GENES[:20]
    genes = x[:, :20]
    # normalized by each cell's gene count, not by its count of all the features
    expected_mean = (1e4 * genes / (genes.sum(1, keepdims=True) + 1e-6)).mean(0)
    np.testing.assert_allclose(normalized.mean_g, expected_mean, rtol=1e-4)
    assert list(cdata.trained_modules["onepass_raw"].module.model.var_names_g) == FEATURES

    pca(cdata, n_components=2, accelerator="cpu")
    pca_genes = cdata.trained_modules["pca"].module.model.var_names_g.tolist()
    assert pca_genes == hvg_df.index[hvg_df["highly_variable"]].tolist()


def test_pca_refuses_highly_variable_features_that_are_not_genes(multimodal):
    cdata, _ = multimodal
    cdata.hvg = ["MT-ND1", "RPL10", "ADT_CD3"]
    with pytest.raises(ValueError, match="not genes.*cdata.gene_feature_mask"):
        pca(cdata, n_components=2, accelerator="cpu")


def test_the_feature_types_must_be_values_of_the_column(tmp_path):
    x = np.ones((4, len(FEATURES)), dtype=np.float32)
    var = pd.DataFrame({"feature_type": TYPES}, index=FEATURES)
    paths = _write(tmp_path, x, var)
    with pytest.raises(ValueError, match="not a var column"):
        CellariumData(h5ad_paths=paths, feature_type_column="kind")
    with pytest.raises(ValueError, match="not among the feature types"):
        CellariumData(h5ad_paths=paths, feature_type_column="feature_type", gene_feature_type="RNA")
    with pytest.raises(ValueError, match="need a feature_type_column"):
        CellariumData(h5ad_paths=paths, gene_feature_type="Gene Expression")
