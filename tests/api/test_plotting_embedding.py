# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

import anndata as ad
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("plotly")

from cellarium.ml.api.plotting import embedding  # noqa: E402


@pytest.fixture
def adata() -> ad.AnnData:
    rng = np.random.default_rng(0)
    n = 50
    obs = pd.DataFrame(
        {
            "cell_type": pd.Categorical(rng.choice(["a", "b", "c"], n)),
            "n_genes": rng.integers(100, 5000, n),
            "score": np.where(np.arange(n) % 10 == 0, np.nan, rng.random(n)),
        },
        index=[f"cell{i}" for i in range(n)],
    )
    result = ad.AnnData(X=np.zeros((n, 2), dtype=np.float32), obs=obs)
    result.obsm["X_umap"] = rng.normal(size=(n, 2))
    return result


def test_categorical_color_has_the_category_as_the_tooltip_title(adata):
    fig = embedding(adata, color="cell_type", hover_data=["n_genes"], legend=False)
    (trace,) = fig.data
    assert trace.hovertemplate == "<b>%{customdata[0]}</b><br>n_genes: %{customdata[1]}<extra></extra>"
    assert list(trace.customdata[:, 0]) == adata.obs["cell_type"].astype(str).tolist()
    assert "cell0" not in str(trace.customdata)  # the cell names are not shown
    assert not fig.layout.showlegend


def test_many_categories_get_distinct_colors_that_repeat(adata):
    adata.obs["many"] = pd.Categorical([f"type{i}" for i in range(len(adata))])
    colors = [trace.marker.color for trace in embedding(adata, color="many").data]
    assert len(set(colors)) > 20 and "#D3D3D3" not in colors


def test_legend_has_one_trace_per_category_largest_drawn_first(adata):
    adata.obs["cell_type"] = pd.Categorical(["a"] * 5 + ["b"] * 30 + ["c"] * 10 + [np.nan] * 5)
    fig = embedding(adata, color="cell_type")
    assert fig.layout.showlegend
    # the missing values at the bottom, then the categories from the largest to the smallest
    assert [trace.name for trace in fig.data] == ["NA", "b", "c", "a"]
    assert [len(trace.x) for trace in fig.data] == [5, 30, 10, 5]
    # the legend is in the order of the categories, with the missing values last
    assert sorted(fig.data, key=lambda trace: trace.legendrank)[0].name == "a"
    assert max(fig.data, key=lambda trace: trace.legendrank).name == "NA"
    b = fig.data[1]
    assert set(b.customdata[:, 0]) == {"b"} and np.array_equal(b.x, adata.obsm["X_umap"][5:35, 0])


def test_no_legend_by_default_for_more_than_300_categories(adata):
    adata.obs["many"] = pd.Categorical([f"type{i % 301}" for i in range(len(adata))], [f"type{i}" for i in range(301)])
    assert embedding(adata, color="many").layout.showlegend  # only 50 categories have cells
    adata = ad.concat([adata] * 7, index_unique="-")  # 350 cells, so that all 301 categories have cells
    adata.obs["many"] = pd.Categorical([f"type{i % 301}" for i in range(len(adata))])
    fig = embedding(adata, color="many")
    assert len(fig.data) == 1 and not fig.layout.showlegend
    assert len(embedding(adata, color="many", legend=True).data) == 301


def test_boolean_color_draws_true_on_top(adata):
    adata.obs["flag"] = np.arange(len(adata)) % 5 == 0
    for legend in (None, False):
        fig = embedding(adata, color="flag", legend=legend)
        assert [trace.name for trace in fig.data] == ["False", "True"]
        assert fig.data[1].marker.color == "#D62728"
        assert fig.layout.showlegend == (legend is None)


def test_size_slider_restyles_the_marker_size(adata):
    fig = embedding(adata, color="cell_type", size=4.5)
    (slider,) = fig.layout.sliders
    sizes = [step.args[0]["marker.size"] for step in slider.steps]
    assert sizes == sorted(sizes) and 1 in sizes and 15 in sizes
    assert sizes[slider.active] == 4.5 and all(trace.marker.size == 4.5 for trace in fig.data)
    assert not embedding(adata, size_slider=False).layout.sliders


def test_continuous_color_draws_missing_values_in_gray(adata):
    fig = embedding(adata, color="score")
    assert len(fig.data) == 2 and fig.data[0].marker.color == "#D3D3D3"
    assert fig.data[1].marker.showscale


def test_no_tooltip_without_color_or_hover_data(adata):
    assert embedding(adata).data[0].hoverinfo == "skip"


def test_missing_basis_and_column_raise(adata):
    with pytest.raises(KeyError, match="pca"):
        embedding(adata, basis="pca")
    with pytest.raises(KeyError, match="nope"):
        embedding(adata, color="nope")


def test_figure_size(adata):
    layout = embedding(adata, width=500, height=300).layout
    assert (layout.width, layout.height) == (500, 300)
    assert embedding(adata).layout.height == 700


def test_save_html_writes_a_self_contained_file(adata, tmp_path):
    path = tmp_path / "umap.html"
    fig = embedding(adata, color="cell_type", save_html=str(path))
    text = path.read_text()
    assert "<html" in text[:200].lower()
    assert 'src="https://cdn.plot.ly' not in text and len(text) > 1_000_000  # plotly.js is embedded, not linked
    assert fig.data[0].marker.color is not None  # the figure is still returned


def test_save_html_accepts_a_path_object(adata, tmp_path):
    path = tmp_path / "UMAP.HTML"
    embedding(adata, save_html=path)
    assert path.exists()


def test_save_html_needs_an_html_suffix(adata, tmp_path):
    with pytest.raises(ValueError, match=r"\.html"):
        embedding(adata, save_html=tmp_path / "umap.png")
    with pytest.raises(ValueError, match=r"\.html"):
        embedding(adata, save_html=tmp_path / "umap")
    assert not list(tmp_path.iterdir())


def test_save_html_needs_an_existing_directory(adata, tmp_path):
    with pytest.raises(FileNotFoundError, match="directory"):
        embedding(adata, save_html=tmp_path / "missing" / "umap.html")


def test_no_file_is_written_by_default(adata, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    embedding(adata)
    assert not list(tmp_path.iterdir())
