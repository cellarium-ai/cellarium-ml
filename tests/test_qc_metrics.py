# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

import os
from pathlib import Path

import lightning.pytorch as pl
import numpy as np
import pytest
import scipy.sparse
import torch
from anndata import AnnData
from lightning.pytorch.strategies import DDPStrategy

from cellarium.ml import CellariumModule
from cellarium.ml.api.cellariumdata import _PositionedDataset
from cellarium.ml.data import DistributedAnnDataCollection, IterableDistributedAnnDataCollectionDataset
from cellarium.ml.models import QCMetrics
from cellarium.ml.transforms import Filter
from cellarium.ml.utilities.data import AnnDataField, collate_fn, to_torch_sparse_coo, to_torch_sparse_csr

N_CELLS, N_GENES = 13, 6  # an odd number of cells: two devices read different numbers of them


@pytest.fixture
def adata() -> AnnData:
    rng = np.random.default_rng(7)
    x = rng.poisson(1.5, size=(N_CELLS, N_GENES)).astype(np.float32)
    x[3] = 0
    return AnnData(x)


@pytest.fixture
def dadc(adata: AnnData, tmp_path: Path) -> DistributedAnnDataCollection:
    limits = [4, 9, N_CELLS]
    for i, (start, stop) in enumerate(zip([0] + limits, limits)):
        adata[start:stop].write(os.path.join(tmp_path, f"adata.00{i}.h5ad"))
    return DistributedAnnDataCollection(
        str(os.path.join(tmp_path, "adata.{000..002}.h5ad")),
        limits,
        max_cache_size=2,
        cache_size_strictly_enforced=True,
    )


def _sparse_csr(x: np.ndarray) -> torch.Tensor:
    return to_torch_sparse_csr(scipy.sparse.csr_matrix(x))


@pytest.mark.parametrize("batch_size", [1, 4])
def test_qc_metrics_multi_device(adata: AnnData, dadc: DistributedAnnDataCollection, batch_size: int):
    devices = int(os.environ.get("TEST_DEVICES", "1"))
    dataset = _PositionedDataset(
        dadc,
        batch_keys={"x_ng": AnnDataField("X", convert_fn=_sparse_csr), "var_names_g": AnnDataField("var_names")},  # type: ignore[arg-type]
        batch_size=batch_size,
        drop_padding_indices=True,
    )
    loader = torch.utils.data.DataLoader(dataset, collate_fn=collate_fn)
    genes = np.asarray(adata.var_names)
    model = QCMetrics(var_names_g=genes, feature_sets={"first": genes[:2].tolist()}, n_obs=N_CELLS)
    trainer = pl.Trainer(
        barebones=True,
        accelerator="cpu",
        devices=devices,
        max_epochs=1,
        strategy=DDPStrategy(broadcast_buffers=False) if devices > 1 else "auto",  # type: ignore[arg-type]
    )
    trainer.fit(CellariumModule(model=model), train_dataloaders=loader)

    # every process has the metrics of all the cells, each read once (no padding)
    x = adata.X
    assert model.n_cells == N_CELLS
    np.testing.assert_array_equal(model.feature_metrics()["n_cells_nonzero"], (x > 0).sum(0))
    np.testing.assert_allclose(model.feature_metrics()["total_count"], x.sum(0))
    assert model.cell_metrics is not None
    np.testing.assert_allclose(model.cell_metrics["total_count"], x.sum(1))
    with np.errstate(divide="ignore", invalid="ignore"):
        np.testing.assert_allclose(model.cell_metrics["frac_count_first"], x[:, :2].sum(1) / x.sum(1), rtol=1e-6)


def test_dropping_the_padding_reads_every_cell_once():
    adata = AnnData(np.zeros((11, 2), dtype=np.float32))
    for strategy in ("same_order", "cache_efficient"):
        dataset = IterableDistributedAnnDataCollectionDataset(
            adata, batch_keys={}, batch_size=2, iteration_strategy=strategy, drop_padding_indices=True
        )
        cells = [c for rank in range(3) for batch in dataset._batch_indices(rank, 3, 0, 1) for c in batch]
        assert sorted(cells) == list(range(11))


def test_the_entropy_of_cells_of_few_counts():
    # the Chao-Shen estimate: all singletons (coverage taken as 1/T), one count, and no counts
    x = torch.tensor([[1.0, 1.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 0.0], [2.0, 1.0, 1.0]])
    model = QCMetrics(var_names_g=np.array(["a", "b", "c"]), n_obs=4)
    model(x_ng=x, var_names_g=np.array(["a", "b", "c"]), row_indices_n=torch.arange(4))
    entropy = model._cell_chunks[0][1]["entropy"]

    def chao_shen(counts):
        counts = np.asarray([c for c in counts if c > 0], dtype=np.float64)
        n, f1 = counts.sum(), (counts == 1).sum()
        f1 = n - 1 if f1 == n else f1
        p = (1 - f1 / n) * counts / n
        return -(p * np.log(p) / (1 - (1 - p) ** n)).sum()

    np.testing.assert_allclose(entropy[[0, 1, 3]], [chao_shen(r) for r in x[[0, 1, 3]].tolist()], rtol=1e-10)
    assert entropy[1] == 0 and np.isnan(entropy[2])


@pytest.mark.parametrize("n_batch", [1, 2])
def test_stored_zeros_are_not_detections(n_batch: int):
    genes = np.array(["a", "b", "c", "d"])
    # cell 1 has a stored zero among its counts, and cell 2 only stored zeros
    with_zeros = scipy.sparse.csr_matrix(
        (np.array([2.0, 1.0, 0.0, 3.0, 0.0, 0.0, 1.0], dtype=np.float32), [0, 2, 1, 3, 0, 2, 3], [0, 2, 4, 6, 7]),
        shape=(4, 4),
    )
    without_zeros = with_zeros.copy()
    without_zeros.eliminate_zeros()
    batch_index_n = torch.tensor([0, 1, 1, 0]) if n_batch > 1 else None

    def fit(x: scipy.sparse.csr_matrix) -> QCMetrics:
        model = QCMetrics(var_names_g=genes, feature_sets={"ab": ["a", "b"]}, n_batch=n_batch, n_obs=4)
        x_ng = to_torch_sparse_csr(x)
        model(x_ng=x_ng, var_names_g=genes, batch_index_n=batch_index_n, row_indices_n=torch.arange(4))
        return model

    model, expected = fit(with_zeros), fit(without_zeros)
    assert (with_zeros.data == 0).sum() == 3 and (without_zeros.data == 0).sum() == 0
    np.testing.assert_array_equal(model.n_cells_nonzero_bg.numpy(), expected.n_cells_nonzero_bg.numpy())
    np.testing.assert_array_equal(model.total_count_g.numpy(), expected.total_count_g.numpy())
    np.testing.assert_array_equal(model.feature_metrics()["n_cells_nonzero"], (without_zeros.toarray() > 0).sum(0))
    for name, values in expected._cell_chunks[0][1].items():
        np.testing.assert_array_equal(model._cell_chunks[0][1][name], values, err_msg=name)


@pytest.mark.parametrize("layout", ["csr", "coo"])
@pytest.mark.parametrize("ordering", [True, False])
def test_filter_of_sparse_tensors_on_the_device_path(layout: str, ordering: bool):
    # the path of sparse tensors on an accelerator, run here on the cpu
    rng = np.random.default_rng(0)
    x = scipy.sparse.random(5, 6, density=0.5, format="csr", random_state=rng, dtype=np.float32)
    x_ng = to_torch_sparse_csr(x) if layout == "csr" else to_torch_sparse_coo(x)
    names = np.array([f"g{i}" for i in range(6)])
    keep = ["g4", "g1", "g5"]
    filter = Filter(filter_list=keep, ordering=ordering)

    out = filter._forward_torch_sparse(x_ng, names)
    expected = filter(x_ng=torch.from_numpy(x.toarray()), var_names_g=names)
    out_x, expected_x = out["x_ng"], expected["x_ng"]
    assert isinstance(out_x, torch.Tensor) and isinstance(expected_x, torch.Tensor)
    assert out_x.layout == x_ng.layout
    np.testing.assert_array_equal(out_x.to_dense().numpy(), expected_x.numpy())
    np.testing.assert_array_equal(out["var_names_g"], expected["var_names_g"])
    # the columns of each row are in order (as the models that read sparse counts require)
    csr = scipy.sparse.csr_matrix(out_x.to_dense().numpy())
    assert csr.has_sorted_indices
    if layout == "csr":
        cols, crow = out_x.col_indices().numpy(), out_x.crow_indices().numpy()
        assert all((np.diff(cols[crow[i] : crow[i + 1]]) > 0).all() for i in range(5))
