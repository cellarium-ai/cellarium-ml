# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

import math
import os
from pathlib import Path
from typing import Literal

import lightning.pytorch as pl
import numpy as np
import pytest
import scipy.sparse
import torch
from anndata import AnnData
from lightning.pytorch.strategies import DDPStrategy

from cellarium.ml import CellariumModule
from cellarium.ml.data import DistributedAnnDataCollection, IterableDistributedAnnDataCollectionDataset
from cellarium.ml.models import OnePassMeanVarStd
from cellarium.ml.transforms import Log1p, NormalizeTotal
from cellarium.ml.utilities.data import AnnDataField, collate_fn, to_torch_sparse_coo, to_torch_sparse_csr
from tests.common import BoringDataset, BoringDatasetSCVI


@pytest.fixture
def adata():
    n_cell, g_gene = 12, 5
    rng = np.random.default_rng(1465)
    X = rng.integers(10, size=(n_cell, g_gene))
    return AnnData(X, dtype=X.dtype)


@pytest.fixture
def dadc(adata: AnnData, tmp_path: Path):
    # save anndata files
    limits = [2, 5, 12]
    for i, limit in enumerate(zip([0] + limits, limits)):
        sliced_adata = adata[slice(*limit)]
        sliced_adata.write(os.path.join(tmp_path, f"adata.00{i}.h5ad"))

    # distributed anndata
    filenames = str(os.path.join(tmp_path, "adata.{000..002}.h5ad"))
    return DistributedAnnDataCollection(
        filenames,
        limits,
        max_cache_size=2,  # allow max_cache_size=2 for IterableDistributedAnnDataCollectionDataset
        cache_size_strictly_enforced=True,
    )


def _sparse_csr(x: np.ndarray) -> torch.Tensor:
    """A dense numpy batch as the sparse CSR tensor that a dataloader sends (module level: workers pickle it)."""
    return to_torch_sparse_csr(scipy.sparse.csr_matrix(x))


@pytest.mark.parametrize(
    "shuffle,num_workers,batch_size,sparse",
    [
        # num_workers=0: cover all batch sizes, both shuffle states, dense and sparse counts
        (False, 0, 1, False),
        (True, 0, 2, False),
        (False, 0, 3, True),
        (True, 0, 1, True),
        # num_workers=2: one representative case of each to exercise worker plumbing
        (True, 2, 2, False),
        (True, 2, 3, True),
    ],
)
def test_onepass_mean_var_std_multi_device(
    adata: AnnData,
    dadc: DistributedAnnDataCollection,
    shuffle: bool,
    num_workers: int,
    batch_size: int,
    sparse: bool,
):
    devices = int(os.environ.get("TEST_DEVICES", "1"))
    # prepare dataloader
    dataset = IterableDistributedAnnDataCollectionDataset(
        dadc,
        batch_keys={
            "x_ng": AnnDataField("X", convert_fn=_sparse_csr) if sparse else AnnDataField("X"),  # type: ignore[arg-type]
            "var_names_g": AnnDataField("var_names"),
        },
        batch_size=batch_size,
        shuffle=shuffle,
    )
    data_loader = torch.utils.data.DataLoader(
        dataset,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )
    transforms = [NormalizeTotal(target_count=10_000), Log1p()]

    # fit
    model = OnePassMeanVarStd(var_names_g=dadc.var_names)
    module = CellariumModule(transforms=transforms, model=model)
    strategy = DDPStrategy(broadcast_buffers=False) if devices > 1 else "auto"
    trainer = pl.Trainer(
        barebones=True,
        accelerator="cpu",
        devices=devices,
        max_epochs=1,  # one pass
        strategy=strategy,  # type: ignore[arg-type]
    )
    trainer.fit(module, train_dataloaders=data_loader)

    # run tests only for rank 0
    if trainer.global_rank != 0:
        return

    # actual mean, var, and std
    actual_mean = model.mean_g
    actual_var = model.var_g
    actual_std = model.std_g

    # expected mean, var, and std
    batch = {"x_ng": torch.from_numpy(adata.X)}
    for transform in transforms:
        batch = transform(**batch)
    x = batch["x_ng"]
    # the sample variance, as scanpy computes it
    expected_mean = torch.mean(x, dim=0)
    expected_var = torch.var(x, dim=0, correction=1)
    expected_std = torch.std(x, dim=0, correction=1)

    np.testing.assert_allclose(expected_mean, actual_mean, atol=1e-5)
    np.testing.assert_allclose(expected_var, actual_var, atol=1e-4)
    np.testing.assert_allclose(expected_std, actual_std, atol=1e-4)


def test_load_from_checkpoint_multi_device(tmp_path: Path):
    n, g = 3, 2
    var_names_g = np.array([f"gene_{i}" for i in range(g)])
    devices = int(os.environ.get("TEST_DEVICES", "1"))
    # dataloader
    train_loader = torch.utils.data.DataLoader(
        BoringDataset(
            np.random.randn(n, g),
            var_names_g,
        ),
        collate_fn=collate_fn,
    )
    # model
    model = OnePassMeanVarStd(var_names_g=var_names_g)
    module = CellariumModule(model=model)
    # trainer
    strategy = DDPStrategy(broadcast_buffers=False) if devices > 1 else "auto"
    trainer = pl.Trainer(
        accelerator="cpu",
        strategy=strategy,  # type: ignore[arg-type]
        devices=devices,
        max_epochs=1,
        default_root_dir=tmp_path,
    )
    # fit
    trainer.fit(module, train_dataloaders=train_loader)

    # run tests only for rank 0
    if trainer.global_rank != 0:
        return

    # load model from checkpoint
    ckpt_path = tmp_path / f"lightning_logs/version_0/checkpoints/epoch=0-step={math.ceil(n / devices)}.ckpt"
    assert ckpt_path.is_file()
    loaded_model = CellariumModule.load_from_checkpoint(ckpt_path).model
    assert isinstance(loaded_model, OnePassMeanVarStd)
    # assert
    np.testing.assert_allclose(model.mean_g, loaded_model.mean_g, atol=1e-6)
    np.testing.assert_allclose(model.var_g, loaded_model.var_g, atol=1e-6)
    np.testing.assert_allclose(model.std_g, loaded_model.std_g, atol=1e-6)
    np.testing.assert_allclose(model._m2(), loaded_model._m2(), atol=1e-6)
    assert model.x_size_b.tolist() == loaded_model.x_size_b.tolist()


def test_cell_count_is_exact_beyond_float32_integers():
    """A float32 count would stay at 2**24 when 1 is added to it."""
    var_names_g = np.array(["x"])
    onepass = OnePassMeanVarStd(var_names_g=var_names_g)
    assert onepass.x_size_b.dtype == torch.int64
    onepass.x_size_b[0] = 2**24
    onepass(x_ng=torch.ones(3, 1), var_names_g=var_names_g)
    assert onepass.x_size_b[0].item() == 2**24 + 3


@pytest.mark.parametrize("mean", [1, 100])
@pytest.mark.parametrize("accumulator_dtype", ["float32", "float64"])
def test_accuracy(mean: float, accumulator_dtype: Literal["float32", "float64"]):
    """
    A variance 1e-6 of the squared mean: the sum of squares of the values would lose it entirely in float32, the
    merged deviations from the means do not.
    """
    n_trials = 5_000_000
    std = 0.1
    x = mean + std * torch.randn(n_trials, dtype=torch.float64)

    onepass = OnePassMeanVarStd(var_names_g=np.array(["x"]), accumulator_dtype=accumulator_dtype)
    for chunk in x.float().split(1000):
        onepass(x_ng=chunk[:, None], var_names_g=["x"])

    x = x.float().double()  # the data that the model saw
    mean_expected = x.mean().item()
    mean_actual = onepass.mean_g[0].item()
    assert mean_actual == pytest.approx(mean_expected, rel=1e-5)

    var_expected = x.var(correction=1).item()
    var_actual = onepass.var_g[0].item()
    assert var_actual == pytest.approx(var_expected, rel=1e-3)


def test_statistics_are_float32_whatever_the_accumulators():
    onepass = OnePassMeanVarStd(var_names_g=np.array(["a", "b"]), n_batch=2, output_path=None)
    assert onepass.x_mean_bg.dtype == torch.float64
    onepass(x_ng=torch.ones(3, 2), var_names_g=np.array(["a", "b"]), batch_index_n=torch.tensor([0, 1, 1]))
    for statistic in (onepass.mean_g, onepass.var_g, onepass.std_g, onepass.batch_mean_bg, onepass.batch_var_bg):
        assert statistic.dtype == torch.float32


def test_rejects_unknown_options():
    with pytest.raises(ValueError, match="accumulator_dtype"):
        OnePassMeanVarStd(var_names_g=np.array(["a"]), accumulator_dtype="float16")  # type: ignore[arg-type]


def test_variance_of_a_single_cell_is_zero_and_of_no_cells_nan():
    """As in scanpy: a batch of one cell has variance 0 (no Bessel's correction), one without cells NaN."""
    var_names = np.array(["a", "b"])
    onepass = OnePassMeanVarStd(var_names_g=var_names, n_batch=3, output_path=None)
    x = torch.tensor([[1.0, 2.0], [3.0, 5.0], [7.0, 11.0]])
    onepass(x_ng=x, var_names_g=var_names, batch_index_n=torch.tensor([0, 0, 1]))

    torch.testing.assert_close(onepass.batch_mean_bg[:2], torch.tensor([[2.0, 3.5], [7.0, 11.0]]))
    torch.testing.assert_close(onepass.batch_var_bg[:2], torch.tensor([[2.0, 4.5], [0.0, 0.0]]))
    assert onepass.batch_mean_bg[2].isnan().all() and onepass.batch_var_bg[2].isnan().all()
    # the empty batch does not count in the statistics of all the cells
    torch.testing.assert_close(onepass.mean_g, x.mean(0))
    torch.testing.assert_close(onepass.var_g, x.var(0, correction=1))


def _sparse_counts(rng: np.random.Generator, n: int, g: int) -> np.ndarray:
    """Counts with most entries zero, some genes much larger than others, a row of zeros and a gene of zeros."""
    x = rng.poisson(0.3, size=(n, g)) * rng.uniform(1, 1000, size=g)
    x[3] = 0
    x[:, 1] = 0
    return x.astype(np.float32)


def _layout(x: np.ndarray, layout: str) -> torch.Tensor:
    dense = torch.from_numpy(x)
    if layout == "csr":
        return _sparse_csr(x)
    if layout == "coo":
        return to_torch_sparse_coo(scipy.sparse.csr_matrix(x))
    return dense


@pytest.mark.parametrize("layout", ["csr", "coo"])
@pytest.mark.parametrize("n_batch", [1, 3])
@pytest.mark.parametrize("accumulator_dtype", ["float32", "float64"])
def test_sparse_counts_give_the_statistics_of_the_dense_counts(
    layout: str, n_batch: int, accumulator_dtype: Literal["float32", "float64"]
):
    rng = np.random.default_rng(7)
    n, g = 40, 6
    var_names = np.array([f"gene_{i}" for i in range(g)])
    x = _sparse_counts(rng, n, g)
    batch_index = rng.integers(0, n_batch, size=n)
    if n_batch > 1:
        batch_index[:8] = 0  # the first minibatch has only batch 0: the others first appear later

    models = {}
    for each in ("dense", layout):
        model = OnePassMeanVarStd(
            var_names_g=var_names, n_batch=n_batch, output_path=None, accumulator_dtype=accumulator_dtype
        )
        for start in range(0, n, 8):
            rows = slice(start, start + 8)
            model(
                x_ng=_layout(x[rows], each),
                var_names_g=var_names,
                batch_index_n=torch.from_numpy(batch_index[rows]) if n_batch > 1 else None,
            )
        models[each] = model

    rtol = 1e-12 if accumulator_dtype == "float64" else 1e-5
    dense, sparse = models["dense"], models[layout]
    assert sparse.x_size_b.tolist() == dense.x_size_b.tolist()
    torch.testing.assert_close(sparse.x_mean_bg, dense.x_mean_bg, rtol=rtol, atol=0)
    torch.testing.assert_close(sparse.x_m2_bg, dense.x_m2_bg, rtol=rtol, atol=0)

    # and both are the statistics of the counts
    x64 = x.astype(np.float64)
    expected_var_bg = np.stack([x64[batch_index == b].var(0, ddof=1) for b in range(n_batch)])
    np.testing.assert_allclose(sparse.batch_var_bg, expected_var_bg, rtol=1e-5)
    np.testing.assert_allclose(sparse.var_g, x64.var(0, ddof=1), rtol=1e-5)


@pytest.mark.parametrize("layout", ["csr", "coo"])
def test_sparse_counts_not_in_canonical_format_are_rejected(layout: str):
    var_names = np.array(["a", "b", "c"])
    # row 0 has column 1 twice: a duplicate, which would make the variance wrong
    row, col, values = torch.tensor([0, 0, 0, 1]), torch.tensor([0, 1, 1, 2]), torch.tensor([1.0, 2.0, 3.0, 4.0])
    if layout == "csr":
        x = torch.sparse_csr_tensor(torch.tensor([0, 3, 4]), col, values, size=(2, 3))
    else:
        x = torch.sparse_coo_tensor(torch.stack([row, col]), values, size=(2, 3))  # not coalesced
    model = OnePassMeanVarStd(var_names_g=var_names, output_path=None)
    with pytest.raises(ValueError, match="canonical format: 1 stored entries"):
        model(x_ng=x, var_names_g=var_names)


def test_sparse_format_is_checked_after_the_first_minibatch_and_at_the_end():
    """The first minibatch is checked at once; the later ones are counted, and checked at the end of the epoch."""
    var_names = np.array(["a", "b"])
    model = OnePassMeanVarStd(var_names_g=var_names, output_path=None)
    model(x_ng=_sparse_csr(np.array([[1.0, 2.0]], dtype=np.float32)), var_names_g=var_names)
    unsorted = torch.sparse_csr_tensor(torch.tensor([0, 2]), torch.tensor([1, 0]), torch.tensor([2.0, 1.0]), (1, 2))
    model(x_ng=unsorted, var_names_g=var_names)  # counted, not raised

    trainer = pl.Trainer(barebones=True, accelerator="cpu", devices=1)
    with pytest.raises(ValueError, match="canonical format"):
        model.on_train_epoch_end(trainer)


def _fit_batches(var_names: np.ndarray, chunks: list[tuple[np.ndarray, np.ndarray]], n_batch: int):
    model = OnePassMeanVarStd(var_names_g=var_names, n_batch=n_batch, output_path=None)
    for x, batch in chunks:
        model(x_ng=torch.from_numpy(x), var_names_g=var_names, batch_index_n=torch.from_numpy(batch))
    return model


def test_load_moments_from_another_model_with_the_same_batches_or_pooled():
    rng = np.random.default_rng(0)
    var_names = np.array(["a", "b", "c"])
    x = rng.poisson(5.0, size=(50, 3)).astype(np.float32) * rng.uniform(1, 100, size=3).astype(np.float32)
    batch = rng.integers(0, 4, size=50)
    source = _fit_batches(var_names, [(x[:20], batch[:20]), (x[20:], batch[20:])], n_batch=4)

    same = OnePassMeanVarStd(var_names_g=var_names, n_batch=4, output_path=None, accumulator_dtype="float32")
    same.load_moments_from(source)
    assert same.x_mean_bg.dtype == torch.float32
    torch.testing.assert_close(same.batch_mean_bg, source.batch_mean_bg)
    torch.testing.assert_close(same.batch_var_bg, source.batch_var_bg)
    assert same.x_size_b.tolist() == source.x_size_b.tolist()

    pooled = OnePassMeanVarStd(var_names_g=var_names, n_batch=1, output_path=None)
    pooled.load_moments_from(source)
    expected = _fit_batches(var_names, [(x, np.zeros(50, dtype=np.int64))], n_batch=1)
    torch.testing.assert_close(pooled.mean_g, expected.mean_g)
    torch.testing.assert_close(pooled.var_g, expected.var_g)
    assert pooled.x_size_b.tolist() == [50]

    # and training on goes on from them
    more = rng.poisson(5.0, size=(10, 3)).astype(np.float32)
    pooled(x_ng=torch.from_numpy(more), var_names_g=var_names)
    torch.testing.assert_close(pooled.var_g, torch.from_numpy(np.concatenate([x, more])).var(0, correction=1))

    with pytest.raises(ValueError, match="numbers of batches"):
        OnePassMeanVarStd(var_names_g=var_names, n_batch=2, output_path=None).load_moments_from(source)

    # the statistics of 100 times the values
    scaled = OnePassMeanVarStd(var_names_g=var_names, n_batch=4, output_path=None)
    scaled.load_moments_from(source, scale=100.0)
    torch.testing.assert_close(scaled.batch_mean_bg, 100 * source.batch_mean_bg)
    torch.testing.assert_close(scaled.batch_var_bg, 1e4 * source.batch_var_bg)


@pytest.mark.parametrize("variance", [True, False])
@pytest.mark.parametrize("batch_size", [1, 4])
def test_per_batch_statistics_multi_device(tmp_path: Path, batch_size: int, variance: bool):
    """
    With several devices (TEST_DEVICES=2), every process has other cells of each batch, and its own shifts: the
    processes combine their statistics at the end of the epoch, and every process has those of all the cells.
    """
    devices = int(os.environ.get("TEST_DEVICES", "1"))
    rng = np.random.default_rng(3)
    n, n_batch = 30, 3
    var_names = np.array([f"gene_{i}" for i in range(4)])
    scale_g = np.array([1.0, 10.0, 1000.0, 1e5], dtype=np.float32)
    x = (rng.poisson(3.0, size=(n, 4)) * scale_g).astype(np.float32)
    batch_index = rng.integers(0, n_batch, size=n)
    batch_index[:n_batch] = np.arange(n_batch)  # every batch has cells
    loader = torch.utils.data.DataLoader(
        BoringDatasetSCVI(x, batch_index, var_names), batch_size=batch_size, collate_fn=collate_fn
    )

    model = OnePassMeanVarStd(var_names_g=var_names, n_batch=n_batch, output_path=None, variance=variance)
    module = CellariumModule(model=model)
    strategy = DDPStrategy(broadcast_buffers=False) if devices > 1 else "auto"
    trainer = pl.Trainer(
        barebones=True,
        accelerator="cpu",
        devices=devices,
        max_epochs=1,
        strategy=strategy,  # type: ignore[arg-type]
    )
    trainer.fit(module, train_dataloaders=loader)

    # every process (not only rank 0) has the statistics of all the cells
    x64 = x.astype(np.float64)
    expected_sum_bg = np.stack([x64[batch_index == b].sum(0) for b in range(n_batch)])
    assert model.x_size_b.tolist() == np.bincount(batch_index, minlength=n_batch).tolist()
    np.testing.assert_array_equal(model.x_sum_bg, expected_sum_bg)  # integer counts: exact
    np.testing.assert_allclose(model.batch_mean_bg, expected_sum_bg / model.x_size_b[:, None].numpy(), rtol=1e-6)
    np.testing.assert_allclose(model.mean_g, x64.mean(0), rtol=1e-6)
    if not variance:
        with pytest.raises(ValueError, match="variance=False"):
            model.batch_var_bg
        return
    expected_var_bg = np.stack([x64[batch_index == b].var(0, ddof=1) for b in range(n_batch)])
    np.testing.assert_allclose(model.batch_var_bg, expected_var_bg, rtol=1e-6)
    np.testing.assert_allclose(model.var_g, x64.var(0, ddof=1), rtol=1e-6)


@pytest.mark.parametrize("layout", ["dense", "csr", "coo"])
def test_sums_without_variances(layout: str):
    """Without variances the sums of a minibatch go straight into those of the batches: exact for integer counts."""
    rng = np.random.default_rng(0)
    var_names = np.array(["a", "b", "c", "d"])
    x = np.rint(_sparse_counts(rng, 40, 4))
    batch = rng.integers(0, 3, size=40)
    model = OnePassMeanVarStd(var_names_g=var_names, n_batch=3, output_path=None, variance=False)
    assert model.x_m2_bg is None
    for rows in np.array_split(np.arange(40), 3):
        model(x_ng=_layout(x[rows], layout), var_names_g=var_names, batch_index_n=torch.from_numpy(batch[rows]))
    expected = np.stack([x[batch == b].sum(0) for b in range(3)])
    np.testing.assert_array_equal(model.x_sum_bg, expected)
    np.testing.assert_allclose(model.x_mean_bg, expected / np.bincount(batch)[:, None])

    # the sums of a model with variances serve one without them, not the other way around
    with_variance = _fit_batches(var_names, [(x, batch)], n_batch=3)
    without = OnePassMeanVarStd(var_names_g=var_names, n_batch=3, output_path=None, variance=False)
    without.load_moments_from(with_variance)
    torch.testing.assert_close(without.x_sum_bg, model.x_sum_bg)
    with pytest.raises(ValueError, match="no variances"):
        with_variance.load_moments_from(model)


def test_loads_a_checkpoint_of_the_means():
    """A state dict saved when the model kept the means rather than the sums is converted."""
    var_names = np.array(["a", "b"])
    x = np.array([[1.0, 2.0], [3.0, 5.0], [4.0, 0.0]], dtype=np.float32)
    source = _fit_batches(var_names, [(x, np.array([0, 0, 1]))], n_batch=2)
    old = {"x_size_b": source.x_size_b, "x_mean_bg": source.x_mean_bg, "x_m2_bg": source.x_m2_bg}
    old.update({name: value for name, value in source.state_dict().items() if name not in ("x_sum_bg",)})
    loaded = OnePassMeanVarStd(var_names_g=var_names, n_batch=2, output_path=None)
    loaded.load_state_dict(old)
    torch.testing.assert_close(loaded.x_sum_bg, source.x_sum_bg)
    torch.testing.assert_close(loaded.batch_var_bg, source.batch_var_bg)
