# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

import math
import os
from pathlib import Path
from typing import Literal

import lightning.pytorch as pl
import numpy as np
import pytest
import torch
from anndata import AnnData
from lightning.pytorch.strategies import DDPStrategy

from cellarium.ml import CellariumModule
from cellarium.ml.data import DistributedAnnDataCollection, IterableDistributedAnnDataCollectionDataset
from cellarium.ml.models import OnePassMeanVarStd
from cellarium.ml.transforms import Log1p, NormalizeTotal
from cellarium.ml.utilities.data import AnnDataField, collate_fn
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


# @pytest.mark.parametrize("shuffle", [False, True])
# @pytest.mark.parametrize("num_workers", [0, 2])
# @pytest.mark.parametrize("batch_size", [1, 2, 3])
# @pytest.mark.parametrize("algorithm", ["naive", "shifted_data"])
@pytest.mark.parametrize(
    "shuffle,num_workers,batch_size,algorithm",
    [
        # num_workers=0: cover all batch sizes, both shuffle states, both algorithms
        (False, 0, 1, "naive"),
        (True, 0, 2, "naive"),
        (False, 0, 3, "shifted_data"),
        (True, 0, 1, "shifted_data"),
        # num_workers=2: one representative case per algorithm to exercise worker plumbing
        (True, 2, 2, "naive"),
        (True, 2, 3, "shifted_data"),
    ],
)
def test_onepass_mean_var_std_multi_device(
    adata: AnnData,
    dadc: DistributedAnnDataCollection,
    shuffle: bool,
    num_workers: int,
    batch_size: int,
    algorithm: Literal["naive", "shifted_data"],
):
    devices = int(os.environ.get("TEST_DEVICES", "1"))
    # prepare dataloader
    dataset = IterableDistributedAnnDataCollectionDataset(
        dadc,
        batch_keys={
            "x_ng": AnnDataField("X"),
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
    model = OnePassMeanVarStd(var_names_g=dadc.var_names, algorithm=algorithm)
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


@pytest.mark.parametrize("algorithm", ["naive", "shifted_data"])
def test_load_from_checkpoint_multi_device(tmp_path: Path, algorithm: Literal["naive", "shifted_data"]):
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
    model = OnePassMeanVarStd(var_names_g=var_names_g, algorithm=algorithm)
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
    np.testing.assert_allclose(model.x_shift_bg, loaded_model.x_shift_bg, atol=1e-6)
    assert model.algorithm == loaded_model.algorithm


@pytest.mark.parametrize("algorithm", ["naive", "shifted_data"])
def test_cell_count_is_exact_beyond_float32_integers(algorithm: Literal["naive", "shifted_data"]):
    """A float32 count would stay at 2**24 when 1 is added to it."""
    var_names_g = np.array(["x"])
    onepass = OnePassMeanVarStd(var_names_g=var_names_g, algorithm=algorithm)
    assert onepass.x_size_b.dtype == torch.int64
    onepass.x_size_b[0] = 2**24
    onepass(x_ng=torch.ones(3, 1), var_names_g=var_names_g)
    assert onepass.x_size_b[0].item() == 2**24 + 3


@pytest.mark.parametrize("mean", [1, 100])
@pytest.mark.parametrize("accumulator_dtype", ["float32", "float64"])
@pytest.mark.parametrize("algorithm", ["naive", "shifted_data"])
def test_accuracy(
    mean: float, accumulator_dtype: Literal["float32", "float64"], algorithm: Literal["naive", "shifted_data"]
):
    n_trials = 5_000_000
    std = 0.1
    x = mean + std * torch.randn(n_trials, dtype=torch.float64)

    onepass = OnePassMeanVarStd(var_names_g=np.array(["x"]), algorithm=algorithm, accumulator_dtype=accumulator_dtype)
    for chunk in x.float().split(1000):
        onepass(x_ng=chunk[:, None], var_names_g=["x"])

    x = x.float().double()  # the data that the model saw
    mean_expected = x.mean().item()
    mean_actual = onepass.mean_g[0].item()
    assert mean_actual == pytest.approx(mean_expected, rel=1e-5)

    var_expected = x.var(correction=1).item()
    var_actual = onepass.var_g[0].item()
    if algorithm == "naive" and accumulator_dtype == "float32" and mean == 100:
        with pytest.raises(AssertionError):
            assert var_actual == pytest.approx(var_expected, rel=1e-3)
    else:
        assert var_actual == pytest.approx(var_expected, rel=1e-3)


def test_statistics_are_float32_whatever_the_accumulators():
    onepass = OnePassMeanVarStd(var_names_g=np.array(["a", "b"]), n_batch=2, output_path=None)
    assert onepass.x_sums_bg.dtype == torch.float64
    onepass(x_ng=torch.ones(3, 2), var_names_g=np.array(["a", "b"]), batch_index_n=torch.tensor([0, 1, 1]))
    for statistic in (onepass.mean_g, onepass.var_g, onepass.std_g, onepass.batch_mean_bg, onepass.batch_var_bg):
        assert statistic.dtype == torch.float32


def test_rejects_unknown_options():
    with pytest.raises(ValueError, match="accumulator_dtype"):
        OnePassMeanVarStd(var_names_g=np.array(["a"]), accumulator_dtype="float16")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="algorithm"):
        OnePassMeanVarStd(var_names_g=np.array(["a"]), algorithm="welford")  # type: ignore[arg-type]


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


def test_shifts_are_set_per_batch_when_a_batch_first_appears():
    n_genes = 4
    var_names = np.array([f"gene_{i}" for i in range(n_genes)])
    model = OnePassMeanVarStd(var_names_g=var_names, n_batch=3, output_path=None)

    def step(x: np.ndarray, batch: list[int]) -> None:
        model(x_ng=torch.tensor(x, dtype=torch.float32), var_names_g=var_names, batch_index_n=torch.tensor(batch))

    # batches 0 and 1 are in the first step, batch 2 is not
    step(np.array([[1, 2, 3, 4], [3, 4, 5, 6], [10, 10, 10, 10]]), [0, 0, 1])
    assert model.x_shift_set_b.tolist() == [True, True, False]
    assert not model._shifts_complete
    torch.testing.assert_close(model.x_shift_bg[0].float(), torch.tensor([2.0, 3.0, 4.0, 5.0]))
    torch.testing.assert_close(model.x_shift_bg[1].float(), torch.tensor([10.0, 10.0, 10.0, 10.0]))

    # batch 2 appears in the second step, and the shifts of 0 and 1 stay as they were
    step(np.array([[100, 200, 300, 400], [20, 20, 20, 20], [50, 60, 70, 80]]), [2, 1, 2])
    assert model.x_shift_set_b.tolist() == [True, True, True]
    assert model._shifts_complete
    torch.testing.assert_close(model.x_shift_bg[2].float(), torch.tensor([75.0, 130.0, 185.0, 240.0]))  # type: ignore[unreachable]
    torch.testing.assert_close(model.x_shift_bg[1].float(), torch.tensor([10.0, 10.0, 10.0, 10.0]))
    assert model.x_size_b.tolist() == [2, 2, 2]

    # whatever the shifts, the mean is the mean of the counts of the batch
    torch.testing.assert_close(
        model.batch_mean_bg, torch.tensor([[2.0, 3.0, 4.0, 5.0], [15.0, 15.0, 15.0, 15.0], [75.0, 130.0, 185.0, 240.0]])
    )


def test_naive_algorithm_does_not_shift():
    var_names = np.array(["a"])
    model = OnePassMeanVarStd(var_names_g=var_names, algorithm="naive", output_path=None)
    model(x_ng=torch.tensor([[1.0], [3.0]]), var_names_g=var_names)
    assert not model.x_shift_set_b.any() and (model.x_shift_bg == 0).all()
    assert model.x_sums_bg.item() == 4.0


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
    assert same.x_sums_bg.dtype == torch.float32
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


@pytest.mark.parametrize("batch_size", [1, 4])
def test_per_batch_statistics_multi_device(tmp_path: Path, batch_size: int):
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

    model = OnePassMeanVarStd(var_names_g=var_names, n_batch=n_batch, output_path=None)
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
    expected_mean_bg = np.stack([x64[batch_index == b].mean(0) for b in range(n_batch)])
    expected_var_bg = np.stack([x64[batch_index == b].var(0, ddof=1) for b in range(n_batch)])
    assert model.x_size_b.tolist() == np.bincount(batch_index, minlength=n_batch).tolist()
    np.testing.assert_allclose(model.batch_mean_bg, expected_mean_bg, rtol=1e-6)
    np.testing.assert_allclose(model.batch_var_bg, expected_var_bg, rtol=1e-6)
    np.testing.assert_allclose(model.mean_g, x64.mean(0), rtol=1e-6)
    np.testing.assert_allclose(model.var_g, x64.var(0, ddof=1), rtol=1e-6)
