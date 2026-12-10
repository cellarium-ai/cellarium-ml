# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import lightning.pytorch as pl
import numpy as np
import pytest
import torch

from cellarium.ml import CellariumAnnDataDataModule, CellariumModule
from cellarium.ml.core import datamodule as datamodule_module
from cellarium.ml.data import DistributedAnnDataCollection
from cellarium.ml.transforms import Filter, Log1p, NormalizeTotal
from cellarium.ml.utilities.core import train_val_split
from cellarium.ml.utilities.data import AnnDataField, collate_fn, densify
from tests.common import USE_CUDA, BoringModel, CrashingModel


@pytest.mark.parametrize(
    "accelerator",
    ["cpu", pytest.param("gpu", marks=pytest.mark.skipif(not USE_CUDA, reason="requires_cuda"))],
)
@pytest.mark.parametrize(
    "cpu_transforms",
    [None, [Filter(filter_list=["ENSG00000187642", "ENSG00000078808"])]],
    ids=[None, "cpu_filter"],
)
@pytest.mark.parametrize("transforms", [None, [NormalizeTotal(), Log1p()]], ids=[None, "normalize_log"])
@pytest.mark.parametrize("num_workers", [0, 2], ids=lambda n: f"{n}workers")
def test_cpu_transforms(
    tmp_path: Path, accelerator: str, num_workers: int, cpu_transforms: list | None, transforms: list | None
) -> None:
    datamodule = CellariumAnnDataDataModule(
        DistributedAnnDataCollection(
            filenames="https://storage.googleapis.com/dsp-cellarium-cas-public/test-data/test_0.h5ad",
            shard_size=100,
        ),
        batch_size=100,
        batch_keys={
            "x_ng": AnnDataField(attr="X", convert_fn=densify),
            "var_names_g": AnnDataField(attr="var_names"),
        },
        num_workers=num_workers,
        test_mode=False,
    )

    def _new_module():
        return CellariumModule(cpu_transforms=cpu_transforms, transforms=transforms, model=BoringModel())

    def _check_pipeline(module: CellariumModule):
        if cpu_transforms is not None:
            module_cpu_transforms = module.cpu_transforms
            for i, t in enumerate(cpu_transforms):
                assert isinstance(module_cpu_transforms[i], t.__class__)
        if transforms is not None:
            module_transforms = module.transforms
            for i, t in enumerate(transforms):
                assert isinstance(module_transforms[i], t.__class__)
        assert isinstance(module.model, BoringModel)

    def _check_transform_lists_match(iterable_modules1, iterable_modules2, message):
        if iterable_modules1 is None:
            iterable_modules1 = []
        if iterable_modules2 is None:
            iterable_modules2 = []
        for m1, m2 in zip(iterable_modules1, iterable_modules2):
            assert isinstance(m1, m2.__class__), message
        assert len(iterable_modules1) == len(iterable_modules2), "Transform lists different lengths"

    # no lightning
    print("Checking pipeline configuration when CellariumModule is not used with a lightning Trainer... ", end="")
    module = _new_module()
    module.configure_model()
    _check_pipeline(module)
    _check_transform_lists_match(
        (cpu_transforms if cpu_transforms else []) + (transforms if transforms else []),
        module.module_pipeline[:-1],
        "Transforms in CellariumModule.module_pipeline do not contain CPU transforms when used outside lightning",
    )
    print("✓")

    # lightning
    print("Checking pipeline configuration when CellariumModule is used after a lightning Trainer... ")
    module = _new_module()
    trainer = pl.Trainer(accelerator=accelerator, devices=1, max_steps=1, default_root_dir=tmp_path)
    trainer.fit(module, datamodule)
    _check_pipeline(module)
    _check_transform_lists_match(
        (cpu_transforms if cpu_transforms else []) + (transforms if transforms else []),
        module.module_pipeline[:-1],
        "Transforms in CellariumModule.module_pipeline are incorrect when used by lightning",
    )
    print("    ... ✓")

    # ensure the cpu_transforms were actually applied to the batches seen during training (i.e. that they
    # were correctly wired into the dataloader's collate_fn, not silently dropped)
    print("Checking that CPU transforms were actually applied to batches seen during training... ", end="")
    expected_num_genes = len(cpu_transforms[0].filter_list) if cpu_transforms is not None else 36601
    assert module.model.iter_data[0]["x_ng"].shape[1] == expected_num_genes
    print("✓")

    # ensure the data from the dataloader is not filtered
    print("Checking that the data from the dataloader is not filtered outside of the trainer... ", end="")
    for batch in datamodule.train_dataloader():
        x_ng = batch["x_ng"]
        assert x_ng.shape[1] == 36601  # full number of genes in test dataset
        break
    print("✓")

    # ensure loading from a checkpoint manually results in the correct location of transforms
    print(
        "Checking whether we can load a module from a checkpoint using CellariumModule.load_from_checkpoint()... ",
        end="",
    )
    ckpt_path = str(tmp_path / "lightning_logs/version_0/checkpoints/epoch=0-step=1.ckpt")
    loaded_module = CellariumModule.load_from_checkpoint(ckpt_path)
    print("✓")

    print("Ensuring the pipeline is correctly configured after loading from checkpoint... ")
    print("\nExpected cpu_transforms")
    print(cpu_transforms)
    print("Loaded cpu_transforms")
    print(loaded_module.cpu_transforms)
    _check_transform_lists_match(
        cpu_transforms,
        loaded_module.cpu_transforms,
        "CPU transforms do not match after loading from checkpoint manually",
    )

    print("\nExpected transforms")
    print(transforms)
    print("Loaded transforms")
    print(loaded_module.transforms)
    _check_transform_lists_match(
        transforms,
        loaded_module.transforms,
        "Transforms do not match after loading from checkpoint manually",
    )

    print("\nFull loaded module ---------")
    print(loaded_module)
    assert not loaded_module._cpu_transforms_applied_by_dataloader(), (
        "Upon manual loading (no trainer attached), CPU transforms should be included in module_pipeline"
    )
    print("    ... ✓")

    # ensure loading from a checkpoint at lightning `fit` time results in the correct location of transforms
    module = _new_module()
    trainer = pl.Trainer(accelerator=accelerator, devices=1, max_steps=2, default_root_dir=tmp_path)
    print("Training one more step starting from a checkpoint...")
    trainer.fit(module, datamodule, ckpt_path=ckpt_path)
    print("    ... ✓")

    print("Ensuring the pipeline is correctly configured in the restarted Trainer... ")
    assert isinstance(trainer.model, CellariumModule)  # mypy requires this for the following print statements
    print("\nExpected cpu_transforms")
    print(cpu_transforms)
    print("Loaded cpu_transforms")
    print(trainer.model.cpu_transforms)
    _check_transform_lists_match(
        cpu_transforms,
        trainer.model.cpu_transforms,
        "CPU transforms do not match after loading from checkpoint using lightning Trainer.fit(ckpt)",
    )

    print("\nExpected transforms")
    print(transforms)
    print("Loaded transforms")
    print(trainer.model.transforms)
    _check_transform_lists_match(
        transforms,
        trainer.model.transforms,
        "Transforms do not match after loading from checkpoint using lightning Trainer.fit(ckpt)",
    )

    print("\nFull loaded module ---------")
    print(trainer.model)
    assert not trainer.model._cpu_transforms_applied_by_dataloader(), (
        "After Trainer.fit() checkpoint restart finishes, CPU transforms should be included in module_pipeline"
    )
    print("    ... ✓")


def test_cpu_transforms_reverted_after_crash(tmp_path: Path) -> None:
    """
    A ``CellariumModule`` with ``cpu_transforms`` dispatches them to the datamodule's dataloader
    for the duration of the trainer run. This must not leak into later, unrelated use of the same
    (shared, long-lived) datamodule -- including when the run doesn't finish normally, e.g. because
    training raised an exception. Regression test for that scenario.
    """
    datamodule = CellariumAnnDataDataModule(
        DistributedAnnDataCollection(
            filenames="https://storage.googleapis.com/dsp-cellarium-cas-public/test-data/test_0.h5ad",
            shard_size=100,
        ),
        batch_size=100,
        batch_keys={
            "x_ng": AnnDataField(attr="X", convert_fn=densify),
            "var_names_g": AnnDataField(attr="var_names"),
        },
    )
    module = CellariumModule(
        cpu_transforms=[Filter(filter_list=["ENSG00000187642", "ENSG00000078808"])],
        model=CrashingModel(),
    )
    trainer = pl.Trainer(accelerator="cpu", devices=1, max_steps=1, default_root_dir=tmp_path)

    with pytest.raises(RuntimeError, match="Simulated training crash"):
        trainer.fit(module, datamodule)

    assert not module._cpu_transforms_applied_by_dataloader(), (
        "After a crash mid-training, CPU transforms should no longer be excluded from module_pipeline"
    )

    for batch in datamodule.train_dataloader():
        assert batch["x_ng"].shape[1] == 36601, (
            "After a crash mid-training, the datamodule's dataloader should no longer be filtered"
        )
        break


@pytest.mark.parametrize(
    "accelerator",
    ["cpu", pytest.param("gpu", marks=pytest.mark.skipif(not USE_CUDA, reason="requires_cuda"))],
)
@pytest.mark.parametrize("batch_size", [50, None])
def test_datamodule(tmp_path: Path, batch_size: int | None, accelerator: str) -> None:
    datamodule = CellariumAnnDataDataModule(
        DistributedAnnDataCollection(
            filenames="https://storage.googleapis.com/dsp-cellarium-cas-public/test-data/test_0.h5ad",
            shard_size=100,
        ),
        batch_size=100,
        batch_keys={
            "x_ng": AnnDataField(attr="X", convert_fn=densify),
        },
    )
    module = CellariumModule(model=BoringModel())
    trainer = pl.Trainer(accelerator=accelerator, devices=1, max_steps=1, default_root_dir=tmp_path)
    trainer.fit(module, datamodule)

    ckpt_path = str(tmp_path / "lightning_logs/version_0/checkpoints/epoch=0-step=1.ckpt")
    assert isinstance(datamodule.dadc, DistributedAnnDataCollection)
    adata = datamodule.dadc.adatas[0].adata
    kwargs = {"dadc": adata}
    if batch_size is not None:
        kwargs["batch_size"] = batch_size
    loaded_datamodule = CellariumAnnDataDataModule.load_from_checkpoint(ckpt_path, **kwargs)

    assert loaded_datamodule.batch_keys == datamodule.batch_keys
    assert loaded_datamodule.batch_size == batch_size or datamodule.batch_size
    assert loaded_datamodule.dadc is adata


@pytest.mark.parametrize(
    "n_samples, train_size, val_size, n_train_expected, n_val_expected",
    [
        (100, 0.8, 0.1, 80, 10),
        (100, 0.8, 0.2, 80, 20),
        (100, 80, 0.2, 80, 20),
        (100, 80, 20, 80, 20),
        (100, 80, None, 80, 20),
        (100, None, 20, 80, 20),
        (100, 0.8, None, 80, 20),
        (100, None, 0.2, 80, 20),
        (100, None, None, 100, 0),
    ],
)
def test_train_val_split(
    n_samples: int,
    train_size: float | int | None,
    val_size: float | int | None,
    n_train_expected: int,
    n_val_expected: int,
) -> None:
    n_train_actual, n_val_actual = train_val_split(n_samples, train_size, val_size)
    assert n_train_actual == n_train_expected
    assert n_val_actual == n_val_expected


def test_a_shared_value_is_sent_again_only_when_it_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(datamodule_module, "get_worker_info", lambda: SimpleNamespace(id=3))  # as in worker 3
    gene_names = iter([np.array(["a", "b"]), np.array(["a", "b"]), np.array(["a", "c"]), np.array(["a", "c"])])
    send = datamodule_module._SendSharedValuesOnce(lambda i: {"var_names_g": next(gene_names), "x_n": i})
    sent = [send(i) for i in range(4)]
    kinds = [type(batch["var_names_g"]) for batch in sent]
    assert kinds == [datamodule_module._SentValue, datamodule_module._SameValue] * 2

    received: dict = {}
    batches = [datamodule_module._put_back_shared_values(batch, received) for batch in sent]
    assert [list(batch["var_names_g"]) for batch in batches] == [["a", "b"]] * 2 + [["a", "c"]] * 2
    assert [batch["x_n"] for batch in batches] == [0, 1, 2, 3]
    with pytest.raises(RuntimeError, match="did not send"):
        datamodule_module._put_back_shared_values(sent[1], {})  # a reference to a value never received


def test_a_dataloader_with_workers_shares_tensors_by_file_name(monkeypatch: pytest.MonkeyPatch) -> None:
    strategies: list[str] = []
    monkeypatch.setattr(torch.multiprocessing, "set_sharing_strategy", strategies.append)
    dataset = torch.utils.data.TensorDataset(torch.zeros(1))
    datamodule_module.make_dataloader(dataset, collate_fn=collate_fn)
    assert strategies == []  # no workers: nothing is shared
    datamodule_module.make_dataloader(dataset, collate_fn=collate_fn, num_workers=1)
    assert strategies == ["file_system"]


# Run in a new process, which has never received a tensor from a worker: a process that has keeps the connection to
# that worker's torch_shm_manager, and the workers that it starts later inherit it and use that manager (whose own
# worker may be gone) rather than start their own. And the abort that this checks for must not take pytest with it.
_INTERRUPT_EVERY_PROCESS = """
import os
import signal
import time

import numpy as np

from cellarium.ml.core.datamodule import make_dataloader
from cellarium.ml.utilities.data import collate_fn


def children(pid):
    found = []
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                with open(f"/proc/{entry}/stat") as stat:
                    fields = stat.read().rsplit(")", 1)[1].split()  # after the name, which may have spaces
            except OSError:  # the process is gone
                continue
            if int(fields[1]) == pid:
                found.append(int(entry))
    return found


def descendants(pid):
    kids = children(pid)
    return kids + [grandchild for kid in kids for grandchild in descendants(kid)]


def name(pid):
    with open(f"/proc/{pid}/comm") as comm:
        return comm.read().strip()


loader = make_dataloader([{"x_ng": np.zeros((1, 1000), dtype=np.float32)}] * 8, collate_fn=collate_fn, num_workers=2)
iterator = iter(loader)
batch = next(iterator)  # in a shared-memory file of a worker's torch_shm_manager
processes = descendants(os.getpid())
assert any(name(pid).startswith("torch_shm_manag") for pid in processes), [name(pid) for pid in processes]
for pid in processes:  # as Jupyter in VS Code interrupts a kernel
    try:
        os.kill(pid, signal.SIGINT)
    except ProcessLookupError:
        pass
time.sleep(1)  # for a process that SIGINT kills to be gone
# if the managers are gone, freeing a batch or receiving one fails (torch aborts the process, or raises), and if the
# workers are gone, the iteration fails
del batch
for batch in iterator:
    pass
"""


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="finds the processes of the dataloader in /proc")
def test_an_interrupt_of_the_dataloader_processes_does_not_abort_the_main_process() -> None:
    # Jupyter in VS Code interrupts a kernel by sending SIGINT to each of its descendants: a torch_shm_manager that
    # died of it would make torch fail as the process next frees or receives a tensor whose file it managed (often by
    # aborting the process: a crash of the kernel), and a worker that died of it would end the iteration
    result = subprocess.run(
        [sys.executable, "-c", _INTERRUPT_EVERY_PROCESS], capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, f"exit code {result.returncode}:\n{result.stderr[-3000:]}"
