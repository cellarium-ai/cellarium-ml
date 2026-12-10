# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

from typing import Any

from cellarium.ml import CellariumAnnDataDataModule
from cellarium.ml.api._datamodule_context import temporary_batch_keys
from cellarium.ml.utilities.data import AnnDataField


def train_batches_with_cell_names(datamodule: CellariumAnnDataDataModule) -> list[dict[str, Any]]:
    """
    The batches of one epoch of the training dataloader of ``datamodule``, with the names of their cells as
    ``obs_names_n``, which the training batches of the api do not have (only prediction reads them), for tests that
    check which cells an epoch reads.
    """
    with temporary_batch_keys(datamodule, {"obs_names_n": AnnDataField(attr="obs_names")}):
        return list(datamodule.train_dataloader())
