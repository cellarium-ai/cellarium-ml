# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

import lightning.pytorch as pl


class SaveFinalCheckpoint(pl.Callback):
    """
    Save a checkpoint of the module to ``path`` when training completes (not when it is interrupted), so that the
    trained module is at a known path, which the checkpoints of
    :class:`~lightning.pytorch.callbacks.ModelCheckpoint` (named after the epoch and the step) are not.

    Args:
        path: The file to save the checkpoint to, replacing any file there.
    """

    def __init__(self, path: str):
        self.path = path

    def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        trainer.save_checkpoint(self.path)
