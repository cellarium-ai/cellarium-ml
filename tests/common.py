# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import torch

from cellarium.ml.models import CellariumModel
from cellarium.ml.utilities.distributed import GatherLayer, get_rank_and_num_replicas

USE_CUDA = torch.cuda.is_available()


def moto_s3_client(endpoint: str):
    """A boto3 S3 client for the moto server at ``endpoint`` (the fixture ``moto_s3_endpoint``), with credentials of
    its own, to set up buckets."""
    import boto3

    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        region_name="us-east-1",
        aws_access_key_id="testing",
        aws_secret_access_key="testing",
    )


class BoringDataset(torch.utils.data.Dataset):
    """A simple dataset for testing purposes."""

    def __init__(
        self,
        data: np.ndarray,
        var_names: np.ndarray | None = None,
        obs_names: np.ndarray | None = None,
        y: np.ndarray | None = None,
        y_categories: np.ndarray | None = None,
    ) -> None:
        self.data = data
        self.var_names = var_names
        self.obs_names = obs_names
        self.y = y
        self.y_categories = y_categories

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        data = {"x_ng": self.data[idx, None]}
        if self.var_names is not None:
            data["var_names_g"] = self.var_names
        if self.obs_names is not None:
            data["obs_names_n"] = self.obs_names[idx, None]
        if self.y is not None:
            data["y_n"] = self.y[idx, None]
        if self.y_categories is not None:
            data["y_categories"] = self.y_categories
        return data


class BoringDatasetSCVI(BoringDataset):
    """A simple dataset for testing purposes that includes batch_index_n."""

    def __init__(self, data: np.ndarray, batch_index_n: np.ndarray, var_names: np.ndarray | None = None) -> None:
        self.batch_index_n = batch_index_n
        super().__init__(data=data, var_names=var_names)

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        return super().__getitem__(idx) | {"batch_index_n": self.batch_index_n[idx, None]}


class BoringModel(CellariumModel):
    """
    This model appends a batch input to an :attr:`iter_data` list at each iteration.
    Its intended use is for testing purposes where batch inputs can be inspected after
    iteration over the dataset with ``Trainer.fit()``. Batch input would typically contain
    feature counts, worker info, torch.distributed info, cache info, etc.
    """

    def __init__(self) -> None:
        super().__init__()
        self.iter_data: list = []
        self._dummy_param = torch.nn.Parameter(torch.empty(()))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self._dummy_param.data.zero_()

    def forward(self, **kwargs: torch.Tensor) -> dict:
        _, num_replicas = get_rank_and_num_replicas()
        if num_replicas > 1:
            for key, value in sorted(kwargs.items()):
                kwargs[key] = torch.cat(GatherLayer.apply(value), dim=0)
        self.iter_data.append(kwargs)
        return {}

    def get_extra_state(self) -> dict:
        return {"iter_data": self.iter_data}

    def set_extra_state(self, state) -> None:
        self.iter_data = state["iter_data"]


class CrashingModel(CellariumModel):
    """A model that raises a :class:`RuntimeError` on its first forward pass. Used to test that
    behavior triggered by ``Trainer.fit()`` (e.g. CPU transforms dispatched to the dataloader) is
    correctly reverted even when training does not complete normally."""

    def __init__(self) -> None:
        super().__init__()
        self._dummy_param = torch.nn.Parameter(torch.empty(()))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self._dummy_param.data.zero_()

    def forward(self, **kwargs: torch.Tensor) -> dict:
        raise RuntimeError("Simulated training crash")
