# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

"""deltacells datasets in S3 through the api, against a local moto S3 server (the fixtures ``moto_s3_endpoint`` and
``aws_credentials`` are in ``tests/conftest.py``)."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("s3fs")
pytest.importorskip("moto")
pytest.importorskip("deltacells._core")

from cellarium.ml.api import CellariumData, create_deltacells_dataset  # noqa: E402
from tests.api.helpers import train_batches_with_cell_names  # noqa: E402
from tests.common import moto_s3_client  # noqa: E402

BUCKET = "cellarium-deltacells-test"
# the second key has glob characters: a remote path is passed to deltacells as it is, never as a pattern
KEYS = ["h5ad/data_0.h5ad", "h5ad/data_[1].h5ad"]
H5AD_URLS = [f"s3://{BUCKET}/{key}" for key in KEYS]


@pytest.fixture
def s3_h5ad(aws_credentials, moto_s3_endpoint, make_h5ad_files) -> list[str]:
    """Two h5ad files of 20 cells and 30 genes, local (the paths returned) and in S3 (at ``H5AD_URLS``)."""
    client = moto_s3_client(moto_s3_endpoint)
    if BUCKET not in [bucket["Name"] for bucket in client.list_buckets()["Buckets"]]:
        client.create_bucket(Bucket=BUCKET)
    paths = make_h5ad_files(n_files=2, cells_per_file=20, n_genes=30)
    for path, key in zip(paths, KEYS):
        client.upload_file(path, BUCKET, key)
    return paths


def _same_cells(new: CellariumData, old: CellariumData) -> None:
    cells = np.arange(old.n_obs)
    old_batch, new_batch = old.datamodule.dadc[cells], new.datamodule.dadc[cells]
    assert list(new_batch.obs_names) == list(old_batch.obs_names)
    genes = list(old_batch.var_names)
    assert sorted(new_batch.var_names) == sorted(genes)  # deltacells stores the genes in another order
    new_x = pd.DataFrame(new_batch.X.toarray(), columns=list(new_batch.var_names))[genes].to_numpy()
    assert np.array_equal(new_x, old_batch.X.toarray())
    for column in ("cell_type", "n_counts"):
        assert new_batch.obs[column].astype(str).tolist() == old_batch.obs[column].astype(str).tolist()


def test_create_deltacells_dataset_from_s3_to_s3(s3_h5ad, deltacells_kwargs):
    uri = f"s3://{BUCKET}/converted"
    out = create_deltacells_dataset(H5AD_URLS, uri, tile_size=8, level=3, workers=1, overwrite=True, log=None)
    assert out == uri
    cdata = CellariumData.from_deltacells(uri, deltacells_kwargs=deltacells_kwargs)
    assert cdata.deltacells_uri == uri
    original = CellariumData(h5ad_paths=s3_h5ad)
    _same_cells(cdata, original)
    epoch = train_batches_with_cell_names(cdata.datamodule)
    names = [name for batch in epoch for name in batch["obs_names_n"]]
    assert sorted(names) == sorted(original.datamodule.dadc[np.arange(original.n_obs)].obs_names)


def test_to_deltacells_from_s3_h5ad_to_s3_in_forked_workers(s3_h5ad, deltacells_kwargs):
    """The workers that write the tiles are forked from this process, which has read the h5ad files from S3."""
    cdata = CellariumData(h5ad_paths=H5AD_URLS)
    uri = f"s3://{BUCKET}/written"
    new = cdata.to_deltacells(
        uri, tile_size=8, level=3, num_workers=2, overwrite=True, deltacells_kwargs=deltacells_kwargs
    )
    assert new.n_obs == cdata.n_obs
    reopened = CellariumData.from_deltacells(uri, deltacells_kwargs=deltacells_kwargs)
    _same_cells(reopened, CellariumData(h5ad_paths=s3_h5ad))
