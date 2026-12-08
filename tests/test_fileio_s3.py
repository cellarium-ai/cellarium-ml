# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

"""Reading ``s3://`` paths, against a local moto S3 server (moto does not check credentials, so what these tests can
check about them is which credentials are used, not whether S3 accepts them). The fixtures ``moto_s3_endpoint``,
``aws_env`` and ``aws_credentials`` are in ``tests/conftest.py``."""

import sys

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

pytest.importorskip("s3fs")
pytest.importorskip("moto")

import fsspec.config  # noqa: E402
from botocore.exceptions import ClientError, NoCredentialsError, SSOTokenLoadError  # noqa: E402

from cellarium.ml.api.utils import (  # noqa: E402
    get_h5ad_file_obs,
    get_h5ad_file_var_names_g,
    get_h5ad_files_n_cells,
    h5ad_paths_from_s3_bucket,
)
from cellarium.ml.data import DistributedAnnDataCollection, get_s3_fs, read_h5ad_file  # noqa: E402
from cellarium.ml.data import fileio  # noqa: E402
from tests.common import moto_s3_client  # noqa: E402

BUCKET = "cellarium-test"
PUBLIC_BUCKET = "cellarium-test-public"
N_CELLS = 5
N_FILES = 2


def make_adata(i: int) -> AnnData:
    rng = np.random.default_rng(i)
    X = sp.csr_matrix(rng.poisson(1.0, size=(N_CELLS, 4)).astype(np.float32))
    obs = pd.DataFrame(
        {"cell_type": pd.Categorical(["a", "b", "a", "c", "b"])},
        index=[f"file{i}_cell{j}" for j in range(N_CELLS)],
    )
    var = pd.DataFrame(index=[f"gene{g}" for g in range(4)])
    return AnnData(X=X, obs=obs, var=var)


@pytest.fixture(scope="module", autouse=True)
def buckets(moto_s3_endpoint: str, tmp_path_factory: pytest.TempPathFactory) -> None:
    """The bucket ``BUCKET`` holding ``adata_{0,1}.h5ad`` and a file that is not an h5ad, and the bucket
    ``PUBLIC_BUCKET`` holding ``adata_0.h5ad`` that anyone can read."""
    client = moto_s3_client(moto_s3_endpoint)
    client.create_bucket(Bucket=BUCKET)
    directory = tmp_path_factory.mktemp("s3_adatas")
    for i in range(N_FILES):
        path = directory / f"adata_{i}.h5ad"
        make_adata(i).write_h5ad(path)
        client.upload_file(str(path), BUCKET, f"data/adata_{i}.h5ad")
    client.put_object(Bucket=BUCKET, Key="data/readme.txt", Body=b"not an h5ad")
    client.create_bucket(Bucket=PUBLIC_BUCKET)
    client.upload_file(
        str(directory / "adata_0.h5ad"), PUBLIC_BUCKET, "data/adata_0.h5ad", ExtraArgs={"ACL": "public-read"}
    )


def s3_path(i: int) -> str:
    return f"s3://{BUCKET}/data/adata_{i}.h5ad"


def assert_adata_equal(actual: AnnData, expected: AnnData) -> None:
    np.testing.assert_array_equal(actual.X.toarray(), expected.X.toarray())
    pd.testing.assert_frame_equal(actual.obs, expected.obs)
    pd.testing.assert_index_equal(actual.var_names, expected.var_names)


def test_read_h5ad_file_s3(aws_credentials):
    assert_adata_equal(read_h5ad_file(s3_path(1)), make_adata(1))
    assert get_s3_fs().anon is False


def test_read_h5ad_s3_missing_file(aws_credentials):
    with pytest.raises(FileNotFoundError):
        read_h5ad_file(f"s3://{BUCKET}/data/missing.h5ad")


def test_distributed_anndata_collection_s3(aws_credentials):
    dadc = DistributedAnnDataCollection([s3_path(i) for i in range(N_FILES)], shard_size=N_CELLS, max_cache_size=2)
    assert len(dadc) == N_FILES * N_CELLS
    rows = [1, 3, 6, 9]
    expected_X = sp.vstack([make_adata(i).X for i in range(N_FILES)]).toarray()[rows]
    np.testing.assert_array_equal(dadc[rows].X.toarray(), expected_X)


def test_api_reads_s3(aws_credentials):
    paths = [s3_path(i) for i in range(N_FILES)]
    assert get_h5ad_files_n_cells(paths) == [N_CELLS] * N_FILES
    obs = get_h5ad_file_obs(paths[0])
    pd.testing.assert_index_equal(obs.index, make_adata(0).obs_names)
    assert list(obs["cell_type"]) == list(make_adata(0).obs["cell_type"])
    np.testing.assert_array_equal(get_h5ad_file_var_names_g(paths[0]), np.asarray(make_adata(0).var_names))


def test_h5ad_paths_from_s3_bucket(aws_credentials):
    assert h5ad_paths_from_s3_bucket(f"s3://{BUCKET}/data") == [s3_path(i) for i in range(N_FILES)]
    assert h5ad_paths_from_s3_bucket(f"s3://{BUCKET}/data/") == [s3_path(i) for i in range(N_FILES)]
    with pytest.raises(ValueError, match="s3://"):
        h5ad_paths_from_s3_bucket(f"gs://{BUCKET}/data")


def test_anonymous_fallback_reads_public_bucket(aws_env):
    fs = get_s3_fs()
    assert fs.anon is True
    assert fileio._S3_FS_ANONYMOUS_FALLBACK is True
    assert_adata_equal(read_h5ad_file(f"s3://{PUBLIC_BUCKET}/data/adata_0.h5ad"), make_adata(0))


def test_anonymous_fallback_private_bucket_message(aws_env):
    with pytest.raises(PermissionError, match="No AWS credentials were found") as excinfo:
        read_h5ad_file(s3_path(0))
    assert "aws sso login" in str(excinfo.value)


def test_fsspec_config_auth_option_disables_fallback(aws_env):
    fsspec.config.conf["s3"] = {"anon": False}
    assert get_s3_fs().anon is False
    assert fileio._S3_FS_ANONYMOUS_FALLBACK is False


def test_fsspec_config_requester_pays(aws_credentials):
    fsspec.config.conf["s3"] = {"requester_pays": True}
    fs = get_s3_fs()
    assert fs.req_kw == {"RequestPayer": "requester"}
    assert fs.anon is False  # requester_pays is not an auth option: credentials are still looked for
    assert_adata_equal(read_h5ad_file(s3_path(0)), make_adata(0))


def test_fsspec_env_var_requester_pays(aws_credentials):
    conf: dict = {}
    fsspec.config.set_conf_env(conf, {"FSSPEC_S3_REQUESTER_PAYS": "true"})
    fsspec.config.conf.update(conf)
    assert get_s3_fs().req_kw == {"RequestPayer": "requester"}


def client_error(code: str) -> PermissionError:
    """A ``PermissionError`` caused by a ``ClientError`` with ``code``, as s3fs raises it."""
    error = PermissionError(code)
    error.__cause__ = ClientError({"Error": {"Code": code, "Message": code}}, "GetObject")
    return error


@pytest.mark.parametrize(
    "error",
    [
        client_error("ExpiredToken"),
        client_error("AccessDenied"),
        client_error("403"),
        NoCredentialsError(),
        SSOTokenLoadError(error_msg="Token for my-sso does not exist"),
    ],
    ids=["expired", "denied", "head-403", "no-credentials", "no-sso-token"],
)
def test_reset_and_retry_on_access_error(aws_credentials, error: Exception):
    used = []

    def fn(fs):
        used.append(fs)
        if len(used) == 1:
            raise error
        return "ok"

    assert fileio.call_with_s3_fs(fn, s3_path(0)) == "ok"
    assert len(used) == 2
    assert used[0] is not used[1]  # the filesystem was made again


def test_other_errors_are_not_retried(aws_credentials):
    used = []

    def fn(fs):
        used.append(fs)
        raise FileNotFoundError("missing")

    with pytest.raises(FileNotFoundError):
        fileio.call_with_s3_fs(fn, s3_path(0))
    assert len(used) == 1


def test_access_error_message_after_retry(aws_credentials):
    def fn(fs):
        raise client_error("ExpiredToken")

    with pytest.raises(PermissionError, match="aws sso login") as excinfo:
        fileio.call_with_s3_fs(fn, s3_path(0))
    assert "FSSPEC_S3_REQUESTER_PAYS" in str(excinfo.value)
    assert "AWS_PROFILE" in str(excinfo.value)


def test_access_error_message_when_anonymous(aws_env):
    def fn(fs):
        raise client_error("AccessDenied")

    with pytest.raises(PermissionError, match="No AWS credentials were found"):
        fileio.call_with_s3_fs(fn, s3_path(0))


def test_login_after_anonymous_failure_is_picked_up(aws_env):
    """Credentials that appear after a refused anonymous read (as after ``aws sso login``) are used by the retry."""
    anon = []

    def fn(fs):
        anon.append(fs.anon)
        if len(anon) == 1:
            aws_env.setenv("AWS_ACCESS_KEY_ID", "testing")
            aws_env.setenv("AWS_SECRET_ACCESS_KEY", "testing")
            raise client_error("AccessDenied")
        return "ok"

    assert fileio.call_with_s3_fs(fn, s3_path(0)) == "ok"
    assert anon == [True, False]


def test_forked_process_makes_its_own_fs(aws_env, monkeypatch: pytest.MonkeyPatch):
    parent_fs = get_s3_fs()
    assert parent_fs.anon is True

    def no_lookup() -> bool:
        raise AssertionError("a forked process should reuse its parent's credentials decision")

    monkeypatch.setattr(fileio, "_have_aws_credentials", no_lookup)
    monkeypatch.setattr(fileio.os, "getpid", lambda: -1)
    child_fs = get_s3_fs()
    assert child_fs is not parent_fs
    assert child_fs.anon is True


def test_missing_s3fs(aws_env, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "s3fs", None)
    with pytest.raises(ImportError, match=r"cellarium-ml\[s3\]"):
        read_h5ad_file(s3_path(0))
