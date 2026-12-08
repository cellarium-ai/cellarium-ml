# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

import os
import urllib.request
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def moto_s3_endpoint():
    """The URL of a local moto S3 server (moto does not check credentials). Each test module makes its own buckets."""
    pytest.importorskip("s3fs")
    moto_server = pytest.importorskip("moto.server")
    server = moto_server.ThreadedMotoServer(ip_address="127.0.0.1", port=0, verbose=False)
    server.start()
    host, port = server.get_host_and_port()
    yield f"http://{host}:{port}"
    server.stop()


@pytest.fixture
def aws_env(moto_s3_endpoint: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """An environment with no AWS credentials, no AWS or fsspec config of the user, and S3 at the moto server."""
    import fsspec.config

    from cellarium.ml.data import reset_s3_fs

    for var in list(os.environ):
        if var.startswith(("AWS_", "FSSPEC_")):
            monkeypatch.delenv(var)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "aws_config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "aws_credentials"))
    monkeypatch.setenv("BOTO_CONFIG", str(tmp_path / "boto"))  # botocore also reads keys from ~/.boto (gsutil's)
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setenv("AWS_ENDPOINT_URL_S3", moto_s3_endpoint)
    monkeypatch.setattr(fsspec.config, "conf", {})
    # what deltacells decided about the credentials, and the filesystems fsspec keeps, belong to the environment of an
    # earlier test
    try:
        from deltacells import _remote

        monkeypatch.setattr(_remote, "_DECIDED", {})
    except ImportError:
        pass
    s3fs = pytest.importorskip("s3fs")
    s3fs.S3FileSystem.clear_instance_cache()
    reset_s3_fs()
    yield monkeypatch
    reset_s3_fs()
    s3fs.S3FileSystem.clear_instance_cache()


@pytest.fixture
def aws_credentials(aws_env: pytest.MonkeyPatch):
    """``aws_env`` with AWS credentials (in the environment variables)."""
    aws_env.setenv("AWS_ACCESS_KEY_ID", "testing")
    aws_env.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    return aws_env


def pytest_configure(config):
    # EBI (www.ebi.ac.uk) returns 403 Forbidden for requests carrying Python's
    # default "Python-urllib/x.y" User-Agent. scanpy.datasets.ebi_expression_atlas
    # first calls a bare urlopen() on the experiment page (sniff_url), which uses
    # the global opener, so give that opener a User-Agent. This matches the
    # header scanpy's own _download() already sends for the data files.
    opener = urllib.request.build_opener()
    opener.addheaders = [("User-agent", "scanpy-user")]
    urllib.request.install_opener(opener)
