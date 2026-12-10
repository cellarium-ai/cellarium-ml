# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

import os
import re
import shutil
import tempfile
import urllib.request
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypeVar

from anndata import AnnData, read_h5ad
from google.cloud.storage import Client

if TYPE_CHECKING:
    import s3fs

url_schemes = ("http:", "https:", "ftp:")

T = TypeVar("T")

_S3_COPY_CHUNK = 16 * 2**20  # bytes per read when downloading a whole file from S3

# fsspec options for S3 that decide how requests are authenticated: if the fsspec config sets any of them, it is
# followed as it is, and the anonymous fallback of `get_s3_fs` is not used
_S3_AUTH_OPTIONS = frozenset({"anon", "key", "secret", "token", "profile", "session"})

# S3 error codes that mean the credentials (or the lack of them) are the problem, or may be: "400" and "403" are what a
# HEAD request (which has no body to name the error) reports for an expired token and for a refusal
_S3_ACCESS_ERROR_CODES = frozenset(
    {
        "400",
        "403",
        "AccessDenied",
        "ExpiredToken",
        "ExpiredTokenException",
        "InvalidAccessKeyId",
        "InvalidToken",
        "RequestExpired",
        "SignatureDoesNotMatch",
        "TokenRefreshRequired",
    }
)

_S3_FS: "s3fs.S3FileSystem | None" = None  # the filesystem of this process (see `get_s3_fs`)
_S3_FS_PID: int | None = None  # the process that made it
_S3_FS_ANONYMOUS_FALLBACK = False  # whether it is anonymous because no credentials were found


def read_h5ad_gcs(filename: str, storage_client: Client | None = None) -> AnnData:
    r"""
    Read ``.h5ad``-formatted hdf5 file from the Google Cloud Storage.

    Example::

        >>> adata = read_h5ad_gcs("gs://dsp-cellarium-cas-public/test-data/test_0.h5ad")

    Args:
        filename: Path to the data file in Cloud Storage.
    """
    if not filename.startswith("gs:"):
        raise ValueError("The filename must start with 'gs:' protocol name.")
    # parse bucket and blob names from the filename
    filename = re.sub(r"^gs://?", "", filename)
    bucket_name, blob_name = filename.split("/", 1)

    if storage_client is None:
        storage_client = Client()

    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(blob_name)

    with blob.open("rb") as f:
        return read_h5ad(f)


def _import_s3fs() -> Any:
    try:
        import s3fs
    except ImportError as e:
        raise ImportError(
            "Reading s3:// paths needs s3fs, which is an optional dependency: pip install 'cellarium-ml[s3]'"
        ) from e
    return s3fs


def _s3_config() -> dict[str, Any]:
    """The fsspec config for S3 (from ``FSSPEC_S3_*`` environment variables and ``~/.config/fsspec``)."""
    import fsspec.config

    return {**fsspec.config.conf.get("s3a", {}), **fsspec.config.conf.get("s3", {})}


def _have_aws_credentials() -> bool:
    """Whether the default AWS credential chain finds credentials (environment, ``~/.aws``, or the machine's role)."""
    import botocore.session

    return botocore.session.get_session().get_credentials() is not None


def get_s3_fs() -> "s3fs.S3FileSystem":
    r"""
    The ``s3fs`` filesystem that cellarium-ml reads ``s3://`` paths with. There is one for each process, made when it
    is first needed (and again by :func:`reset_s3_fs`).

    **Credentials.** cellarium-ml takes no credentials itself: it uses the default AWS credential chain, as the
    ``aws`` command does. These are, in order, the ``AWS_ACCESS_KEY_ID`` / ``AWS_SECRET_ACCESS_KEY`` /
    ``AWS_SESSION_TOKEN`` environment variables, the profile ``AWS_PROFILE`` (or ``default``) of ``~/.aws/config`` and
    ``~/.aws/credentials`` (for example a login made with ``aws sso login`` or ``aws configure``), and the role of the
    machine on AWS (EC2, ECS, EKS). So if ``aws s3 ls s3://bucket/`` works, cellarium-ml can read the bucket. If you use
    ``aws --profile NAME``, set ``AWS_PROFILE=NAME`` for cellarium-ml.

    **Public buckets.** If no credentials are found at all, the requests are anonymous (unsigned), which reads public
    buckets.

    **Requester-pays buckets.** Reading these makes you pay for the transfer, so it has to be turned on: set the
    environment variable ``FSSPEC_S3_REQUESTER_PAYS=true`` (before Python starts), or put
    ``{"s3": {"requester_pays": true}}`` in ``~/.config/fsspec/s3.json``. It is harmless for buckets that are not
    requester-pays. In a Python session that is already running, use::

        >>> import fsspec.config
        >>> fsspec.config.conf.setdefault("s3", {})["requester_pays"] = True
        >>> reset_s3_fs()

    Other ``s3fs.S3FileSystem`` options can be set the same way (``FSSPEC_S3_<OPTION>``), for example
    ``FSSPEC_S3_ANON=true`` to make anonymous requests even if there are credentials. If the fsspec config sets one of
    ``anon``, ``key``, ``secret``, ``token``, ``profile`` or ``session``, the credentials are as it says, with no
    anonymous fallback.

    **Expired credentials.** A read that fails because the credentials expired or were refused makes a new filesystem,
    which reads the credentials again, and tries once more. So after ``aws sso login`` (or anything that renews the
    credentials) in a terminal, the same Python session (for example a Jupyter kernel) can just run the read again.
    """
    global _S3_FS, _S3_FS_PID, _S3_FS_ANONYMOUS_FALLBACK
    if _S3_FS is None or _S3_FS_PID != os.getpid():  # a forked process (a DataLoader worker) makes its own
        s3fs = _import_s3fs()
        kwargs: dict[str, Any] = {}
        if _S3_FS is not None:  # a forked process: the credentials are those its parent found
            anonymous_fallback = _S3_FS_ANONYMOUS_FALLBACK
        elif _S3_AUTH_OPTIONS & _s3_config().keys():
            anonymous_fallback = False
        else:
            anonymous_fallback = not _have_aws_credentials()
        if anonymous_fallback:
            kwargs["anon"] = True
        # not fsspec's instance cache (so that `reset_s3_fs` makes a new one), and no listings cache (files may change
        # during a long session)
        _S3_FS = s3fs.S3FileSystem(skip_instance_cache=True, use_listings_cache=False, **kwargs)
        _S3_FS_PID = os.getpid()
        _S3_FS_ANONYMOUS_FALLBACK = anonymous_fallback
    return _S3_FS


def reset_s3_fs() -> None:
    """
    Make :func:`get_s3_fs` make a new filesystem when it is next called, which reads the credentials and the fsspec
    config again. This is done automatically when a read fails because of the credentials.
    """
    global _S3_FS, _S3_FS_PID, _S3_FS_ANONYMOUS_FALLBACK
    _S3_FS, _S3_FS_PID, _S3_FS_ANONYMOUS_FALLBACK = None, None, False


def _is_s3_access_error(error: BaseException) -> bool:
    """Whether ``error`` (or an exception that caused it) is S3 refusing the request, or a failure to get
    credentials."""
    from botocore.exceptions import (
        ClientError,
        CredentialRetrievalError,
        NoAuthTokenError,
        NoCredentialsError,
        PartialCredentialsError,
        RefreshWithMFAUnsupportedError,
        SSOError,
        TokenRetrievalError,
    )

    credential_errors = (
        CredentialRetrievalError,
        NoAuthTokenError,
        NoCredentialsError,
        PartialCredentialsError,
        RefreshWithMFAUnsupportedError,
        SSOError,
        TokenRetrievalError,
    )
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, credential_errors):
            return True
        if isinstance(current, ClientError) and current.response.get("Error", {}).get("Code") in _S3_ACCESS_ERROR_CODES:
            return True
        current = current.__cause__ or current.__context__
    return False


def _s3_access_message(path: str, error: BaseException) -> str:
    """What went wrong reading ``path``, and what to do about it."""
    message = f"Could not read {path!r} from S3 ({type(error).__name__}: {error})."
    if _S3_FS_ANONYMOUS_FALLBACK:
        return (
            f"{message} No AWS credentials were found, so the request was anonymous, which can read only public "
            "buckets. To use your AWS login, run `aws sso login` (or `aws configure`) in a terminal, or set the "
            "AWS_PROFILE environment variable to the profile that works with the aws command (in a running Python "
            "session: os.environ['AWS_PROFILE'] = 'NAME'), then try again: there is no need to restart Python."
        )
    return (
        f"{message} If your AWS credentials expired, renew them (for example `aws sso login` in a terminal) and try "
        "again: there is no need to restart Python. Check that `aws s3 ls` can see the file; if you use "
        "`aws --profile NAME`, set the AWS_PROFILE environment variable to NAME (in a running Python session: "
        "os.environ['AWS_PROFILE'] = 'NAME'). If the bucket is requester-pays, turn that on with the environment "
        "variable FSSPEC_S3_REQUESTER_PAYS=true (you pay for the transfer; see cellarium.ml.data.get_s3_fs)."
    )


def call_with_s3_fs(fn: Callable[["s3fs.S3FileSystem"], T], path: str) -> T:
    """
    ``fn(get_s3_fs())``. If that fails because S3 refused the credentials (or there were none to be had), the
    filesystem is made again, which reads the credentials again, and ``fn`` is tried once more; if that fails for the
    same reason, a :class:`PermissionError` says what to do about it. Other errors are raised as they are.

    Args:
        fn: What to do with the filesystem. It may be called twice.
        path: The ``s3://`` path that ``fn`` reads, for the error message.
    """
    fs = get_s3_fs()
    try:
        return fn(fs)
    except Exception as error:
        if not _is_s3_access_error(error):
            raise
    reset_s3_fs()
    fs = get_s3_fs()
    try:
        return fn(fs)
    except Exception as error:
        if not _is_s3_access_error(error):
            raise
        raise PermissionError(_s3_access_message(path, error)) from error


def read_h5ad_s3(filename: str) -> AnnData:
    r"""
    Read ``.h5ad``-formatted hdf5 file from AWS S3. The file is downloaded to a temporary file, read, and deleted.
    This needs the optional dependency ``s3fs`` (``pip install 'cellarium-ml[s3]'``).

    The credentials are those of the ``aws`` command, there are none for public buckets, and requester-pays buckets
    have to be turned on: see :func:`get_s3_fs`.

    Example::

        >>> adata = read_h5ad_s3("s3://bucket-name/folder/adata.h5ad")

    Args:
        filename: Path to the data file in S3.
    """
    if not filename.startswith("s3://"):
        raise ValueError("The filename must start with 's3://'.")

    def read(fs: "s3fs.S3FileSystem") -> AnnData:
        with tempfile.TemporaryFile() as tmp_file:
            with fs.open(filename, "rb") as f:
                shutil.copyfileobj(f, tmp_file, length=_S3_COPY_CHUNK)
            tmp_file.seek(0)
            return read_h5ad(tmp_file)

    return call_with_s3_fs(read, filename)


def read_h5ad_url(filename: str) -> AnnData:
    r"""
    Read ``.h5ad``-formatted hdf5 file from the URL.

    Example::

        >>> adata = read_h5ad_url(
        ...     "https://storage.googleapis.com/dsp-cellarium-cas-public/test-data/test_0.h5ad"
        ... )

    Args:
        filename: URL of the data file.
    """
    if not any(filename.startswith(scheme) for scheme in url_schemes):
        raise ValueError("The filename must start with 'http:', 'https:', or 'ftp:' protocol name.")
    with urllib.request.urlopen(filename) as response:
        with tempfile.TemporaryFile() as tmp_file:
            shutil.copyfileobj(response, tmp_file)
            return read_h5ad(tmp_file)


def read_h5ad_local(filename: str) -> AnnData:
    r"""
    Read ``.h5ad``-formatted hdf5 file from the local disk.

    Args:
        filename: Path to the local data file.
    """
    if not filename.startswith("file:"):
        raise ValueError("The filename must start with 'file:' protocol name.")
    filename = re.sub(r"^file://?", "", filename)
    return read_h5ad(filename)


def read_h5ad_file(filename: str, **kwargs) -> AnnData:
    r"""
    Read ``.h5ad``-formatted hdf5 file from a filename.

    Args:
        filename: Path to the data file: a local path, ``file:``, ``gs://``, ``s3://``, or an ``http:``,
            ``https:`` or ``ftp:`` URL.
    """
    if filename.startswith("gs:"):
        return read_h5ad_gcs(filename, **kwargs)

    if filename.startswith("s3:"):
        return read_h5ad_s3(filename)

    if filename.startswith("file:"):
        return read_h5ad_local(filename)

    if any(filename.startswith(scheme) for scheme in url_schemes):
        return read_h5ad_url(filename)

    return read_h5ad(filename)
