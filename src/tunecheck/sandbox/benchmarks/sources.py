"""Pinned downloads of the two public benchmarks. Nothing from them is vendored here.

BFCL (Berkeley Function Calling Leaderboard) comes from the `bfcl-eval` wheel on PyPI,
pinned by version and by the wheel's SHA-256. tau-bench comes from a Git commit of
github.com/sierra-research/tau-bench, pinned by the full commit hash (Git checks every
object against it). Both download into a cache folder the caller names, outside the
repository. The BFCL wheel's hash and the tau-bench commit are checked on every load.

Licences, checked 2026-12-08: bfcl-eval is Apache-2.0 and tau-bench is MIT. Both allow
using the data and code for this. Neither is redistributed from this repository.
"""

import hashlib
import logging
import subprocess
import urllib.request
import zipfile
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,  # Set the log level to INFO
    # Define log message format
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)

BFCL_PACKAGE = "bfcl-eval==2026.3.23"
BFCL_LICENCE = "Apache-2.0"
BFCL_WHEEL_NAME = "bfcl_eval-2026.3.23-py3-none-any.whl"
BFCL_WHEEL_URL = (
    "https://files.pythonhosted.org/packages/ba/41/"
    "ed458527c770c50225b60bae3b0c3444b26804ee455fa2d8f187018d2cb2/" + BFCL_WHEEL_NAME
)
BFCL_WHEEL_SHA256 = "3bb6dfa5f0c68ad403c9ec50b00db2bb3b4cc9b38ab1ff33f48fe30d853d3a0a"

TAU_REPO_URL = "https://github.com/sierra-research/tau-bench.git"
TAU_COMMIT = "59a200c6d575d595120f1cb70fea53cef0632f6b"
TAU_LICENCE = "MIT"


class SourceError(Exception):
    """A pinned source could not be fetched, or what was fetched is not what the pin says."""


def sha256_file(path: Path) -> str:
    """Return the SHA-256 of a file as 64 lowercase hex characters."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_bfcl_source(
    cache_dir: Path,
    wheel_path: Path | None = None,
) -> Path:
    """Return the folder holding the pinned `bfcl_eval` package files, downloading if needed.

    Args:
        cache_dir: Folder to keep the wheel and its unpacked files in. Not the repository.
        wheel_path: A wheel already on disk (for an offline machine). Its hash is checked
            against the pin, so a different version is refused.

    Returns:
        The unpacked `bfcl_eval` folder (it holds `data/` and `eval_checker/`).

    Raises:
        SourceError: If the download fails or the wheel's hash is not the pinned one.
    """
    root = cache_dir / f"bfcl-{BFCL_WHEEL_SHA256[:12]}"
    unpacked = root / "bfcl_eval"
    root.mkdir(parents=True, exist_ok=True)
    wheel = wheel_path or root / BFCL_WHEEL_NAME
    if wheel_path is None and not wheel.exists():
        logger.info("Downloading %s", BFCL_WHEEL_URL)
        try:
            urllib.request.urlretrieve(BFCL_WHEEL_URL, wheel)  # noqa: S310 (https, pinned)
        except OSError as error:
            raise SourceError(f"could not download {BFCL_WHEEL_URL}: {error}") from error
    actual = sha256_file(wheel)
    if actual != BFCL_WHEEL_SHA256:
        raise SourceError(f"wheel hash {actual} is not the pinned {BFCL_WHEEL_SHA256}")
    if unpacked.is_dir():
        return unpacked
    with zipfile.ZipFile(wheel) as archive:
        for name in archive.namelist():
            target = (root / name).resolve()
            if root.resolve() not in target.parents and target != root.resolve():
                raise SourceError(f"wheel member {name!r} points outside the cache folder")
        archive.extractall(root)
    return unpacked


def _git(args: list[str], cwd: Path) -> str:
    result = subprocess.run(  # noqa: S603 (fixed argument lists, no shell)
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        raise SourceError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def ensure_tau_source(cache_dir: Path) -> Path:
    """Return a checkout of tau-bench at the pinned commit, fetching it if needed.

    Args:
        cache_dir: Folder to keep the checkout in. Not the repository.

    Returns:
        The checkout folder (it holds `tau_bench/`).

    Raises:
        SourceError: If git fails or the checkout is not at the pinned commit.
    """
    checkout = cache_dir / f"tau-bench-{TAU_COMMIT[:12]}"
    if not (checkout / ".git").is_dir():
        checkout.mkdir(parents=True, exist_ok=True)
        logger.info("Fetching tau-bench %s", TAU_COMMIT)
        _git(["init", "-q"], checkout)
        _git(["fetch", "-q", "--depth", "1", TAU_REPO_URL, TAU_COMMIT], checkout)
        _git(["checkout", "-q", "FETCH_HEAD"], checkout)
    head = _git(["rev-parse", "HEAD"], checkout)
    if head != TAU_COMMIT:
        raise SourceError(f"tau-bench checkout is at {head}, not the pinned {TAU_COMMIT}")
    if _git(["status", "--porcelain"], checkout):
        raise SourceError("tau-bench checkout has local changes; delete it and fetch again")
    return checkout
