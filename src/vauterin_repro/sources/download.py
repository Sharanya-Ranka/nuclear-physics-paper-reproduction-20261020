"""Reproducible retrieval of pinned external files.

Copied unchanged from the lanthanides project (``nn_nuclear_xs.sources.download``).

* ``download_file`` fetches one file over HTTPS and checks its SHA-256 against the
  committed lock file ``data/sources.lock.json`` (recording it on first download).
* ``sparse_git_checkout`` materialises selected directories of a git repository at an
  exact commit without downloading the rest of the repository.
"""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import requests
from loguru import logger as log

_CHUNK = 1 << 20


# danish doubt: shift these to a dedicated error module / file
class ChecksumMismatchError(RuntimeError):
    """A file does not match the checksum recorded in the lock file."""


def sha256sum(path: Path) -> str:
    """SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


class LockFile:
    """Mapping of relative path -> SHA-256, persisted as sorted JSON."""

    def __init__(self, path: Path) -> None:
        """Load the lock file (an absent file is an empty lock)."""
        self.path = path
        self.entries: dict[str, str] = (
            json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        )

    def verify_or_record(self, key: str, file_path: Path) -> None:
        """Check ``file_path`` against the lock; record its hash if the key is new."""
        digest = sha256sum(file_path)
        expected = self.entries.get(key)
        if expected is None:
            log.info("Recording checksum for new source {}", key)
            self.entries[key] = digest
        elif expected != digest:
            msg = f"Checksum mismatch for {key}: expected {expected}, got {digest}"
            raise ChecksumMismatchError(msg)

    def save(self) -> None:
        """Write the lock file."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(dict(sorted(self.entries.items())), indent=2) + "\n"
        self.path.write_text(text, encoding="utf-8")


def download_file(url: str, dest: Path, *, lock: LockFile, key: str, timeout_s: float) -> Path:
    """Download ``url`` to ``dest`` unless an identical (lock-verified) copy exists."""
    if dest.is_file():
        lock.verify_or_record(key, dest)
        log.debug("Using cached {}", dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    log.info("Downloading {}", url)
    try:
        with requests.get(url, stream=True, timeout=timeout_s) as response:
            response.raise_for_status()
            with tmp.open("wb") as fh:
                for block in response.iter_content(_CHUNK):
                    fh.write(block)
        lock.verify_or_record(key, tmp)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest


# danish doubt: shift these to a dedicated error module / file
class GitError(RuntimeError):
    """A git command failed."""


def _git(*args: str, cwd: Path) -> str:
    """Run git in ``cwd``.

    ``safe.directory`` is set for this one invocation only, because file systems that
    report a different owner (e.g. NTFS mounts) make git refuse to work in a new
    repository. The user's git configuration is not modified.
    """
    git = shutil.which("git")
    if git is None:
        msg = "git is required to fetch the EXFOR data"
        raise RuntimeError(msg)
    cmd = [git, "-c", f"safe.directory={cwd.resolve()}", *args]
    result = subprocess.run(cmd, cwd=cwd, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        msg = f"git {' '.join(args)} failed in {cwd}: {result.stderr.strip()}"
        raise GitError(msg)
    return result.stdout.strip()


def sparse_git_checkout(repo_url: str, commit: str, patterns: list[str], dest: Path) -> Path:
    """Check out only the paths matching ``patterns`` of ``repo_url`` at ``commit``.

    ``patterns`` are gitignore-style sparse-checkout patterns (e.g. ``/json/G*/``). A
    blob-less, depth-1 fetch of the exact commit followed by a single checkout transfers
    only the matching files (batched). Re-running is a no-op when ``dest`` already holds
    that commit.
    """
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / ".git").is_dir():
        try:
            head = _git("rev-parse", "HEAD", cwd=dest)
        except GitError:
            head = ""  # initialised by an interrupted earlier run
        if head == commit:
            log.debug("{} already at {}", dest, commit[:12])
            return dest
        log.info("Updating {} to {}", dest, commit[:12])
    else:
        _git("init", "-q", cwd=dest)
    remotes = _git("remote", cwd=dest).split()
    _git("remote", "set-url" if "origin" in remotes else "add", "origin", repo_url, cwd=dest)
    _git("sparse-checkout", "set", "--no-cone", *patterns, cwd=dest)
    log.info("Fetching {} @ {} (patterns {})", repo_url, commit[:12], patterns)
    _git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", commit, cwd=dest)
    _git("checkout", "-q", "--detach", "FETCH_HEAD", cwd=dest)
    head = _git("rev-parse", "HEAD", cwd=dest)
    if head != commit:
        msg = f"Checked out {head}, expected {commit}"
        raise RuntimeError(msg)
    return dest
