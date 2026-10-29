"""Cross-process write lock for manifests and object folders (upload_features_PRD
UP-NFR6).

The review app's in-process `write_lock` cannot see the batch CLI,
`refresh_layout` or `sync_apply`, which run as separate processes against the
same output/ and data root. An advisory `flock` on `<output_root>/.write.lock`
covers them all. Each acquisition opens the lock file afresh, so two threads in
one process exclude each other exactly as two processes do (flock binds to the
open file description). A timeout turns a stuck holder into LockTimeoutError,
which the HTTP layer reports as "busy, retry", rather than a hung request.
"""
import fcntl
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

LOCK_FILENAME = ".write.lock"
_POLL_SECONDS = 0.05


class LockTimeoutError(TimeoutError):
    """The lock was not free within the timeout."""


@contextmanager
def file_lock(lock_path: Path, timeout: float | None = None) -> Iterator[None]:
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | (fcntl.LOCK_NB if deadline is not None else 0))
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise LockTimeoutError(f"{lock_path} is held by another writer") from None
                time.sleep(_POLL_SECONDS)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def output_write_lock(output_root: Path, timeout: float | None = None):
    """The one lock every writer of output/ and of object folders takes."""
    return file_lock(Path(output_root) / LOCK_FILENAME, timeout)
