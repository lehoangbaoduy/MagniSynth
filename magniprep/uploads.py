"""Streaming upload pipeline (upload_features_PRD UP-FR13, UP-FR17, UP-NFR3, UP-NFR3a;
spec MAGNI-DOM-011 UploadLifecycle: requested -> receiving -> validating -> placed,
or refused at any step).

Order matters, because every check that can refuse must run before the work it
protects:
1. `check_length`  -- the declared size, before a byte is read (400/413).
2. `SpaceGuard`    -- free space minus uploads still in flight, from the
                      declared size, before reading (507).
3. `receive`       -- stream to a temp file under `<cache_root>/incoming/`,
                      hashing as it goes; never waits on a lock or a decode
                      slot while bytes are pending (Fly proxy idle timeout).
4. `validate_image`-- header pixel check, then a full decode inside a decode
                      slot (413/415); nothing is converted.
5. `place`         -- os.link into the object folder: creates the name only if
                      it does not exist, so a racing upload can never overwrite
                      (409); the temp file is always removed.
The temp folder must be on the same volume as the data so step 5 is atomic.
"""
import hashlib
import os
import shutil
import socket
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from magniprep.decode_limiter import DecodeLimiter
from magniprep.image_header import ImageTooLargeError, UnreadableImageError, read_dimensions
from magniprep.imaging import load_grayscale
from magniprep.upload_config import UploadConfig

CHUNK_BYTES = 1024 * 1024
TEMP_SUFFIX = ".part"
INCOMING_DIR = "incoming"  # under cache_root; temp files of uploads in progress
MIN_UPLOAD_SECONDS = 60  # every upload gets at least this long, however small


class UploadError(ValueError):
    """An upload refused for a reason the client should see, with its HTTP status."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class IncomingUpload:
    path: Path
    size_bytes: int
    sha256: str


def check_length(raw: str | None, config: UploadConfig) -> int:
    """The declared Content-Length as an int, or UploadError (400 malformed, 413 too large)."""
    # isascii() too: str.isdigit() also accepts "²" and other digits int() rejects.
    if raw is None or not (raw.strip().isascii() and raw.strip().isdigit()):
        raise UploadError(400, "a numeric Content-Length is required")
    length = int(raw.strip())
    if length <= 0:
        raise UploadError(400, "the upload is empty")
    if length > config.max_upload_bytes:
        raise UploadError(413, f"file is larger than the {config.max_upload_bytes // (1024 * 1024)} MB limit")
    return length


class SpaceGuard:
    """Refuses an upload that would leave less than `reserve_bytes` free, counting
    other uploads that are still being received (their bytes are not on disk yet)."""

    def __init__(self, reserve_bytes: int, disk_usage: Callable = shutil.disk_usage, max_in_flight: int | None = None):
        self._reserve = reserve_bytes
        self._disk_usage = disk_usage
        self._max_in_flight = max_in_flight
        self._in_flight = 0
        self._uploads = 0
        self._lock = threading.Lock()

    @contextmanager
    def reserve(self, folder: Path, nbytes: int) -> Iterator[None]:
        with self._lock:
            if self._max_in_flight is not None and self._uploads >= self._max_in_flight:
                raise UploadError(503, "too many uploads are in progress; try again shortly")
            free = self._disk_usage(folder).free
            if free - self._in_flight - nbytes < self._reserve:
                raise UploadError(507, "not enough free storage on the server for this upload")
            self._in_flight += nbytes
            self._uploads += 1
        try:
            yield
        finally:
            with self._lock:
                self._in_flight -= nbytes
                self._uploads -= 1


def receive(
    stream: BinaryIO, length: int, incoming_dir: Path, min_rate_bytes_per_second: int | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> IncomingUpload:
    """Read exactly `length` bytes into a new temp file. A short body, a stalled
    client (per-read socket timeout) or one slower on average than
    `min_rate_bytes_per_second` (an overall deadline, against slowloris) removes
    the temp file and raises UploadError (400 / 408)."""
    incoming_dir = Path(incoming_dir)
    incoming_dir.mkdir(parents=True, exist_ok=True)
    deadline = None
    if min_rate_bytes_per_second:
        deadline = clock() + max(MIN_UPLOAD_SECONDS, length / min_rate_bytes_per_second)
    fd, tmp_name = tempfile.mkstemp(dir=incoming_dir, suffix=TEMP_SUFFIX)
    tmp = Path(tmp_name)
    digest, remaining = hashlib.sha256(), length
    try:
        with os.fdopen(fd, "wb") as out:
            while remaining:
                chunk = stream.read(min(CHUNK_BYTES, remaining))
                if not chunk:
                    raise UploadError(400, "the upload was interrupted before it finished")
                out.write(chunk)
                digest.update(chunk)
                remaining -= len(chunk)
                if remaining and deadline is not None and clock() > deadline:
                    raise UploadError(408, "the upload was too slow and was dropped")
    except (socket.timeout, TimeoutError) as exc:
        tmp.unlink(missing_ok=True)
        raise UploadError(408, "the upload stalled and was dropped") from exc
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return IncomingUpload(path=tmp, size_bytes=length, sha256=digest.hexdigest())


def validate_image(path: Path, config: UploadConfig, limiter: DecodeLimiter) -> tuple[int, int]:
    """(width, height) of an acceptable image: header within the pixel limit, then a
    full decode proving it is 8-bit single-channel (the pipeline's own rule)."""
    try:
        width, height = read_dimensions(path, config.max_upload_pixels)
    except ImageTooLargeError as exc:
        raise UploadError(413, str(exc)) from exc
    except UnreadableImageError as exc:
        raise UploadError(415, "not a readable BMP, TIFF, JPEG or PNG image") from exc
    with limiter.slot():
        try:
            load_grayscale(path)
        except ValueError as exc:
            raise UploadError(415, _decode_message(exc)) from exc
    return width, height


def _decode_message(exc: ValueError) -> str:
    text = str(exc)
    if "bit depth" in text:
        return "only 8-bit images are accepted (this one is deeper); nothing was converted"
    if "channel" in text:
        return "only single-channel (grayscale) images are accepted; nothing was converted"
    return "the image could not be decoded"


def place(temp: Path, dest: Path) -> None:
    """Move `temp` to `dest` only if `dest` does not exist (atomic, no overwrite)."""
    try:
        os.link(temp, dest)
    except FileExistsError as exc:
        raise UploadError(409, f"a file named {dest.name!r} already exists here") from exc
    finally:
        Path(temp).unlink(missing_ok=True)


def sweep_incoming(incoming_dir: Path, max_age_seconds: int, now: float) -> int:
    """Remove temp files left by interrupted uploads. Returns how many."""
    folder = Path(incoming_dir)
    if not folder.is_dir():
        return 0
    removed = 0
    for path in folder.glob(f"*{TEMP_SUFFIX}"):
        try:
            if now - path.stat().st_mtime > max_age_seconds:
                path.unlink()
                removed += 1
        except OSError:
            continue
    return removed
