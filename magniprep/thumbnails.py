"""Disk-cached thumbnails for the object page (upload_features_PRD UP-FR4, §9.2).

A level can hold dozens of 20 MB captures; decoding every one on each visit
would pin the decode limiter and memory. Each thumbnail is decoded once and
cached as a JPEG under `<cache_root>/thumbs/`, keyed by the source's resolved
path, size and modification time -- a replaced or edited file gets a new key,
so a stale thumbnail is never served. The cache is disposable: deleting it
only costs re-decoding. Writes are atomic (temp file + os.replace), so a
reader never sees a half-written thumbnail.
"""
import hashlib
import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

from magniprep.decode_limiter import DecodeLimiter
from magniprep.image_header import read_dimensions

THUMBS_DIR = "thumbs"
_SECONDS_PER_DAY = 86400


def resize_long_side(img: np.ndarray, long_side: int) -> np.ndarray:
    """Scale so the longer side is `long_side`; never upscale."""
    height, width = img.shape[:2]
    longest = max(height, width)
    if longest <= long_side:
        return img
    scale = long_side / longest
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def thumbnail_cache_path(cache_root: Path, source: Path, long_side: int) -> Path:
    source = Path(source).resolve()
    stat = source.stat()
    key = hashlib.sha256(f"{source}|{stat.st_size}|{stat.st_mtime_ns}|{long_side}".encode()).hexdigest()
    return Path(cache_root) / THUMBS_DIR / f"{key}.jpg"


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".jpg")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def get_thumbnail(
    cache_root: Path, source: Path, long_side: int, jpeg_quality: int, limiter: DecodeLimiter,
    max_pixels: int | None = None,
) -> bytes:
    """JPEG bytes of `source`'s thumbnail. Raises ValueError for an image that
    cannot be decoded (ImageTooLargeError, a ValueError, when its header claims
    more than `max_pixels` -- checked before any decode, since the decode
    limiter caps how many decodes run, not how big one is) and DecodeBusyError
    when a cache miss finds no free decode slot."""
    cached = thumbnail_cache_path(cache_root, source, long_side)
    if cached.is_file():
        return cached.read_bytes()
    if max_pixels is not None:
        read_dimensions(source, max_pixels)
    with limiter.slot():
        img = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"cannot decode image {Path(source).name}")
        ok, buf = cv2.imencode(".jpg", resize_long_side(img, long_side), [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        del img  # free the full-size array before leaving the slot
    if not ok:
        raise ValueError(f"cannot encode a thumbnail for {Path(source).name}")
    data = buf.tobytes()
    try:
        _write_atomic(cached, data)
    except OSError as exc:  # a full or read-only cache must not turn a good image into a 404
        print(f"[thumbnails] could not cache {cached.name}: {exc}", file=sys.stderr)
    return data


def prune_thumbnails(cache_root: Path, max_age_days: int, now: float) -> int:
    """Delete cached thumbnails not written for `max_age_days` (edited or deleted
    sources leave orphans behind). Returns how many were removed."""
    folder = Path(cache_root) / THUMBS_DIR
    if not folder.is_dir():
        return 0
    cutoff = now - max_age_days * _SECONDS_PER_DAY
    removed = 0
    for path in folder.glob("*.jpg"):
        try:
            if path.stat().st_mtime < cutoff:
                path.unlink()
                removed += 1
        except OSError:
            continue  # vanished or unreadable: nothing to prune
    return removed
