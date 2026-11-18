"""Pre-training patch shards (GAN-FR13, GAN-FR61; decision D11).

A shard is a compressed ``.npz`` holding ``hr`` (N, P, P) uint8 gray high-mag patches
and ``coords`` (N, 2) int32 level-0 (y, x) positions in their slide. Shards hold HR only:
the low-mag input is synthesised on the fly during training from the calibrated
degradation (``magnigan.degrade``), so every epoch sees a fresh degradation (D11).

``manifest.json`` lists every shard with its SHA-256, the slides finished and rejected,
and provenance. Shards are always loaded with ``allow_pickle=False`` after their hash is
checked on the exact bytes loaded, and only from inside the shard folder.
"""
import hashlib
import io
import json
import os
import re
import tempfile
import zipfile
import zlib
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

MANIFEST_FILE = "manifest.json"
ENTRY_KEYS = ("file", "sha256", "count", "slide")
SHARD_FORMAT_VERSION = 1
SLIDE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")


class ShardError(ValueError):
    """A shard or the manifest is missing, tampered with, unsafe or malformed."""


def _atomic_bytes(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _check_arrays(hr: np.ndarray, coords: np.ndarray) -> None:
    if hr.dtype != np.uint8 or hr.ndim != 3 or hr.shape[1] != hr.shape[2]:
        raise ValueError("hr must be uint8 of shape (N, P, P)")
    if coords.shape != (hr.shape[0], 2) or not np.issubdtype(coords.dtype, np.integer):
        raise ValueError("coords must be integers of shape (N, 2)")


def write_shard(folder: Path, slide: str, index: int, hr: np.ndarray, coords: np.ndarray) -> dict:
    """Write one shard atomically and return its manifest entry."""
    if not SLIDE_NAME.fullmatch(slide):
        raise ValueError(f"invalid slide name {slide!r}")
    _check_arrays(hr, coords)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, hr=hr, coords=coords.astype(np.int32))
    data = buffer.getvalue()
    name = f"shard-{slide}-{index:04d}.npz"
    _atomic_bytes(Path(folder) / name, data)
    return {"file": name, "sha256": hashlib.sha256(data).hexdigest(), "count": int(hr.shape[0]),
            "slide": slide, "bytes": len(data)}


def read_shard(path: Path, sha256: str) -> tuple[np.ndarray, np.ndarray]:
    """(hr, coords) from a shard whose bytes match `sha256`; never unpickles."""
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ShardError(f"{Path(path).name}: sha256 does not match the manifest")
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            hr, coords = archive["hr"], archive["coords"]
    except (ValueError, KeyError, OSError, zipfile.BadZipFile, zlib.error) as exc:
        raise ShardError(f"{Path(path).name}: not a valid shard ({exc})") from exc
    try:
        _check_arrays(hr, coords)
    except ValueError as exc:
        raise ShardError(f"{Path(path).name}: {exc}") from exc
    return hr, coords


@dataclass(frozen=True)
class ShardManifest:
    shards: list = field(default_factory=list)
    slides_done: list = field(default_factory=list)
    rejected: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)
    format_version: int = SHARD_FORMAT_VERSION

    @property
    def total(self) -> int:
        return sum(entry["count"] for entry in self.shards)

    @property
    def total_bytes(self) -> int:
        return sum(entry.get("bytes", 0) for entry in self.shards)

    @classmethod
    def load(cls, folder: Path) -> "ShardManifest":
        path = Path(folder) / MANIFEST_FILE
        if not path.is_file():
            return cls()
        try:
            manifest = cls(**json.loads(path.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, TypeError) as exc:
            raise ShardError(f"invalid {MANIFEST_FILE}: {exc}") from exc
        if any(not isinstance(e, dict) or any(k not in e for k in ENTRY_KEYS) for e in manifest.shards):
            raise ShardError(f"invalid {MANIFEST_FILE}: every shard entry needs {', '.join(ENTRY_KEYS)}")
        return manifest

    def with_slide(self, slide: str, entries: list[dict], provenance: dict | None = None) -> "ShardManifest":
        source = {**self.provenance.get("source", {}), **({slide: provenance} if provenance else {})}
        rejected = {name: why for name, why in self.rejected.items() if name != slide}   # review M2
        return ShardManifest([*self.shards, *entries], [*self.slides_done, slide], rejected,
                             {**self.provenance, "source": source}, self.format_version)

    def with_rejected(self, slide: str, reason: str) -> "ShardManifest":
        return ShardManifest(list(self.shards), list(self.slides_done), {**self.rejected, slide: reason},
                             dict(self.provenance), self.format_version)

    def with_provenance(self, **items) -> "ShardManifest":
        return ShardManifest(list(self.shards), list(self.slides_done), dict(self.rejected),
                             {**self.provenance, **items}, self.format_version)

    def save(self, folder: Path) -> None:
        text = json.dumps(asdict(self), indent=2, sort_keys=True) + "\n"
        _atomic_bytes(Path(folder) / MANIFEST_FILE, text.encode("utf-8"))


def iter_patches(folder: Path) -> Iterator[np.ndarray]:
    """Yield each shard's HR patches, verifying every shard and its location."""
    root = Path(folder).resolve()
    for entry in ShardManifest.load(root).shards:
        path = (root / entry["file"]).resolve()
        if path.parent != root:
            raise ShardError(f"shard {entry['file']!r} is outside the shard folder")
        yield read_shard(path, entry["sha256"])[0]
