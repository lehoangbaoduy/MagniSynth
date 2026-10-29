"""Trash folder for deleted objects/images and its timed purge (spec
MAGNI-DOM-009, upload_features_PRD UP-FR23, UP-FR23a).

The trash lives outside the data root, so discovery never sees it. Each
deletion becomes one entry named `<UTC %Y%m%dT%H%M%SZ>__<quoted object name>`
(plus `__<n>` when two land in the same second); a single image keeps its
path inside the object below the entry. Age is read from that prefix, never
from file times, which a tar restore can change. The purge only ever touches
entries whose names parse, and unlinks a symlinked entry without following it.
"""
import os
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath
from urllib.parse import quote, unquote

from magniprep.upload_audit import RESULT_OK, SYSTEM_ACTOR, AuditEntry, append_audit

TIMESTAMP_FORMAT = "%Y%m%dT%H%M%SZ"
SEPARATOR = "__"
_QUOTE_SAFE = " -.(),!"
_MAX_SAME_SECOND_ENTRIES = 10_000


@dataclass(frozen=True)
class TrashEntry:
    path: str
    object: str
    trashed_at: datetime


def _encode_name(object_name: str) -> str:
    # quote() always leaves "_" alone; encoding it by hand guarantees the
    # `__<n>` same-second suffix can never be confused with an object name
    # that itself ends in "__<digits>" (security review UP-1, confirmed).
    return quote(object_name, safe=_QUOTE_SAFE).replace("_", "%5F")


def _reserve_entry(trash_root: Path, object_name: str, now: datetime) -> Path:
    """Create (and so claim) a fresh, empty entry folder. mkdir is atomic, so
    two deletions in the same second can never share or overwrite an entry."""
    base = f"{now.strftime(TIMESTAMP_FORMAT)}{SEPARATOR}{_encode_name(object_name)}"
    for n in range(1, _MAX_SAME_SECOND_ENTRIES):
        candidate = trash_root / (base if n == 1 else f"{base}{SEPARATOR}{n}")
        try:
            candidate.mkdir()
        except FileExistsError:
            continue
        return candidate
    raise OSError(f"too many trash entries for {object_name!r} in one second")


def _safe_inner(inner_path: str) -> PurePosixPath:
    inner = PurePosixPath(inner_path)
    if inner.is_absolute() or ".." in inner.parts or not inner.parts:
        raise ValueError(f"inner path must stay inside the trash entry: {inner_path!r}")
    return inner


def move_to_trash(
    trash_root: Path, object_name: str, source: Path, inner_path: str | None, now: datetime,
) -> Path:
    """Move `source` (one image, or a whole object folder when `inner_path` is
    None) into a new trash entry and return where it landed.

    The caller confines `source` to the data root. The trash must be on the
    same volume as the data: a folder is moved with one atomic rename onto the
    freshly reserved (empty) entry, which never nests it inside another entry."""
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    inner = _safe_inner(inner_path) if inner_path is not None else None
    trash_root = Path(trash_root)
    trash_root.mkdir(parents=True, exist_ok=True)
    entry = _reserve_entry(trash_root, object_name, now.astimezone(timezone.utc))
    if inner is None:
        if not Path(source).is_dir():
            # A single file becomes the entry itself; free the reservation first. A writer
            # racing for this exact name would have to mkdir it, which makes this rename fail
            # loudly (file onto directory) rather than overwrite anything.
            entry.rmdir()
        os.rename(source, entry)  # a folder replaces the empty reserved folder atomically
        return entry
    dest = entry.joinpath(*inner.parts)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source), str(dest))
    return dest


def _parse(entry: Path) -> TrashEntry | None:
    stamp, sep, rest = entry.name.partition(SEPARATOR)
    if not sep or not rest:
        return None
    try:
        trashed_at = datetime.strptime(stamp, TIMESTAMP_FORMAT).replace(tzinfo=timezone.utc)
    except ValueError:
        return None
    quoted_name = rest.rsplit(SEPARATOR, 1)[0] if rest.rsplit(SEPARATOR, 1)[-1].isdigit() else rest
    return TrashEntry(path=str(entry), object=unquote(quoted_name), trashed_at=trashed_at)


def list_trash(trash_root: Path) -> list[TrashEntry]:
    trash_root = Path(trash_root)
    if not trash_root.is_dir():
        return []
    parsed = (_parse(child) for child in sorted(trash_root.iterdir()))
    return [entry for entry in parsed if entry is not None]


def _remove(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    else:
        shutil.rmtree(path)


def purge_trash(trash_root: Path, retention_days: int, now: datetime, audit_path: Path) -> list[TrashEntry]:
    """Permanently delete entries older than `retention_days` (strictly), and
    audit-log each one as actor `system`. Returns the purged entries. One entry
    that cannot be removed is logged as failed and does not stop the rest."""
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    if retention_days < 0:
        raise ValueError(f"retention_days must not be negative, got {retention_days}")
    cutoff = timedelta(days=retention_days)
    purged = []
    for entry in list_trash(trash_root):
        if now - entry.trashed_at <= cutoff:
            continue
        try:
            _remove(Path(entry.path))
            result = RESULT_OK
        except OSError as exc:
            result = f"failed: {type(exc).__name__}: {exc}"
            print(f"[object_trash] could not purge {entry.path}: {exc}", file=sys.stderr)
        append_audit(audit_path, AuditEntry(
            at=now.isoformat(), actor=SYSTEM_ACTOR, action="purge_trash", object=entry.object,
            path=None, bytes=None, sha256=None, trash_path=entry.path, result=result,
        ))
        if result == RESULT_OK:
            purged.append(entry)
    return purged
