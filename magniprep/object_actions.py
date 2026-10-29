"""Object mutations: create, upload, delete, mark excluded (upload_features_PRD
§6.2-6.6, UP-FR6-27; spec MAGNI-DOM-011).

Rules every action follows:
- Only top-level object folders under the data root are changed (§5.3); the
  client names an object and a path, never a file system location.
- A locked image (any manifest reference, object_state §5.2) is never deleted,
  renamed or re-flagged; an object with results is never deleted.
- Nothing changes while the object is queued or running in an analysis
  (UP-FR27), or once the change log is full (`audit_log_max_bytes`).
- Every change happens under the cross-process write lock and is appended to
  the change log. Refusals are returned to the caller, not logged, so a guest
  cannot fill the log with failed attempts.
- Uploads stream and validate OUTSIDE the lock (a slow client must not block
  reviewers); only the final re-checks and the atomic placement run inside it.
"""
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO

from magniprep.decode_limiter import DecodeBusyError, DecodeLimiter
from magniprep.discovery import SUPPORTED_MAGNIFICATIONS, find_magnification_token, find_sample
from magniprep.file_lock import LockTimeoutError, output_write_lock
from magniprep.image_header import read_dimensions
from magniprep.object_names import (
    InvalidNameError, case_insensitive_conflict, excluded_name, find_stem_collision, level_folder_name,
    overview_file_name, unexcluded_name, validate_file_name, validate_object_name,
)
from magniprep.object_state import ObjectNotFoundError, can_trash_object, object_status, output_exists
from magniprep.object_trash import move_to_trash
from magniprep.thumbnails import get_thumbnail
from magniprep.upload_audit import RESULT_OK, AuditEntry, append_audit
from magniprep.upload_config import UploadConfig
from magniprep.rate_limit import RateLimitError, WriteBudget
from magniprep.uploads import INCOMING_DIR, SpaceGuard, UploadError, check_length, place, receive, validate_image

LOCK_WAIT_SECONDS = 10.0
ROLES = ("overview", "image")


class ObjectActionError(ValueError):
    def __init__(self, status: int, message: str, retry_after_seconds: int | None = None):
        super().__init__(message)
        self.status = status
        self.retry_after_seconds = retry_after_seconds


@dataclass(frozen=True)
class ActionContext:
    input_root: Path
    output_root: Path
    trash_root: Path
    cache_root: Path
    audit_path: Path
    config: UploadConfig
    limiter: DecodeLimiter
    space: SpaceGuard
    is_busy: Callable[[str], bool] = field(default=lambda name: False)
    clock: Callable[[], datetime] = field(default=lambda: datetime.now(timezone.utc))
    # Hosted mode: per-client change/byte budget (None = unlimited, the local app).
    budget: WriteBudget | None = None


@contextmanager
def _locked(ctx: ActionContext) -> Iterator[None]:
    acquired = False
    try:
        with output_write_lock(ctx.output_root, LOCK_WAIT_SECONDS):
            acquired = True
            yield
    except LockTimeoutError as exc:
        if acquired:  # raised by the body, not by acquiring the lock
            raise
        raise ObjectActionError(503, "another change is in progress; try again in a moment") from exc


def _spend(ctx: ActionContext, rate_key: str | None, upload_bytes: int = 0) -> None:
    if ctx.budget is None:
        return
    try:
        ctx.budget.spend(rate_key, upload_bytes)
    except RateLimitError as exc:
        raise ObjectActionError(429, str(exc), exc.retry_after_seconds) from exc


def _check_trash_room(ctx: ActionContext) -> None:
    """Deleted items stay in the trash until the purge; cap it so deletes cannot fill the disk."""
    trash = Path(ctx.trash_root)
    used = sum(p.stat().st_size for p in trash.rglob("*") if p.is_file() and not p.is_symlink()) if trash.is_dir() else 0
    if used >= ctx.config.trash_max_bytes:
        raise ObjectActionError(507, "the trash is full; the owner must purge it before more deletes")


def _audit(ctx: ActionContext, actor: str, action: str, name: str, **extra) -> None:
    append_audit(ctx.audit_path, AuditEntry(
        at=ctx.clock().isoformat(), actor=actor, action=action, object=name, path=extra.get("path"),
        bytes=extra.get("bytes"), sha256=extra.get("sha256"), trash_path=extra.get("trash_path"), result=RESULT_OK,
    ))


def _preflight(ctx: ActionContext, name: str) -> Path:
    """The object's folder, after the checks every mutation shares."""
    if not isinstance(name, str) or name in ("", ".", "..") or "/" in name or "\\" in name or "\x00" in name:
        raise ObjectActionError(404, "no such object")
    folder = Path(ctx.input_root) / name
    root = Path(ctx.input_root).resolve()
    if folder.is_symlink() or not folder.is_dir() or folder.resolve().parent != root:
        raise ObjectActionError(404, "no such object")
    if ctx.is_busy(name):
        raise ObjectActionError(409, "this object is being analysed; try again when the analysis has finished")
    if ctx.audit_path.is_file() and ctx.audit_path.stat().st_size >= ctx.config.audit_log_max_bytes:
        raise ObjectActionError(507, "the change log is full; the owner must archive it before more changes")
    return folder


def create_object(ctx: ActionContext, name: str, actor: str, rate_key: str | None = None) -> str:
    try:
        validate_object_name(name, ctx.config.max_object_name_length)
    except InvalidNameError as exc:
        raise ObjectActionError(400, str(exc)) from exc
    if ctx.audit_path.is_file() and ctx.audit_path.stat().st_size >= ctx.config.audit_log_max_bytes:
        raise ObjectActionError(507, "the change log is full; the owner must archive it before more changes")
    _spend(ctx, rate_key)
    root = Path(ctx.input_root)
    with _locked(ctx):
        clash = case_insensitive_conflict((p.name for p in root.iterdir()), name)
        if clash is not None:
            raise ObjectActionError(409, f"an object named {clash!r} already exists")
        if output_exists(ctx.output_root, name):
            raise ObjectActionError(409, "analysis results already exist under this name; choose another name")
        try:
            (root / name).mkdir()
        except FileExistsError as exc:
            raise ObjectActionError(409, f"an object named {name!r} already exists") from exc
        _audit(ctx, actor, "create_object", name)
    return name


# ---- uploads -----------------------------------------------------------------

def _level_files(ctx: ActionContext, name: str) -> dict[int, list[str]]:
    """Every image of the object (excluded ones included) by magnification, as
    paths inside the object ("5x.bmp", "10x images/10x_1.bmp")."""
    sample = find_sample(ctx.input_root, name)
    if sample is None:
        return {}
    files: dict[int, list[str]] = {}
    found = [(i.magnification, i.relative_path) for lvl in sample.levels for i in lvl.images]
    found += [(e.magnification, e.relative_path) for e in sample.excluded]
    for mag, rel in found:
        files.setdefault(mag, []).append(rel[len(name) + 1:])
    return files


def _level_folder(obj_dir: Path, magnification: int) -> Path:
    """The existing folder for this level (hand-made names included), else the guided name."""
    # Symlinked folders are never written through (one could lead outside the data root).
    matches = sorted(d for d in obj_dir.iterdir()
                     if d.is_dir() and not d.is_symlink() and find_magnification_token(d.name) == magnification)
    guided = obj_dir / level_folder_name(magnification)
    return guided if guided in matches or not matches else matches[0]


def _collides(files: list[str], file_name: str) -> str | None:
    wanted_name, wanted_stem = file_name.casefold(), Path(file_name).stem.casefold()
    return next((f for f in files if Path(f).name.casefold() == wanted_name
                 or Path(f).stem.casefold() == wanted_stem), None)


def _target(ctx: ActionContext, name: str, obj_dir: Path, level: int, role: str, filename: str) -> Path:
    """Where this upload goes, or ObjectActionError if the layout rules refuse it."""
    files = _level_files(ctx, name)
    overview_levels = [m for m, fs in files.items() if any("/" not in f for f in fs)]
    if role == "overview":
        if level not in ctx.config.overview_magnifications:
            raise ObjectActionError(400, f"{level}x cannot be the overview level")
        if output_exists(ctx.output_root, name):
            raise ObjectActionError(409, "the overview of an analysed object is part of its results and cannot change")
        if files and min(files) <= level:
            raise ObjectActionError(409, "this object already has its overview, or images at or below that level")
        dest = obj_dir / overview_file_name(level, filename)
        clash = find_stem_collision(obj_dir, dest.name)
    else:
        lowest_overview = min(overview_levels, default=None)
        if lowest_overview is not None and level <= lowest_overview:
            raise ObjectActionError(400, f"images must be at a higher magnification than the {lowest_overview}x overview")
        level_files = files.get(level, [])
        if level_files and all("/" not in f for f in level_files):
            raise ObjectActionError(409, f"{level}x images sit directly in the object folder; fix the layout by hand first")
        dest = _level_folder(obj_dir, level) / filename
        clash = _collides(level_files, filename) or find_stem_collision(dest.parent, filename)
    if clash is not None:
        raise ObjectActionError(409, f"{Path(clash).name!r} already uses this name (or the same name with another extension)")
    if dest.parent.is_symlink() or not dest.parent.resolve().is_relative_to(obj_dir.resolve()):
        raise ObjectActionError(409, "this level's folder is a link; fix the layout by hand first")
    return dest


def _resolution_warning(ctx: ActionContext, name: str, dest: Path, size: tuple[int, int]) -> str | None:
    for files in _level_files(ctx, name).values():
        for rel in files:
            other = Path(ctx.input_root) / name / rel
            if other == dest or Path(rel).name.startswith("!"):
                continue
            try:
                if read_dimensions(other) != size:
                    return (f"this image is {size[0]}x{size[1]} but others in the object differ; "
                            "analysis is blocked until every image has the same resolution")
            except ValueError:
                continue
    return None


def upload_image(
    ctx: ActionContext, name: str, level, role: str, filename: str, stream: BinaryIO, content_length, actor: str,
    rate_key: str | None = None,
) -> dict:
    if role not in ROLES:
        raise ObjectActionError(400, "role must be 'overview' or 'image'")
    try:
        level = int(level)
        validate_file_name(filename, ctx.config.max_file_name_length)
    except (TypeError, ValueError) as exc:
        raise ObjectActionError(400, str(exc) if isinstance(exc, InvalidNameError) else "level must be a number") from exc
    if level not in SUPPORTED_MAGNIFICATIONS:
        raise ObjectActionError(400, f"level must be one of {SUPPORTED_MAGNIFICATIONS}")
    obj_dir = _preflight(ctx, name)
    _target(ctx, name, obj_dir, level, role, filename)  # refuse before reading a byte
    try:
        length = check_length(None if content_length is None else str(content_length), ctx.config)
        _spend(ctx, rate_key, length)
        with ctx.space.reserve(obj_dir, length):
            incoming = receive(stream, length, Path(ctx.cache_root) / INCOMING_DIR,
                               ctx.config.upload_min_rate_bytes_per_second)
            try:
                size = validate_image(incoming.path, ctx.config, ctx.limiter)
                with _locked(ctx):
                    _preflight(ctx, name)
                    dest = _target(ctx, name, obj_dir, level, role, filename)
                    dest.parent.mkdir(exist_ok=True)
                    place(incoming.path, dest)
                    rel = dest.relative_to(ctx.input_root).as_posix()
                    try:
                        _audit(ctx, actor, "upload", name, path=rel, bytes=incoming.size_bytes, sha256=incoming.sha256)
                    except BaseException:
                        dest.unlink(missing_ok=True)  # an unlogged change must not stay (UP-FR24)
                        raise
            finally:
                incoming.path.unlink(missing_ok=True)
    except UploadError as exc:
        raise ObjectActionError(exc.status, str(exc)) from exc
    except DecodeBusyError as exc:
        raise ObjectActionError(503, str(exc)) from exc
    _warm_thumbnail(ctx, dest)
    return {"path": rel, "size_bytes": incoming.size_bytes, "sha256": incoming.sha256,
            "width": size[0], "height": size[1], "warning": _resolution_warning(ctx, name, dest, size)}


def _warm_thumbnail(ctx: ActionContext, dest: Path) -> None:
    """UP-FR4: make the thumbnail now, best effort (a busy server just makes it on first view)."""
    try:
        get_thumbnail(ctx.cache_root, dest, ctx.config.thumbnail_long_side, ctx.config.thumbnail_jpeg_quality,
                      ctx.limiter, max_pixels=ctx.config.max_upload_pixels)
    except (DecodeBusyError, ValueError, OSError):
        pass


# ---- delete / exclude --------------------------------------------------------

def _unlocked_image(ctx: ActionContext, name: str, path: str):
    try:
        status = object_status(ctx.input_root, ctx.output_root, name)
    except ObjectNotFoundError as exc:
        raise ObjectActionError(404, "no such object") from exc
    image = next((i for i in status.images if i.path == path), None)
    if image is None:
        raise ObjectActionError(404, "no such image in this object")
    if image.locked:
        raise ObjectActionError(409, "this image is used by analysis results, so it cannot be changed")
    return image


def delete_image(ctx: ActionContext, name: str, path: str, actor: str, rate_key: str | None = None) -> Path:
    _preflight(ctx, name)
    _check_trash_room(ctx)
    _spend(ctx, rate_key)
    with _locked(ctx):
        _unlocked_image(ctx, name, path)
        dest = move_to_trash(ctx.trash_root, name, Path(ctx.input_root) / path, path[len(name) + 1:], ctx.clock())
        _audit(ctx, actor, "delete_image", name, path=path, trash_path=str(dest))
    return dest


def delete_object(
    ctx: ActionContext, name: str, confirm_name: str, actor: str, rate_key: str | None = None,
) -> Path:
    obj_dir = _preflight(ctx, name)
    if confirm_name != name:
        raise ObjectActionError(400, "type the object's exact name to confirm deleting it")
    _check_trash_room(ctx)
    _spend(ctx, rate_key)
    with _locked(ctx):
        state = object_status(ctx.input_root, ctx.output_root, name).state
        if not can_trash_object(state) or output_exists(ctx.output_root, name):
            raise ObjectActionError(409, "an object with analysis results cannot be deleted")
        dest = move_to_trash(ctx.trash_root, name, obj_dir, None, ctx.clock())
        _audit(ctx, actor, "delete_object", name, trash_path=str(dest))
    return dest


def set_excluded(
    ctx: ActionContext, name: str, path: str, excluded: bool, actor: str, rate_key: str | None = None,
) -> str:
    _preflight(ctx, name)
    _spend(ctx, rate_key)
    with _locked(ctx):
        _unlocked_image(ctx, name, path)
        source = Path(ctx.input_root) / path
        try:
            new_name = excluded_name(source.name) if excluded else unexcluded_name(source.name)
        except InvalidNameError as exc:
            raise ObjectActionError(400, str(exc)) from exc
        clash = find_stem_collision(source.parent, new_name)
        if clash is not None and clash != source.name:
            raise ObjectActionError(409, f"{clash!r} already uses that name; delete or rename it first")
        target = source.with_name(new_name)
        if target.exists() or target.is_symlink():
            raise ObjectActionError(409, f"{new_name!r} already exists")
        # One atomic rename (a crash can never leave both names); safe from overwriting
        # because every writer of object folders holds this same lock.
        os.rename(source, target)
        new_path = target.relative_to(ctx.input_root).as_posix()
        _audit(ctx, actor, "exclude" if excluded else "unexclude", name, path=new_path)
    return new_path
