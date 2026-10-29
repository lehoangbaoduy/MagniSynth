"""Owner round trip between the Fly volume and the owner's machine (spec
MAGNI-DOM-013; upload_features_PRD UP-FR35-39, UP-NFR6).

The shell scripts in plan/ move data with `flyctl ssh console`; everything that
needs care happens here, on one side or the other:

- **Transfer:** `pack` writes an object's folder as a tar stream (regular files
  and folders only, symlinks never followed, hard links sent as plain files),
  ending each object with a `.sync-complete` member that states its file count
  and size. `unpack` reads one into a staging folder and refuses anything
  unexpected (absolute or `..` paths, links, devices, another object's folder)
  and any object whose end marker is missing or disagrees: tar itself treats a
  stream cut at a member boundary as complete. It also keeps 1 GiB free.
- **Pull** (owner's machine): raw images are merged without deleting anything
  (UP-FR39). For an object with new images, the volume's results replace the
  local ones (the old ones are kept under `.sync/replaced/`), and a **sync
  snapshot** records the SHA-256 of every manifest as the volume had it.
- **Push** (volume): `apply_object` takes the pushed results, checks them, and,
  holding the cross-process write lock, replaces the object's results only if
  the volume's manifests still match the snapshot. A manifest absent at pull
  time must still be absent. Anything else (e.g. a guest's manual anchor in the
  meantime) is refused, so it is never overwritten (UP-FR37). Staging and the
  set-aside old results live in `<data>/.sync-apply/`, beside output/, so they
  never look like objects; results set aside by an interrupted apply are put
  back on the next apply. A retried push that already took effect (the answer
  was lost) reports applied.

Crop paths in manifests are relative to the folder the analysis ran in
(`output/<object>/...`). The app on the volume runs from the folder holding
`output/`, so results analysed with an absolute output path would show no
crops there; they are refused on both sides.

Remote commands take object names as base64 so no name ever needs shell
quoting (`flyctl ssh console -C` is not a shell).
"""
import argparse
import base64
import binascii
import filecmp
import hashlib
import io
import json
import os
import shutil
import sys
import tarfile
import tempfile
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import BinaryIO
from urllib.parse import quote

from magniprep.file_lock import LockTimeoutError, output_write_lock
from magniprep.manifest import read_manifest_json
from magniprep.object_state import has_results
from magniprep.object_status import object_rows

IMAGES_DIR = "magnification images"
APPLIED, REFUSED_CHANGED, REFUSED_INVALID, BUSY = "applied", "refused_changed", "refused_invalid", "busy"
LOCK_WAIT_SECONDS = 30.0
PULL_STATES = ("awaiting_analysis", "new_images")
COMPLETE_MARKER = ".sync-complete"
STATUS_SENTINEL = "MAGNI-STATUS"
DISK_RESERVE_BYTES = 1 << 30
MAX_MEMBERS = 200_000
STALE_SECONDS = 24 * 3600
PARTS = ("reviews", "output")
_CHUNK = 1 << 20
_EXIT_CODES = {APPLIED: 0, REFUSED_CHANGED: 3, BUSY: 4}


class SyncError(ValueError):
    """The transfer or the results cannot be accepted; the message says why."""


@dataclass(frozen=True)
class ApplyOutcome:
    result: str
    message: str


def safe_object_name(name) -> bool:
    """A single, printable path component that cannot hide or escape a folder."""
    return (
        isinstance(name, str) and bool(name) and not name.startswith(".")
        and "/" not in name and "\\" not in name and name.isprintable()
    )


def _require_name(name: str) -> str:
    if not safe_object_name(name):
        raise SyncError(f"not a usable object name: {name!r}")
    return name


# --- snapshot ---------------------------------------------------------------

def manifest_hashes(output_root: Path, name: str) -> dict[str, str]:
    """SHA-256 of each `<pair dir>/manifest.json` of the object; {} when it has none."""
    folder = Path(output_root) / name
    return {
        path.relative_to(folder).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(folder.glob("*/manifest.json"))
    }


def snapshot_path(sync_dir: Path, name: str) -> Path:
    return Path(sync_dir) / "snapshots" / f"{quote(name, safe='')}.json"


def write_snapshot(sync_dir: Path, name: str, manifests: dict[str, str], now: datetime) -> Path:
    path = snapshot_path(sync_dir, _require_name(name))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"object": name, "pulled_at": now.isoformat(), "manifests": manifests}, indent=2))
    os.replace(tmp, path)
    return path


def record_empty_snapshot(sync_dir: Path, name: str, now: datetime) -> Path:
    """For an object pulled while awaiting analysis: the volume had no results."""
    return write_snapshot(sync_dir, name, {}, now)


def read_snapshot(sync_dir: Path, name: str) -> dict:
    path = snapshot_path(sync_dir, name)
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise SyncError(f"no usable sync snapshot for {name!r} ({exc}); pull it first") from exc


# --- transfer ---------------------------------------------------------------

def _add_file(tar: tarfile.TarFile, path: Path, arcname: str) -> int | None:
    """Add one regular file by content (never as a link); None if it is not one."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError:
        return None
    with os.fdopen(fd, "rb") as source:
        stat = os.fstat(source.fileno())
        if not (stat.st_mode & 0o170000 == 0o100000):  # S_ISREG on the opened file, not the name
            return None
        info = tarfile.TarInfo(arcname)
        info.size, info.mtime, info.mode = stat.st_size, int(stat.st_mtime), 0o644
        tar.addfile(info, source)
        return stat.st_size


def _add_bytes(tar: tarfile.TarFile, arcname: str, data: bytes) -> None:
    info = tarfile.TarInfo(arcname)
    info.size, info.mode = len(data), 0o644
    tar.addfile(info, io.BytesIO(data))


def pack(root: Path, names: list[str], out: BinaryIO) -> None:
    """Tar stream of `root/<name>` for each name: folders and regular files only,
    then an end marker per object with its file count and total size."""
    root = Path(root)
    with tarfile.open(fileobj=out, mode="w|") as tar:
        for name in names:
            base = root / _require_name(name)
            if base.is_symlink() or not base.is_dir():
                raise SyncError(f"no folder named {name!r}")
            files = size = 0
            folder = tarfile.TarInfo(name)
            folder.type, folder.mode = tarfile.DIRTYPE, 0o755
            tar.addfile(folder)
            for dirpath, dirnames, filenames in os.walk(base):
                here = Path(dirpath)
                dirnames[:] = sorted(d for d in dirnames if not (here / d).is_symlink())
                for entry in dirnames:
                    info = tarfile.TarInfo(f"{name}/{(here / entry).relative_to(base).as_posix()}")
                    info.type, info.mode = tarfile.DIRTYPE, 0o755
                    tar.addfile(info)
                for entry in sorted(filenames):
                    if entry == COMPLETE_MARKER:
                        continue
                    added = _add_file(tar, here / entry, f"{name}/{(here / entry).relative_to(base).as_posix()}")
                    if added is not None:
                        files, size = files + 1, size + added
            _add_bytes(tar, f"{name}/{COMPLETE_MARKER}", json.dumps({"files": files, "bytes": size}).encode())


def _member_parts(member: tarfile.TarInfo) -> tuple[str, ...]:
    path = PurePosixPath(member.name)
    parts = path.parts
    if path.is_absolute() or "\\" in member.name or not parts or any(
        part in ("", ".", "..") or not part.isprintable() for part in parts
    ):
        raise SyncError(f"refusing unsafe path in transfer: {member.name!r}")
    return parts


def unpack(stream: BinaryIO, staging: Path, allowed: set[str] | None) -> list[str]:
    """Extract a `pack` stream into `staging`; returns the object names found.
    `allowed=None` accepts any safe object name."""
    staging = Path(staging)
    staging.mkdir(parents=True, exist_ok=True)
    names: list[str] = []
    received: dict[str, list[int]] = {}
    complete: set[str] = set()
    try:
        with tarfile.open(fileobj=stream, mode="r|") as tar:
            for count, member in enumerate(tar, start=1):
                if count > MAX_MEMBERS:
                    raise SyncError(f"transfer has more than {MAX_MEMBERS} entries")
                parts = _member_parts(member)
                top = parts[0]
                if not safe_object_name(top) or (allowed is not None and top not in allowed):
                    raise SyncError(f"unexpected folder in transfer: {top!r}")
                if top in complete:
                    raise SyncError(f"data after the end marker of {top!r}")
                if len(parts) == 1 and not member.isdir():
                    raise SyncError(f"{top!r} must be a folder in the transfer")
                if top not in names:
                    names.append(top)
                    received[top] = [0, 0]
                if len(parts) == 2 and parts[1] == COMPLETE_MARKER and member.isfile():
                    _check_marker(top, tar.extractfile(member).read(4096), received[top])
                    complete.add(top)
                    continue
                target = staging.joinpath(*parts)
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    if shutil.disk_usage(staging).free - member.size < DISK_RESERVE_BYTES:
                        raise SyncError(f"not enough free space for {member.name!r} (keeping 1 GiB free)")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    source = tar.extractfile(member)
                    with target.open("wb") as sink:
                        shutil.copyfileobj(source, sink, _CHUNK)
                    received[top][0] += 1
                    received[top][1] += member.size
                else:
                    raise SyncError(f"refusing link or special file in transfer: {member.name!r}")
    except (tarfile.TarError, EOFError, OSError) as exc:
        raise SyncError(f"transfer incomplete or unreadable: {exc}") from exc
    missing = [name for name in names if name not in complete]
    if missing:
        raise SyncError(f"transfer incomplete (no end marker) for {', '.join(map(repr, missing))}")
    return names


def _check_marker(name: str, raw: bytes, received: list[int]) -> None:
    try:
        stated = json.loads(raw)
        expected = [int(stated["files"]), int(stated["bytes"])]
    except (ValueError, KeyError, TypeError) as exc:
        raise SyncError(f"unreadable end marker for {name!r}") from exc
    if expected != received:
        raise SyncError(f"transfer incomplete for {name!r}: expected {expected[0]} file(s) / {expected[1]} bytes, "
                        f"got {received[0]} / {received[1]}")


def merge_tree(src: Path, dest: Path, keep_dir: Path | None = None) -> tuple[int, int]:
    """Copy new or changed files from `src` into `dest`; never deletes anything
    and leaves identical files untouched. A local file that is replaced is first
    moved under `keep_dir` (same relative path). Returns (copied, unchanged)."""
    src, dest = Path(src), Path(dest)
    copied = unchanged = 0
    for path in sorted(p for p in src.rglob("*") if p.is_file()):
        target = dest / path.relative_to(src)
        if target.is_dir() and not target.is_symlink():
            raise SyncError(f"{target} is a folder locally; cannot replace it with a file")
        if target.is_file() and not target.is_symlink() and filecmp.cmp(path, target, shallow=False):
            unchanged += 1
            continue
        if keep_dir is not None and (target.exists() or target.is_symlink()):
            kept = Path(keep_dir) / path.relative_to(src)
            kept.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(target), str(kept))
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
        shutil.copy2(path, tmp)
        os.replace(tmp, target)
        copied += 1
    return copied, unchanged


def _staging(parent: Path, prefix: str) -> Path:
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=parent))


def _stamp(now: datetime) -> str:
    return now.strftime("%Y%m%dT%H%M%S%fZ")


def pull_raw(stream: BinaryIO, input_root: Path, sync_dir: Path, lock_root: Path | None = None,
             allowed: set[str] | None = None, now: datetime | None = None) -> list[tuple[str, int, int]]:
    """Merge pulled raw folders into the data root: (name, copied, unchanged) each.
    Nothing is merged unless the whole transfer arrived; replaced local files are
    kept under `sync_dir/replaced/<time>/raw/`."""
    keep = Path(sync_dir) / "replaced" / _stamp(now or datetime.now(timezone.utc)) / "raw"
    staging = _staging(sync_dir, "pull-raw-")
    try:
        names = unpack(stream, staging, allowed)
        results = []
        for name in names:
            if lock_root is None:
                copied, unchanged = merge_tree(staging / name, Path(input_root) / name, keep / name)
            else:
                with output_write_lock(lock_root):
                    copied, unchanged = merge_tree(staging / name, Path(input_root) / name, keep / name)
            results.append((name, copied, unchanged))
        return results
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def pull_output(stream: BinaryIO, output_root: Path, sync_dir: Path, now: datetime,
                allowed: set[str] | None = None) -> list[str]:
    """Replace local results with the volume's and record the sync snapshot of
    the volume's manifests. Local results that are replaced are moved to
    `sync_dir/replaced/<time>/<name>`, never deleted."""
    output_root, sync_dir = Path(output_root), Path(sync_dir)
    staging = _staging(sync_dir, "pull-output-")
    try:
        names = unpack(stream, staging, allowed)
        stamp = _stamp(now)
        for name in names:
            hashes = manifest_hashes(staging, name)
            with output_write_lock(output_root):
                current = output_root / name
                if current.exists() or current.is_symlink():
                    aside = sync_dir / "replaced" / stamp / name
                    suffix = 1
                    while aside.exists():
                        suffix += 1
                        aside = sync_dir / "replaced" / f"{stamp}_{suffix}" / name
                    aside.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(current), str(aside))
                output_root.mkdir(parents=True, exist_ok=True)
                shutil.move(str(staging / name), str(current))
            write_snapshot(sync_dir, name, hashes, now)
        return names
    finally:
        shutil.rmtree(staging, ignore_errors=True)


# --- results checks and apply ------------------------------------------------

def _check_crop_path(crop_path: str | None, prefix: str) -> None:
    if crop_path is None:
        return
    path = PurePosixPath(crop_path)
    if path.is_absolute() or "\\" in crop_path:
        raise SyncError(
            f"crop path {crop_path!r} is absolute; crop paths must be relative (output/<object>/...). "
            "Re-run the analysis from the folder that contains output/, using the relative path 'output'."
        )
    if not crop_path.startswith(prefix) or ".." in path.parts:
        raise SyncError(f"crop path {crop_path!r} is outside {prefix!r}")


def _check_results(results_root: Path, name: str, crop_root_name: str) -> None:
    manifests = sorted((Path(results_root) / name).glob("*/manifest.json"))
    if not manifests:
        raise SyncError(f"{name} has no results to push")
    prefix = f"{crop_root_name}/{name}/"
    for manifest in manifests:
        try:
            records = read_manifest_json(manifest)
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError, OSError) as exc:
            raise SyncError(f"{manifest.parent.name}/manifest.json of {name} is unreadable: {exc}") from exc
        if not records:
            raise SyncError(f"{manifest.parent.name}/manifest.json of {name} has no records")
        for record in records:
            _check_crop_path(record.output_crop_path, prefix)


def check_local_results(output_root: Path, name: str) -> None:
    """Raise SyncError unless `name`'s local results can be pushed as they are."""
    _check_results(output_root, _require_name(name), Path(output_root).name)


def _hand_over(tree: Path, owner_of: Path) -> None:
    """Run as root over SSH, files would land owned by root; the app runs as the
    owner of the output folder, so it must own them (UP-FR37 step 3)."""
    if os.geteuid() != 0:
        return
    owner = owner_of.stat()
    os.chown(tree, owner.st_uid, owner.st_gid, follow_symlinks=False)
    for dirpath, dirnames, filenames in os.walk(tree, followlinks=False):
        for entry in dirnames + filenames:
            os.chown(os.path.join(dirpath, entry), owner.st_uid, owner.st_gid, follow_symlinks=False)


def sync_root(output_root: Path) -> Path:
    """Apply's working folder: beside output/ (same volume, so renames are
    atomic), never inside it, where its folders would look like objects."""
    return Path(output_root).parent / ".sync-apply"


def _sweep_stale(folder: Path, now: float) -> None:
    if not folder.is_dir():
        return
    for entry in folder.iterdir():
        try:
            if now - entry.lstat().st_mtime > STALE_SECONDS:
                shutil.rmtree(entry) if entry.is_dir() and not entry.is_symlink() else entry.unlink()
        except OSError:
            pass


def _recover(output_root: Path, name: str) -> None:
    """Results set aside by an apply interrupted between its two renames go
    back in place; a leftover copy after a completed swap is removed."""
    aside = sync_root(output_root) / "old" / quote(name, safe="")
    if not (aside.exists() or aside.is_symlink()):
        return
    target = output_root / name
    if target.exists() or target.is_symlink():
        aside.unlink() if aside.is_symlink() else shutil.rmtree(aside)
    else:
        os.rename(aside, target)


def apply_object(
    output_root: Path, name: str, snapshot_manifests: dict[str, str], stream: BinaryIO,
    lock_timeout: float = LOCK_WAIT_SECONDS,
) -> ApplyOutcome:
    """Replace `output_root/<name>` with the pushed results, unless the volume's
    manifests changed since the pull. Nothing on the volume changes unless the
    outcome is APPLIED (apart from restoring results an interrupted apply set aside)."""
    output_root = Path(output_root)
    if not safe_object_name(name):
        return ApplyOutcome(REFUSED_INVALID, f"not a usable object name: {name!r}")
    output_root.mkdir(parents=True, exist_ok=True)
    work = sync_root(output_root)
    _sweep_stale(work / "incoming", datetime.now(timezone.utc).timestamp())
    staging = work / "incoming" / uuid.uuid4().hex
    try:
        try:
            unpack(stream, staging, {name})
            _check_results(staging, name, output_root.name)
        except SyncError as exc:
            return ApplyOutcome(REFUSED_INVALID, f"{name}: {exc}")
        pushed = manifest_hashes(staging, name)
        try:
            with output_write_lock(output_root, lock_timeout):
                _recover(output_root, name)
                current = manifest_hashes(output_root, name)
                if current == pushed:
                    return ApplyOutcome(APPLIED, f"{name}: already up to date (an earlier push took effect)")
                if current != dict(snapshot_manifests):
                    return ApplyOutcome(
                        REFUSED_CHANGED,
                        f"{name}: its results on the volume changed since the pull (for example a manual "
                        "anchor). Pull again, re-run it locally, then push.",
                    )
                _hand_over(staging / name, output_root)
                target = output_root / name
                aside = work / "old" / quote(name, safe="")
                aside.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() or target.is_symlink():
                    os.rename(target, aside)
                os.rename(staging / name, target)
                if aside.is_symlink():
                    aside.unlink()
                elif aside.exists():
                    shutil.rmtree(aside)
        except LockTimeoutError:
            return ApplyOutcome(BUSY, f"{name}: another change is in progress on the volume; try again shortly")
        return ApplyOutcome(APPLIED, f"{name}: results applied")
    finally:
        shutil.rmtree(staging, ignore_errors=True)


# --- command line -------------------------------------------------------------

def _decode(value: str) -> str:
    try:
        return base64.b64decode(value, validate=True).decode("utf-8")
    except (binascii.Error, UnicodeDecodeError) as exc:
        raise SyncError("bad base64 argument") from exc


def _encode(value: str) -> str:
    return base64.b64encode(value.encode("utf-8")).decode("ascii")


def _plan_pull(text: str) -> list[str]:
    """`<state>\\t<name>` for each object to pull, from the `status` answer:
    the JSON after the sentinel line (anything flyctl prints before it is ignored)."""
    marker = f"{STATUS_SENTINEL}\n"
    start = text.rfind(marker)
    if start < 0:
        raise SyncError("no object list in the volume's answer")
    lines = []
    for row in json.loads(text[start + len(marker):]):
        if not isinstance(row, dict):
            continue
        name, state = row.get("name"), row.get("state")
        if state not in PULL_STATES:
            continue
        if not safe_object_name(name):
            print(f"skipping object with an unusable name: {name!r}", file=sys.stderr)
            continue
        lines.append(f"{state}\t{name}")
    return lines


def _plan_push(sync_dir: Path, output_root: Path) -> list[str]:
    """`push\\t<name>\\t<snapshot b64>` or `skip\\t<name>` per pulled object."""
    lines = []
    for path in sorted((Path(sync_dir) / "snapshots").glob("*.json")):
        try:
            snap = json.loads(path.read_text())
            name, manifests = snap["object"], snap["manifests"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"ignoring unreadable snapshot {path.name}: {exc}", file=sys.stderr)
            continue
        if not safe_object_name(name):
            continue
        if has_results(output_root, name):
            lines.append(f"push\t{name}\t{_encode(json.dumps(manifests))}")
        else:
            lines.append(f"skip\t{name}")
    return lines


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Round trip between the Fly volume and the owner's machine")
    parser.add_argument("--data-dir", type=Path, help="volume side: the folder holding output/ and the images")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="volume: object states as JSON")
    for command in ("pack-raw", "pack-output"):
        sub.add_parser(command, help="volume: tar one object to stdout").add_argument("--name-b64", required=True)
    apply = sub.add_parser("apply", help="volume: apply pushed results read from stdin")
    apply.add_argument("--name-b64", required=True)
    apply.add_argument("--snapshot-b64", required=True)
    sub.add_parser("plan-pull", help="local: objects to pull, from status JSON on stdin")
    sub.add_parser("pack-part", help="volume: tar reviews/ or output/ to stdout").add_argument(
        "--part", choices=PARTS, required=True)
    part = sub.add_parser("unpack-part", help="local (backup): extract reviews/ or output/ from stdin")
    part.add_argument("--dest", type=Path, required=True)
    part.add_argument("--part", choices=PARTS, required=True)
    raw = sub.add_parser("unpack-raw", help="local: merge one pulled raw folder from stdin")
    raw.add_argument("--dest", type=Path, required=True)
    raw.add_argument("--sync-dir", type=Path, required=True)
    raw.add_argument("--name-b64", required=True)
    raw.add_argument("--lock-root", type=Path)
    out = sub.add_parser("unpack-output", help="local: replace one object's results from stdin, record the snapshot")
    out.add_argument("--dest", type=Path, required=True)
    out.add_argument("--sync-dir", type=Path, required=True)
    out.add_argument("--name-b64", required=True)
    empty = sub.add_parser("record-empty", help="local: snapshot for an object pulled before analysis")
    empty.add_argument("--sync-dir", type=Path, required=True)
    empty.add_argument("--name-b64", required=True)
    plan = sub.add_parser("plan-push", help="local: pulled objects and whether they can be pushed")
    plan.add_argument("--sync-dir", type=Path, required=True)
    plan.add_argument("--output-root", type=Path, required=True)
    for command in ("check-local", "pack-local"):
        local = sub.add_parser(command, help="local: check / tar one object's results")
        local.add_argument("--output-root", type=Path, required=True)
        local.add_argument("--name-b64", required=True)
    done = sub.add_parser("done-push", help="local: forget the snapshot of a pushed object")
    done.add_argument("--sync-dir", type=Path, required=True)
    done.add_argument("--name-b64", required=True)
    return parser


def _volume(args) -> Path:
    if args.data_dir is None:
        raise SyncError(f"{args.command} needs --data-dir")
    return args.data_dir


def _run(args) -> int:
    now = datetime.now(timezone.utc)
    command = args.command
    if command == "status":
        data = _volume(args)
        print(STATUS_SENTINEL)
        print(json.dumps(object_rows(data / "output", data / IMAGES_DIR), indent=2))
    elif command in ("pack-raw", "pack-output"):
        data = _volume(args)
        root = data / (IMAGES_DIR if command == "pack-raw" else "output")
        pack(root, [_decode(args.name_b64)], sys.stdout.buffer)
    elif command == "pack-part":
        pack(_volume(args), [args.part], sys.stdout.buffer)
    elif command == "unpack-part":
        unpack(sys.stdin.buffer, args.dest, {args.part})
    elif command == "apply":
        name = _decode(args.name_b64)
        snapshot = json.loads(_decode(args.snapshot_b64))
        outcome = apply_object(_volume(args) / "output", name, snapshot, sys.stdin.buffer)
        print(f"RESULT {outcome.result}: {outcome.message}")
        return _EXIT_CODES.get(outcome.result, 2)
    elif command == "plan-pull":
        for line in _plan_pull(sys.stdin.read()):
            print(line)
    elif command == "unpack-raw":
        allowed = {_require_name(_decode(args.name_b64))}
        for name, copied, unchanged in pull_raw(sys.stdin.buffer, args.dest, args.sync_dir, args.lock_root, allowed):
            print(f"{name}: {copied} new or changed file(s), {unchanged} unchanged")
    elif command == "unpack-output":
        allowed = {_require_name(_decode(args.name_b64))}
        for name in pull_output(sys.stdin.buffer, args.dest, args.sync_dir, now, allowed):
            print(f"{name}: results pulled, snapshot recorded")
    elif command == "record-empty":
        record_empty_snapshot(args.sync_dir, _decode(args.name_b64), now)
    elif command == "plan-push":
        for line in _plan_push(args.sync_dir, args.output_root):
            print(line)
    elif command == "check-local":
        check_local_results(args.output_root, _decode(args.name_b64))
    elif command == "pack-local":
        name = _decode(args.name_b64)
        check_local_results(args.output_root, name)
        pack(args.output_root, [name], sys.stdout.buffer)
    elif command == "done-push":
        snapshot_path(args.sync_dir, _require_name(_decode(args.name_b64))).unlink(missing_ok=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return _run(args)
    except SyncError as exc:
        print(str(exc), file=sys.stderr)
        return 2 if args.command == "apply" else 1
    except (OSError, ValueError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
