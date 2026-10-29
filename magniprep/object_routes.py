"""Data behind the object page's routes (upload_features_PRD §6.1, §8):
GET /api/object (the listing) and GET /images/raw (one raw image), plus the
state tags the Browse list shows (UP-FR5).

Kept free of HTTP so it is testable on its own; review_app.py only wires these
to requests. A raw image is served only if it is one of the object's own
discovered images -- the client names a path, but the server never opens a
path it did not list itself.
"""
import os
from collections import defaultdict
from pathlib import Path

from magniprep.discovery import SUPPORTED_MAGNIFICATIONS
from magniprep.folder_browser import inspect_folder
from magniprep.image_header import read_dimensions
from magniprep.object_names import level_folder_name
from magniprep.object_state import ObjectImage, ObjectNotFoundError, list_image_paths, object_status
from magniprep.upload_audit import AuditEntry, latest_uploads

# /api/browse looks up each object's state (manifests + discovery, ~10 ms each);
# past this many object folders in one listing the tags are skipped, not the listing.
MAX_STATE_ANNOTATED_ENTRIES = 100
_LEVEL_FOLDERS = frozenset(level_folder_name(m).casefold() for m in SUPPORTED_MAGNIFICATIONS)


def _confined(root: Path, path: Path) -> Path | None:
    resolved = path.resolve()
    return resolved if resolved.is_relative_to(root) else None


def _image_dict(image: ObjectImage, input_root: Path, upload: AuditEntry | None) -> dict:
    source = _confined(input_root.resolve(), input_root / image.path)
    try:
        width, height = read_dimensions(source) if source else (None, None)
    except ValueError:  # unreadable, or a header claiming an absurd size: list it, never decode it
        width = height = None
    return {
        "path": image.path,
        "name": Path(image.path).name,
        "role": image.role,
        "excluded": image.excluded,
        "locked": image.locked,
        "is_new": image.is_new,
        "size_bytes": image.size_bytes,
        "width": width,
        "height": height,
        "uploaded_by": upload.actor if upload else None,
        "uploaded_at": upload.at if upload else None,
    }


def object_view(input_root: Path, output_root: Path, name: str, audit_path: Path) -> dict:
    """Everything the object page shows. Raises ObjectNotFoundError."""
    input_root = Path(input_root)
    status = object_status(input_root, output_root, name)
    uploads = latest_uploads(audit_path)
    by_level: dict[int, list[dict]] = defaultdict(list)
    for image in status.images:
        by_level[image.magnification].append(_image_dict(image, input_root, uploads.get(image.path)))
    return {
        "name": status.name,
        "state": status.state,
        "first_problem": status.first_problem,
        "new_count": status.new_count,
        "levels": [{"magnification": mag, "images": by_level[mag]} for mag in sorted(by_level)],
        "report": inspect_folder(input_root, name),
    }


def raw_image_path(input_root: Path, output_root: Path, name: str, path: str) -> Path | None:
    """The file to serve for (object, path), or None unless `path` is one of the
    object's own listed images AND resolves inside that object's own folder --
    so a symlink inside one object can never serve another object's (or any
    other) file. `input_root` is the data root, or, locally, the parent of an
    object chosen from elsewhere on disk."""
    try:
        listed = list_image_paths(input_root, name)
    except ObjectNotFoundError:
        return None
    if path not in listed:
        return None
    object_dir = (Path(input_root) / name).resolve()
    resolved = _confined(object_dir, Path(input_root) / path)
    return resolved if resolved is not None and resolved.is_file() else None


def _object_in_progress(folder: Path, root: Path) -> bool:
    """A new object with no images yet: a folder directly under the data root
    (where objects are created and deleted) that is empty or holds only level
    folders. Any file leaves it to discovery, which recognises a real start (an
    overview), so a folder of documents never becomes a deletable object. Stops
    at the first entry that disqualifies it."""
    if folder.parent != root:
        return False
    try:
        with os.scandir(folder) as entries:
            return all(e.is_dir(follow_symlinks=False) and e.name.casefold() in _LEVEL_FOLDERS for e in entries)
    except OSError:
        return False


def _object_name(entry: dict, root: Path) -> str | None:
    target = Path(entry["path"]).resolve()
    if target == root or not target.is_relative_to(root):
        return None
    if not entry.get("looks_like_object") and not _object_in_progress(target, root):
        return None
    return target.relative_to(root).as_posix()


def _with_state(entry: dict, name: str, root: Path, output_root: Path) -> dict:
    try:
        return {**entry, "state": object_status(root, output_root, name).state}
    except (ValueError, OSError):
        return entry


def annotate_browse_states(
    listing: dict, input_root: Path, output_root: Path, max_state_entries: int = MAX_STATE_ANNOTATED_ENTRIES,
) -> dict:
    """A copy of a browse listing whose in-root object entries carry
    `object_name` (so they can be opened) and, for the first
    `max_state_entries` of them, `state` (UP-FR5). Entries outside the data
    root are left as they are."""
    root = Path(input_root).resolve()
    entries, stated = [], 0
    for entry in listing.get("entries", []):
        name = _object_name(entry, root)
        if name is None:
            entries.append(dict(entry))
            continue
        annotated = {**entry, "object_name": name}
        if stated < max_state_entries:
            annotated, stated = _with_state(annotated, name, root, Path(output_root)), stated + 1
        entries.append(annotated)
    return {**listing, "entries": entries}
