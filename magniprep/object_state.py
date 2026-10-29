"""Derived object state and the locked-image rule (spec MAGNI-DOM-009,
upload_features_PRD §5.1, §5.2, UP-FR8).

State is computed from the file system plus output/ on every call -- there is
no state file to drift:

- incomplete         structure check reports an error, no results yet
- awaiting_analysis  structure OK, no manifest.json under output/<object>/
- analysed           results exist and every image is referenced by them
- new_images         results exist and N images are not referenced (yet)

An image is LOCKED when any manifest record of its object refers to it, in
low_image, high_image or chain_intermediate_images, whatever the record's
status (level-scoped excluded_input/error records included). Locked images
must never be deleted, renamed or have their exclusion changed: manifests,
review decisions, labels and dataset exports all reference them by path.
If any manifest of the object cannot be read, every image is treated as
locked -- the fail-safe direction.
"""
from dataclasses import dataclass
from pathlib import Path

from magniprep.discovery import find_sample
from magniprep.folder_browser import PathOutsideRootError, confine, inspect_folder
from magniprep.manifest import read_manifest_json

INCOMPLETE = "incomplete"
AWAITING_ANALYSIS = "awaiting_analysis"
ANALYSED = "analysed"
NEW_IMAGES = "new_images"
TRASHED = "trashed"
LIFECYCLE_STATES = (INCOMPLETE, AWAITING_ANALYSIS, ANALYSED, NEW_IMAGES, TRASHED)

# ObjectLifecycle (spec MAGNI-DOM-009). Only objects without results may be
# trashed; results can never disappear from an analysed object.
LIFECYCLE_TRANSITIONS = frozenset({
    (INCOMPLETE, AWAITING_ANALYSIS), (INCOMPLETE, TRASHED),
    (AWAITING_ANALYSIS, INCOMPLETE), (AWAITING_ANALYSIS, ANALYSED), (AWAITING_ANALYSIS, TRASHED),
    (ANALYSED, NEW_IMAGES), (NEW_IMAGES, ANALYSED),
})

ROLE_OVERVIEW = "overview"
ROLE_IMAGE = "image"
_MANIFEST_GLOB = "*/manifest.json"
_UNREADABLE_PROBLEM = "analysis results could not be read; every image is treated as locked"
_PENDING_PROBLEM = (
    "an analysis output folder exists without results (an analysis is in progress or was interrupted); "
    "every image is treated as locked"
)


class ObjectNotFoundError(ValueError):
    """No object folder with this name exists under the data root."""


class ManifestUnreadableError(ValueError):
    """A manifest of the object exists but cannot be parsed."""


@dataclass(frozen=True)
class ObjectImage:
    path: str  # relative to the data root, like manifest paths ("<object>/10x images/a.bmp")
    magnification: int
    role: str
    excluded: bool
    locked: bool
    is_new: bool
    size_bytes: int


@dataclass(frozen=True)
class ObjectStatus:
    name: str
    state: str
    images: tuple[ObjectImage, ...]
    new_count: int
    first_problem: str | None


def is_valid_transition(src: str, dst: str) -> bool:
    return (src, dst) in LIFECYCLE_TRANSITIONS


def can_trash_object(state: str) -> bool:
    return is_valid_transition(state, TRASHED)


def output_exists(output_root: Path, name: str) -> bool:
    """True when output/<name>/ exists at all, manifests or not (UP-FR8)."""
    return (Path(output_root) / name).exists()


def has_results(output_root: Path, name: str) -> bool:
    folder = Path(output_root) / name
    return folder.is_dir() and any(folder.glob(_MANIFEST_GLOB))


def object_references(output_root: Path, name: str) -> frozenset[str]:
    """Every data-root-relative image path any manifest of `name` refers to.
    Raises ManifestUnreadableError if a manifest cannot be parsed."""
    folder = Path(output_root) / name
    if not folder.is_dir():
        return frozenset()
    refs: set[str] = set()
    for manifest_path in sorted(folder.glob(_MANIFEST_GLOB)):
        try:
            records = read_manifest_json(manifest_path)
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError, OSError) as exc:
            raise ManifestUnreadableError(f"{manifest_path}: {exc}") from exc
        if not records:
            # The pipeline never writes an empty manifest; `[]` or `{}` is damage, not "nothing referenced".
            raise ManifestUnreadableError(f"{manifest_path}: no records")
        for record in records:
            refs.update(p for p in (record.low_image, record.high_image) if p)
            refs.update(record.chain_intermediate_images)
    return frozenset(refs)


def _discovered_paths(input_root: Path, name: str) -> list[tuple[str, int, bool]]:
    """(data-root-relative path, magnification, excluded) for every image."""
    sample = find_sample(input_root, name)
    if sample is None:
        return []
    found = [(img.relative_path, img.magnification, False) for level in sample.levels for img in level.images]
    found += [(ex.relative_path, ex.magnification, True) for ex in sample.excluded]
    return found


def _role(path: str, magnification: int, lowest: int, name: str) -> str:
    inside = path[len(name) + 1:]
    return ROLE_OVERVIEW if magnification == lowest and "/" not in inside else ROLE_IMAGE


def _first_error(report: dict) -> str | None:
    return next((p["message"] for p in report["problems"] if p["severity"] == "error"), None)


def _check_object_folder(input_root: Path, name: str) -> None:
    """`name` must be a folder strictly inside the data root (no "", ".", "..",
    absolute paths, NUL, or a symlink leading out). Hand-made objects need not
    match the upload naming rules, so this confines rather than validates."""
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ObjectNotFoundError(f"no object folder named {name!r}")
    try:
        folder = confine(input_root, name)
    except (PathOutsideRootError, ValueError) as exc:
        raise ObjectNotFoundError(f"no object folder named {name!r}") from exc
    if folder == Path(input_root).resolve() or not folder.is_dir():
        raise ObjectNotFoundError(f"no object folder named {name!r}")


def list_image_paths(input_root: Path, name: str) -> frozenset[str]:
    """Data-root-relative paths of the object's images (excluded ones included),
    with the same confinement as object_status but without reading manifests --
    cheap enough to run on every raw-image request."""
    _check_object_folder(Path(input_root), name)
    return frozenset(path for path, _, _ in _discovered_paths(Path(input_root), name))


def _lock_state(output_root: Path, name: str, analysed: bool) -> tuple[frozenset[str], str | None]:
    """(referenced paths, problem) -- a problem means every image is locked."""
    if not analysed:
        pending = output_exists(output_root, name)
        return frozenset(), (_PENDING_PROBLEM if pending else None)
    try:
        return object_references(output_root, name), None
    except ManifestUnreadableError:
        return frozenset(), _UNREADABLE_PROBLEM


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:  # vanished between discovery and now
        return 0


def object_status(input_root: Path, output_root: Path, name: str) -> ObjectStatus:
    input_root, output_root = Path(input_root), Path(output_root)
    _check_object_folder(input_root, name)
    report = inspect_folder(input_root, name)
    analysed = has_results(output_root, name)
    refs, lock_problem = _lock_state(output_root, name, analysed)
    lock_all = lock_problem is not None

    discovered = _discovered_paths(input_root, name)
    lowest = min((mag for _, mag, _ in discovered), default=0)
    images = tuple(
        ObjectImage(
            path=path, magnification=mag, role=_role(path, mag, lowest, name), excluded=excluded,
            locked=lock_all or path in refs,
            # Lowest-level images have nothing lower to pair with, so analysis can
            # never reference an extra one: it must not count as awaiting analysis.
            is_new=analysed and not lock_all and path not in refs and mag > lowest,
            size_bytes=_size(input_root / path),
        )
        for path, mag, excluded in sorted(discovered, key=lambda item: (item[1], item[0]))
    )
    new_count = sum(1 for image in images if image.is_new)
    if analysed:
        state = NEW_IMAGES if new_count else ANALYSED
    else:
        state = AWAITING_ANALYSIS if report["ok"] else INCOMPLETE
    problem = lock_problem or _first_error(report)
    return ObjectStatus(name=name, state=state, images=images, new_count=new_count, first_problem=problem)
