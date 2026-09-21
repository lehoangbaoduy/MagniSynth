"""Server-side folder browser and structure check (spec MAGNI-DOM-008, Unit S).

The landing screen of the review app lets the user pick which object folders
to analyse. A browser cannot give the server a real filesystem path, so the
server lists folders itself -- but ONLY under the configured data root: every
path arriving from a client is resolved and must stay inside that root
(absolute paths, `..` and symlinks pointing out are refused).

`inspect_folder` explains whether a folder fits the layout the pipeline
understands (one lowest-magnification image, then folders/files for higher
magnifications), and returns an annotated tree so the UI can show the user
exactly which entries were understood and which were ignored.
"""
from pathlib import Path

from magniprep.discovery import (
    EXCLUSION_MARKER,
    SUPPORTED_EXTENSIONS,
    Sample,
    discover_sample,
    find_magnification_token,
)

MAX_BROWSE_ENTRIES = 500
ROOT_TREE_LIMIT = 30
FOLDER_TREE_LIMIT = 6

_NOT_RECOGNIZED = "Not recognized: no magnification (5x/10x/20x/40x) in the name"


class PathOutsideRootError(ValueError):
    """A client-supplied path resolved to somewhere outside the data root."""


def resolve_under(root: Path, rel: str) -> Path:
    """Resolve `rel` (a client-supplied, root-relative path) to a real path
    that is guaranteed to be `root` or inside it."""
    if "\x00" in rel or rel.startswith(("/", "\\")):
        raise PathOutsideRootError(f"path is not allowed: {rel!r}")
    root_real = Path(root).resolve()
    target = (root_real / rel).resolve()
    if not target.is_relative_to(root_real):
        raise PathOutsideRootError(f"path is outside the data root: {rel!r}")
    return target


def _rel_posix(root: Path, target: Path) -> str:
    rel = target.relative_to(Path(root).resolve()).as_posix()
    return "" if rel == "." else rel


def _visible_subdirs(root_real: Path, folder: Path) -> list[Path]:
    dirs = []
    try:
        children = list(folder.iterdir())
    except OSError:
        return dirs
    for child in children:
        if child.name.startswith(".") or not child.is_dir():
            continue
        if not child.resolve().is_relative_to(root_real):
            continue  # symlink pointing out of the data root
        dirs.append(child)
    return sorted(dirs, key=lambda p: p.name.casefold())


def _looks_like_object(root: Path, folder: Path) -> bool:
    try:
        return discover_sample(root, folder) is not None
    except OSError:
        return False


def browse_folder(
    root: Path, rel: str = "", processed: frozenset[str] = frozenset(), max_entries: int = MAX_BROWSE_ENTRIES
) -> dict:
    """List the sub-folders of `rel` (files are not listed)."""
    root_real = Path(root).resolve()
    folder = resolve_under(root, rel)
    if not folder.is_dir():
        raise ValueError(f"not a folder: {rel!r}")
    path = _rel_posix(root, folder)
    parts = path.split("/") if path else []
    subdirs = _visible_subdirs(root_real, folder)
    entries = []
    for child in subdirs[:max_entries]:
        child_path = _rel_posix(root, child)
        entries.append({
            "name": child.name,
            "path": child_path,
            "looks_like_object": _looks_like_object(root_real, child),
            "processed": child_path in processed,
        })
    return {
        "path": path,
        "parent": None if not parts else "/".join(parts[:-1]),
        "breadcrumbs": [{"name": part, "path": "/".join(parts[: i + 1])} for i, part in enumerate(parts)],
        "entries": entries,
        "truncated": len(subdirs) > max_entries,
    }


def _problem(code: str, severity: str, message: str) -> dict:
    return {"code": code, "severity": severity, "message": message}


def _level_summaries(sample: Sample | None) -> list[dict]:
    if sample is None or not sample.levels:
        return []
    lowest = min(level.magnification for level in sample.levels)
    excluded_by_mag: dict[int, int] = {}
    for item in sample.excluded:
        excluded_by_mag[item.magnification] = excluded_by_mag.get(item.magnification, 0) + 1
    return [
        {
            "magnification": level.magnification,
            "role": "low_mag" if level.magnification == lowest else "high_mag",
            "source_kind": level.source_kind,
            "image_count": len(level.images),
            "excluded_count": excluded_by_mag.get(level.magnification, 0),
        }
        for level in sample.levels
    ]


def _problems(levels: list[dict]) -> list[dict]:
    if not levels:
        return [_problem(
            "no_levels", "error",
            "No magnification images found. Expected a lowest-magnification image (e.g. 5x.bmp) plus "
            "folders such as '10x images' or '20x images' holding the higher-magnification images.",
        )]
    problems = []
    if len(levels) == 1:
        problems.append(_problem(
            "single_level", "error",
            f"Only {levels[0]['magnification']}x was found. At least two magnifications are needed to pair images.",
        ))
    for level in levels:
        if level["image_count"] == 0:
            problems.append(_problem(
                "empty_level", "error",
                f"{level['magnification']}x has no usable images (every file is excluded with '!').",
            ))
    low = levels[0]
    if low["image_count"] > 1:
        problems.append(_problem(
            "low_level_multiple_images", "warning",
            f"{low['magnification']}x has {low['image_count']} images; the lowest magnification is expected "
            "to be a single overview image.",
        ))
    if low["source_kind"] != "root_file":
        problems.append(_problem(
            "low_mag_not_root_file", "warning",
            f"{low['magnification']}x is not a single file directly inside the folder (e.g. 5x.bmp).",
        ))
    for level in levels[1:]:
        if level["source_kind"] == "root_file":
            problems.append(_problem(
                "high_level_root_file", "warning",
                f"{level['magnification']}x is a file directly inside the folder; higher magnifications "
                f"are expected in their own folder (e.g. '{level['magnification']}x images').",
            ))
    excluded = sum(level["excluded_count"] for level in levels)
    if excluded:
        problems.append(_problem(
            "excluded_images", "info",
            f"{excluded} image(s) with '{EXCLUSION_MARKER}' in the name are excluded from processing.",
        ))
    return problems


def _list_children(root_real: Path, folder: Path) -> list[Path]:
    try:
        return sorted(
            (p for p in folder.iterdir() if "Zone.Identifier" not in p.name and not p.name.startswith(".")
             and p.resolve().is_relative_to(root_real)),
            key=lambda p: p.name.casefold(),
        )
    except OSError:
        return []


def _is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS


def _file_node(path: Path, magnification: int | None, role_by_mag: dict[int, str]) -> dict:
    if not _is_image_file(path) or magnification is None or magnification not in role_by_mag:
        note = _NOT_RECOGNIZED if magnification is None else "Not an image file"
        return {"name": path.name, "kind": "file", "role": "ignored", "note": note, "children": []}
    if EXCLUSION_MARKER in path.stem:
        return {"name": path.name, "kind": "file", "role": "excluded",
                "note": f"Excluded: '{EXCLUSION_MARKER}' marks a rejected capture", "children": []}
    return {"name": path.name, "kind": "file", "role": role_by_mag[magnification], "note": "", "children": []}


def _with_overflow(nodes: list[dict], limit: int) -> list[dict]:
    if len(nodes) <= limit:
        return nodes
    hidden = len(nodes) - limit
    return nodes[:limit] + [{"name": f"… {hidden} more", "kind": "more", "role": "ignored", "note": "", "children": []}]


def _dir_node(root_real: Path, folder: Path, magnification: int | None, role_by_mag: dict[int, str]) -> dict:
    if magnification is None:
        return {"name": folder.name, "kind": "dir", "role": "ignored", "note": _NOT_RECOGNIZED, "children": []}
    files = [_file_node(f, magnification, role_by_mag) for f in _list_children(root_real, folder) if f.is_file()]
    if magnification not in role_by_mag:
        return {"name": folder.name, "kind": "dir", "role": "ignored",
                "note": "No usable images inside", "children": _with_overflow(files, FOLDER_TREE_LIMIT)}
    return {"name": folder.name, "kind": "dir", "role": role_by_mag[magnification], "note": "",
            "children": _with_overflow(files, FOLDER_TREE_LIMIT)}


def _tree(root_real: Path, folder: Path, levels: list[dict]) -> list[dict]:
    role_by_mag = {level["magnification"]: level["role"] for level in levels}
    nodes = []
    for child in _list_children(root_real, folder):
        magnification = find_magnification_token(child.stem if child.is_file() else child.name)
        if child.is_dir():
            nodes.append(_dir_node(root_real, child, magnification, role_by_mag))
        else:
            nodes.append(_file_node(child, magnification, role_by_mag))
    return _with_overflow(nodes, ROOT_TREE_LIMIT)


def inspect_folder(root: Path, rel: str, processed: frozenset[str] = frozenset()) -> dict:
    """Check whether `rel` fits the expected object layout, and explain."""
    folder = resolve_under(root, rel)
    if not folder.is_dir():
        raise ValueError(f"not a folder: {rel!r}")
    name = _rel_posix(root, folder)
    if not name:
        raise ValueError("choose a folder inside the data root, not the data root itself")
    try:
        sample = discover_sample(Path(root).resolve(), folder)
    except OSError:  # unreadable folder: report it as having no usable levels
        sample = None
    levels = _level_summaries(sample)
    problems = _problems(levels)
    return {
        "name": name,
        "path": name,
        "ok": not any(p["severity"] == "error" for p in problems),
        "levels": levels,
        "problems": problems,
        "tree": _tree(Path(root).resolve(), folder, levels),
        "already_processed": name in processed,
    }
