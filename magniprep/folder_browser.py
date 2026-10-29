"""Server-side folder browser and structure check (spec MAGNI-DOM-008, Unit S
and its follow-up: "Choose folder" is the same browsing experience as the
in-root browser, just not confined to it).

The landing screen of the review app lets the user pick which object folders
to analyse. A browser cannot give the server a real filesystem path, so the
server lists folders itself. Two pairs of functions cover the two cases:
`resolve_under`/`inspect_folder` stay confined to the configured data root
(every path is resolved and must stay inside it -- absolute paths, `..` and
symlinks pointing out are refused); `browse_any`/`inspect_absolute_folder`
are deliberately unconfined (a path may be anywhere on disk), safe only
because review_app.py's Host/Origin guard already restricts who can reach
them to the operator's own browser on the operator's own machine -- see that
module's "Security posture" docstring for the full reasoning.

`inspect_folder`/`inspect_absolute_folder` explain whether a folder fits the
layout the pipeline understands (one lowest-magnification image, then
folders/files for higher magnifications), and return an annotated tree so
the UI can show the user exactly which entries were understood and which
were ignored.
"""
from pathlib import Path

from magniprep.image_header import read_dimensions
from magniprep.discovery import (
    EXCLUSION_MARKER,
    SUPPORTED_EXTENSIONS,
    Sample,
    discover_sample,
    find_magnification_token,
    find_sample,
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
    try:
        target = (root_real / rel).resolve()
    except (RuntimeError, OSError) as exc:
        # Path.resolve() raises RuntimeError (not OSError) on a symlink
        # loop -- a client-supplied path must come back as an ordinary
        # refusal, not an uncaught exception that kills the request.
        raise PathOutsideRootError(f"path could not be resolved: {rel!r}") from exc
    if target.is_symlink():
        # A fully resolved path is never a symlink; one that still is, is a loop
        # (Python 3.13+ returns it unresolved instead of raising).
        raise PathOutsideRootError(f"path could not be resolved: {rel!r}")
    if not target.is_relative_to(root_real):
        raise PathOutsideRootError(f"path is outside the data root: {rel!r}")
    return target


def _rel_posix(root: Path, target: Path) -> str:
    rel = target.relative_to(Path(root).resolve()).as_posix()
    return "" if rel == "." else rel


def _looks_like_object(root: Path, folder: Path) -> bool:
    try:
        return discover_sample(root, folder) is not None
    except OSError:
        return False


def _fs_breadcrumbs(folder: Path) -> list[dict]:
    parts = folder.parts
    crumbs = []
    acc = Path(parts[0])
    crumbs.append({"name": parts[0], "path": str(acc)})
    for part in parts[1:]:
        acc = acc / part
        crumbs.append({"name": part, "path": str(acc)})
    return crumbs


def _browse_entry(
    input_root_real: Path, child_real: Path, processed: frozenset[str], known_external: dict[str, str] | None,
) -> dict:
    in_root = child_real.is_relative_to(input_root_real)
    name_key = child_real.relative_to(input_root_real).as_posix() if in_root else child_real.name
    look_root = input_root_real if in_root else child_real.parent
    # discover_sample refuses folder == root outright (a root is a container,
    # never a sample itself) -- child_real can equal input_root_real here
    # when Browse has stepped up above the data root and is listing its
    # parent, with the data root as one of that parent's own children.
    looks_like_object = child_real != input_root_real and _looks_like_object(look_root, child_real)
    return {
        "name": child_real.name,
        "path": str(child_real),
        "looks_like_object": looks_like_object,
        "processed": name_key in processed or bool(known_external and known_external.get(name_key) == str(child_real)),
        # The data root itself can never be chosen as an object (there is no
        # name for "the whole root") -- the UI uses this to skip offering an
        # "Add" action on it, instead of letting the user hit that dead end.
        "is_data_root": child_real == input_root_real,
    }


def browse_any(
    input_root: Path, path: str = "", processed: frozenset[str] = frozenset(),
    known_external: dict[str, str] | None = None, max_entries: int = MAX_BROWSE_ENTRIES,
) -> dict:
    """List the sub-folders of `path` (files are not listed) -- unlike
    `inspect_folder`'s confined `resolve_under`, `path` may be anywhere on
    disk, not just under `input_root`: 'Choose folder' (spec MAGNI-DOM-008
    follow-up) is meant to be the same browsing experience as the in-root
    browser, just not confined to it. An empty `path` defaults to
    `input_root` itself, so the initial view is unchanged; the caller
    navigates outward via `parent` and inward via an entry's `path` exactly
    the same way either side of the boundary.
    """
    if "\x00" in path:
        raise ValueError(f"path is not allowed: {path!r}")
    input_root_real = Path(input_root).resolve()
    if not path:
        folder = input_root_real
    else:
        candidate = Path(path)
        if not candidate.is_absolute():
            raise ValueError(f"not an absolute path: {path!r}")
        try:
            folder = candidate.resolve()
        except (RuntimeError, OSError) as exc:
            # Path.resolve() raises RuntimeError (not OSError) on a symlink
            # loop -- `path` is client-supplied and may point anywhere on
            # disk now, so this must come back as an ordinary ValueError.
            raise ValueError(f"path could not be resolved: {path!r}") from exc
    if not folder.is_dir():
        raise ValueError(f"not a folder: {path!r}")
    try:
        children = [c for c in folder.iterdir() if c.is_dir() and not c.name.startswith(".")]
    except OSError:
        children = []
    children.sort(key=lambda p: p.name.casefold())
    entries = [_browse_entry(input_root_real, c.resolve(), processed, known_external) for c in children[:max_entries]]
    return {
        "path": str(folder),
        "is_data_root": folder == input_root_real,
        "parent": None if folder.parent == folder else str(folder.parent),
        "breadcrumbs": _fs_breadcrumbs(folder),
        "entries": entries,
        "truncated": len(children) > max_entries,
    }


def confine(root: Path, raw: str) -> Path:
    """Resolve `raw` -- an absolute path or one relative to `root` -- to a real
    path that is `root` or inside it. Symlinks are followed first, so one that
    leads out of the root is refused like any other path outside it."""
    if "\x00" in raw:
        raise PathOutsideRootError(f"path is not allowed: {raw!r}")
    root_real = Path(root).resolve()
    candidate = Path(raw)
    try:
        target = candidate.resolve() if candidate.is_absolute() else (root_real / candidate).resolve()
    except (RuntimeError, OSError) as exc:
        raise PathOutsideRootError(f"path could not be resolved: {raw!r}") from exc
    if target.is_symlink():  # an unresolved loop, see resolve_under
        raise PathOutsideRootError(f"path could not be resolved: {raw!r}")
    if not target.is_relative_to(root_real):
        raise PathOutsideRootError(f"path is outside the data root: {raw!r}")
    return target


def relative_object_name(root: Path, raw: str) -> str:
    """The root-relative name of the object folder `raw` points at (the form
    `inspect_folder` and the manifests use). Refuses the root itself."""
    name = _rel_posix(root, confine(root, raw))
    if not name:
        raise ValueError("this is the data root itself, not a single object")
    return name


def _inside_root_crumbs(root_real: Path, folder: Path) -> list[dict]:
    """Breadcrumbs strictly below the root: the root is where a visitor starts, not a step."""
    crumbs, acc = [], root_real
    for part in folder.relative_to(root_real).parts:
        acc = acc / part
        crumbs.append({"name": part, "path": str(acc)})
    return crumbs


def browse_within(
    input_root: Path, path: str = "", processed: frozenset[str] = frozenset(), max_entries: int = MAX_BROWSE_ENTRIES,
) -> dict:
    """`browse_any`, confined to `input_root`: a path outside it is refused,
    sub-folders that are symlinks leading out are not listed, and there is no
    way to step above the root (`parent` is None there, no breadcrumb for it)."""
    root_real = Path(input_root).resolve()
    folder = confine(root_real, path)
    if not folder.is_dir():
        raise ValueError(f"not a folder: {path!r}")
    try:
        children = [c for c in folder.iterdir() if c.is_dir() and not c.name.startswith(".")]
    except OSError:
        children = []
    inside = []
    for child in children:
        try:
            real = child.resolve()
        except (RuntimeError, OSError):
            continue
        if real.is_relative_to(root_real):
            inside.append(real)
    inside.sort(key=lambda p: p.name.casefold())
    return {
        "path": str(folder),
        "is_data_root": folder == root_real,
        "parent": None if folder == root_real else str(folder.parent),
        "breadcrumbs": _inside_root_crumbs(root_real, folder),
        "entries": [_browse_entry(root_real, c, processed, None) for c in inside[:max_entries]],
        "truncated": len(inside) > max_entries,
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


def _resolution_problems(root: Path, sample: Sample | None) -> list[dict]:
    """UP-FR16: chaining and crop sizes assume every level shares one sensor
    resolution, so different sizes would yield silently wrong crops. Header-only
    reads; excluded and unreadable images are ignored."""
    if sample is None:
        return []
    sizes: dict[tuple[int, int], str] = {}
    for level in sample.levels:
        for image in level.images:
            try:
                sizes.setdefault(read_dimensions(Path(root) / image.relative_path), Path(image.relative_path).name)
            except ValueError:
                continue
    if len(sizes) <= 1:
        return []
    described = ", ".join(f"{w}x{h} ({name})" for (w, h), name in sorted(sizes.items()))
    return [_problem(
        "mixed_resolution", "error",
        f"Images have different resolutions: {described}. Every magnification must be captured at the same size.",
    )]


def _build_report(root: Path, folder: Path, name: str, processed: frozenset[str]) -> dict:
    try:
        sample = discover_sample(root, folder)
    except OSError:  # unreadable folder: report it as having no usable levels
        sample = None
    levels = _level_summaries(sample)
    problems = _problems(levels) + _resolution_problems(root, sample)
    return {
        "name": name,
        "path": name,
        "ok": not any(p["severity"] == "error" for p in problems),
        "levels": levels,
        "problems": problems,
        "tree": _tree(root, folder, levels),
        "already_processed": name in processed,
    }


def inspect_folder(root: Path, rel: str, processed: frozenset[str] = frozenset()) -> dict:
    """Check whether `rel` (relative to the data root) fits the expected
    object layout, and explain."""
    folder = resolve_under(root, rel)
    if not folder.is_dir():
        raise ValueError(f"not a folder: {rel!r}")
    name = _rel_posix(root, folder)
    if not name:
        raise ValueError("this is the data root itself, not a single object to analyse -- open it in Browse to see (and choose) the folders inside it")
    return _build_report(Path(root).resolve(), folder, name, processed)


def inspect_absolute_folder(
    input_root: Path, absolute_path: Path,
    processed: frozenset[str] = frozenset(), known_external: dict[str, str] | None = None,
) -> dict:
    """Check whether `absolute_path` (as returned by the native folder
    picker -- may be anywhere on disk, not just under `input_root`) fits the
    expected object layout, and explain.

    A folder under `input_root` is reported exactly as `inspect_folder`
    would (`external`: False). A folder elsewhere is named by its own
    basename and reported as `external`: True with its `absolute_path`; if
    that name is already registered (`known_external`) to a DIFFERENT
    folder, the report is not ok and explains the name clash rather than
    silently colliding two objects' output directories.
    """
    if not Path(absolute_path).is_absolute():
        raise ValueError(f"not an absolute path: {absolute_path!r}")
    try:
        folder = Path(absolute_path).resolve()
    except (RuntimeError, OSError) as exc:
        raise ValueError(f"path could not be resolved: {absolute_path!r}") from exc
    if not folder.is_dir():
        raise ValueError(f"not a folder: {absolute_path!r}")
    input_root_real = Path(input_root).resolve()
    if folder.is_relative_to(input_root_real):
        if folder == input_root_real:
            raise ValueError("this is the data root itself, not a single object to analyse -- open it in Browse to see (and choose) the folders inside it")
        name = folder.relative_to(input_root_real).as_posix()
        report = _build_report(input_root_real, folder, name, processed)
        report["external"] = False
        return report

    name = folder.name
    if not name:
        # e.g. the filesystem root "/" itself, or "/foo/.." -- resolve()
        # already collapsed ".." so this can really only be "/".
        raise ValueError(f"not a folder that can be named: {absolute_path!r}")
    report = _build_report(folder.parent, folder, name, processed)
    report["external"] = True
    report["absolute_path"] = str(folder)
    conflict = (known_external or {}).get(name)
    if conflict is not None and Path(conflict).resolve() != folder:
        report["ok"] = False
        # The other folder's own path is not echoed here: it was supplied by
        # an earlier, unrelated request, not by whoever is asking now.
        report["problems"] = report["problems"] + [_problem(
            "name_conflict", "error",
            f"Another chosen object is already named '{name}', from a different folder. "
            "Rename or move one of the folders, or remove the other selection.",
        )]
    elif find_sample(input_root_real, name) is not None:
        # A same-named object already exists directly under the data root.
        # resolve_sample/sample_root both look there FIRST, so treating this
        # as ok would silently analyse/review the wrong folder under this
        # name -- refuse instead of guessing which one the operator meant.
        report["ok"] = False
        report["problems"] = report["problems"] + [_problem(
            "name_conflict", "error",
            f"'{name}' already exists directly under the data root ({input_root_real / name}), and would be "
            "used instead of this folder. Rename this folder, or choose the one already under the data root.",
        )]
    return report
