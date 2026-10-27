"""Object and file naming rules for the upload feature (spec MAGNI-DOM-009,
upload_features_PRD UP-FR7, UP-FR11, UP-FR12, UP-FR14, UP-FR22).

Names are validated by an allow-list, never by stripping bad characters: a
name that needs changing is refused with a reason, so what the user typed is
exactly what lands on disk. The character set is plain ASCII so names survive
every file system and shell the data passes through (Fly volume, tar, Windows
copies) and can never carry markup into the review page.

`find_stem_collision` exists because cropper.crop_filename names crops by the
high-mag image's stem alone: two images in one folder with the same stem and
different extensions would silently overwrite each other's crop. A leading
"!" is part of the stem, so a rejected capture (`!10x_3.bmp`) never blocks its
retake (`10x_3.bmp`) -- that is the project's retake convention.
"""
import re
from collections.abc import Iterable
from pathlib import Path

from magniprep.discovery import EXCLUSION_MARKER, SUPPORTED_EXTENSIONS

DEFAULT_MAX_OBJECT_NAME = 80
DEFAULT_MAX_FILE_NAME = 120
ZONE_IDENTIFIER = "Zone.Identifier"

_OBJECT_CHARS = re.compile(r"[A-Za-z0-9 \-_.(),]+")
_FILE_CHARS = re.compile(r"[A-Za-z0-9 \-_.(),!]+")
# Windows device names: a file or folder named like this (with any extension)
# cannot be created on Windows, and data is pulled to Windows machines.
_WINDOWS_RESERVED = frozenset(
    {"CON", "PRN", "AUX", "NUL"} | {f"COM{i}" for i in range(1, 10)} | {f"LPT{i}" for i in range(1, 10)}
)


class InvalidNameError(ValueError):
    """A user-supplied object or file name breaks the naming rules."""


def _check_edges(name: str, kind: str) -> None:
    if name[0] in " ." or name[-1] in " .":
        raise InvalidNameError(f"{kind} name must not start or end with a space or a dot: {name!r}")
    if name.split(".", 1)[0].rstrip(" ").upper() in _WINDOWS_RESERVED:
        raise InvalidNameError(f"{kind} name {name!r} is reserved on Windows")


def validate_object_name(name: str, max_length: int = DEFAULT_MAX_OBJECT_NAME) -> str:
    if not isinstance(name, str) or not name:
        raise InvalidNameError("object name is required")
    if len(name) > max_length:
        raise InvalidNameError(f"object name is longer than {max_length} characters")
    if not _OBJECT_CHARS.fullmatch(name):
        raise InvalidNameError(
            "object name may only use letters, digits, spaces and - _ . ( ) ,"
        )
    _check_edges(name, "object")
    return name


def validate_file_name(name: str, max_length: int = DEFAULT_MAX_FILE_NAME) -> str:
    if not isinstance(name, str) or not name:
        raise InvalidNameError("file name is required")
    if "/" in name or "\\" in name or "\x00" in name:
        raise InvalidNameError(f"file name must be a bare name, not a path: {name!r}")
    if len(name) > max_length:
        raise InvalidNameError(f"file name is longer than {max_length} characters")
    if ZONE_IDENTIFIER in name:
        raise InvalidNameError("Windows Zone.Identifier files are not images")
    if not _FILE_CHARS.fullmatch(name):
        raise InvalidNameError("file name may only use letters, digits, spaces and - _ . ( ) , !")
    _check_edges(name, "file")
    path = Path(name)
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS or not path.stem:
        raise InvalidNameError(
            f"unsupported file type {path.suffix or '(none)'!r}; expected one of {sorted(SUPPORTED_EXTENSIONS)}"
        )
    return name


def case_insensitive_conflict(existing: Iterable[str], name: str) -> str | None:
    """The existing name equal to `name` ignoring case, if any."""
    wanted = name.casefold()
    return next((other for other in existing if other.casefold() == wanted), None)


def find_stem_collision(folder: Path, file_name: str) -> str | None:
    """The file in `folder` that `file_name` would clash with: same name or same
    stem (any extension), ignoring case. None when the folder is absent."""
    folder = Path(folder)
    if not folder.is_dir():
        return None
    wanted_name, wanted_stem = file_name.casefold(), Path(file_name).stem.casefold()
    for entry in sorted(folder.iterdir()):
        if not entry.is_file() or ZONE_IDENTIFIER in entry.name:
            continue
        if entry.name.casefold() == wanted_name or entry.stem.casefold() == wanted_stem:
            return entry.name
    return None


def level_folder_name(magnification: int) -> str:
    """The folder the app creates for a higher magnification level."""
    return f"{magnification}x images"


def overview_file_name(magnification: int, source_name: str) -> str:
    """`<L>x<ext>` with the source's extension lower-cased (UP-FR11)."""
    validate_file_name(source_name)
    return f"{magnification}x{Path(source_name).suffix.lower()}"


def excluded_name(file_name: str) -> str:
    if file_name.startswith(EXCLUSION_MARKER):
        raise InvalidNameError(f"{file_name!r} is already marked excluded")
    return EXCLUSION_MARKER + file_name


def unexcluded_name(file_name: str) -> str:
    """Only a leading "!" (the app's own mark) can be removed; a mark elsewhere
    in the name was made by hand and is left alone."""
    if not file_name.startswith(EXCLUSION_MARKER) or len(file_name) == 1:
        raise InvalidNameError(f"{file_name!r} has no leading {EXCLUSION_MARKER!r} exclusion mark to remove")
    return file_name[1:]
