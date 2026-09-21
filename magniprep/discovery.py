"""Sample discovery (spec MAGNI-DOM-002).

Walks a root directory of magnification-image samples and recognizes
magnification levels by a fuzzy name-token match — any root-level file or
immediate subfolder whose name contains a recognized magnification token
(5x/10x/20x/40x) — rather than requiring a fixed directory convention. The
two real sample directories in this repo already disagree with each other
("10x images/" vs "10x/", root-level "5x.bmp" vs "5x.tif"), which is exactly
what this tolerance is for (plan §4, §12 decision #11).

Files whose stem contains "!" are excluded from DiscoveredImage results and
reported separately as ExcludedImage (plan §12 decision #13: "!" marks a
rejected/retake capture).
"""
import re
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED_MAGNIFICATIONS = (5, 10, 20, 40)
SUPPORTED_EXTENSIONS = frozenset({".bmp", ".tif", ".tiff", ".jpg", ".jpeg", ".png"})
EXCLUSION_MARKER = "!"

_MAG_TOKEN_RE = re.compile(r"(?<!\d)(5|10|20|40)x(?!\d)", re.IGNORECASE)
_TRAILING_DIGITS_RE = re.compile(r"(\d+)$")


@dataclass(frozen=True)
class DiscoveredImage:
    sample: str
    magnification: int
    relative_path: str
    order_hint: int | None


@dataclass(frozen=True)
class ExcludedImage:
    sample: str
    magnification: int
    relative_path: str
    reason: str


@dataclass(frozen=True)
class MagnificationLevel:
    sample: str
    magnification: int
    source_kind: str  # "root_file" | "folder" | "mixed"
    images: tuple[DiscoveredImage, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class Sample:
    name: str
    root_path: str
    levels: tuple[MagnificationLevel, ...] = field(default_factory=tuple)
    excluded: tuple[ExcludedImage, ...] = field(default_factory=tuple)


def find_magnification_token(name: str) -> int | None:
    """Find a recognized magnification token (5x/10x/20x/40x) in a folder or
    file name, bounded so it never matches a digit run embedded in a larger
    number (e.g. "140x" does not contain a "40x" token)."""
    match = _MAG_TOKEN_RE.search(name)
    if match is None:
        return None
    value = int(match.group(1))
    return value if value in SUPPORTED_MAGNIFICATIONS else None


def extract_order_hint(stem: str) -> int | None:
    """Extract a capture-sequence hint from the filename stem's trailing
    digit run (e.g. "10x_7" -> 7, "20x-14" -> 14). Returns None when the
    stem has no trailing digits (e.g. "5x", or a double-extension stem like
    "20x_30.bpm" left over after Path.stem strips only the final suffix —
    a known, accepted limitation: see progress doc)."""
    match = _TRAILING_DIGITS_RE.search(stem)
    return int(match.group(1)) if match else None


def _is_supported_image(path: Path) -> bool:
    if "Zone.Identifier" in path.name:
        return False
    return path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS


def _classify_file(sample_name: str, relative_path: str, stem: str, magnification: int):
    if EXCLUSION_MARKER in stem:
        return ExcludedImage(
            sample=sample_name,
            magnification=magnification,
            relative_path=relative_path,
            reason="filename contains '!' — marks a rejected/retake capture, excluded from processing",
        )
    return DiscoveredImage(
        sample=sample_name,
        magnification=magnification,
        relative_path=relative_path,
        order_hint=extract_order_hint(stem),
    )


def _sample_name(root: Path, sample_dir: Path) -> str:
    return sample_dir.relative_to(root).as_posix()


def _inside(root_real: Path, path: Path) -> bool:
    """False for a symlink whose target lies outside the data root."""
    return path.resolve().is_relative_to(root_real)


def _discover_folder(root: Path, sample_dir: Path) -> Sample | None:
    name = _sample_name(root, sample_dir)
    root_real = root.resolve()
    images_by_mag: dict[int, list[DiscoveredImage]] = {}
    source_kinds_by_mag: dict[int, set[str]] = {}
    excluded: list[ExcludedImage] = []

    def _record(f: Path, magnification: int, source_kind: str) -> None:
        rel = f.relative_to(root).as_posix()
        item = _classify_file(name, rel, f.stem, magnification)
        if isinstance(item, ExcludedImage):
            excluded.append(item)
        else:
            images_by_mag.setdefault(magnification, []).append(item)
        source_kinds_by_mag.setdefault(magnification, set()).add(source_kind)

    for f in sorted(sample_dir.iterdir()):
        if _is_supported_image(f) and _inside(root_real, f):
            mag = find_magnification_token(f.stem)
            if mag is not None:
                _record(f, mag, "root_file")

    for d in sorted(p for p in sample_dir.iterdir() if p.is_dir()):
        mag = find_magnification_token(d.name)
        if mag is None or not _inside(root_real, d):
            continue
        for f in sorted(d.iterdir()):
            if _is_supported_image(f) and _inside(root_real, f):
                _record(f, mag, "folder")

    if not images_by_mag and not excluded:
        return None

    # Iterate every magnification seen at all (source_kinds_by_mag is
    # populated for excluded-only files too), not just images_by_mag —
    # otherwise a level composed entirely of excluded ("!") images
    # vanishes from Sample.levels, indistinguishable from a level that
    # was never captured at all (plan §6 treats these as distinct).
    levels = tuple(
        MagnificationLevel(
            sample=name,
            magnification=mag,
            source_kind=(
                "mixed" if len(source_kinds_by_mag[mag]) > 1 else next(iter(source_kinds_by_mag[mag]))
            ),
            images=tuple(sorted(images_by_mag.get(mag, []), key=lambda i: i.relative_path)),
        )
        for mag in sorted(source_kinds_by_mag)
    )
    return Sample(
        name=name,
        root_path=str(sample_dir),
        levels=levels,
        excluded=tuple(sorted(excluded, key=lambda e: e.relative_path)),
    )


def discover_sample(root: Path, folder: Path) -> Sample | None:
    """Discover ONE sample folder at any depth under `root` (Unit S: the user
    picks folders in the review app). The sample is named by its path relative
    to `root`, so nested folders with the same leaf name stay distinct."""
    root, folder = Path(root), Path(folder)
    if folder.resolve() == root.resolve():
        raise ValueError("the data root itself is not a sample folder")
    return _discover_folder(root, folder)


def find_sample(root: Path, name: str) -> Sample | None:
    """Look a sample up by its name (path relative to `root`)."""
    folder = Path(root) / name
    if not name or not folder.is_dir() or not _inside(Path(root).resolve(), folder):
        return None
    return discover_sample(root, folder)


def discover_samples(root: Path) -> tuple[Sample, ...]:
    """Discover every sample under `root`. A sample is any immediate
    subdirectory containing at least one recognized magnification level
    (as a root-level file or a subfolder name token) or at least one
    excluded image."""
    root = Path(root)
    found = (_discover_folder(root, d) for d in sorted(p for p in root.iterdir() if p.is_dir()))
    return tuple(s for s in found if s is not None)
