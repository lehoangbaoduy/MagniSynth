"""Registry mapping an external object's NAME to its absolute folder path
(spec MAGNI-DOM-008 follow-up: "Choose folder" via the native OS picker).

An object inside the configured data root needs no entry here: its name is
already root-relative and resolvable directly via discovery.find_sample. An
object picked from anywhere else on disk is named by its own folder name
(folder_browser.inspect_absolute_folder), and that name -> absolute path
mapping is persisted as small JSON next to the review decisions so a later,
separate process (refresh_layout, reprocess -- run independently of the
review server, possibly after a restart) can still resolve it.
"""
import json
import os
import tempfile
from pathlib import Path

from magniprep.discovery import Sample, discover_sample, find_sample

REGISTRY_FILENAME = "external_objects.json"


def load_registry(registry_path: Path) -> dict[str, str]:
    """name -> absolute path. Never raises: a missing or corrupt registry is
    treated as empty, since it only ever holds a cache of names this server
    has already seen -- there is nothing here worth failing loudly over."""
    path = Path(registry_path)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def register_external_object(registry_path: Path, name: str, absolute_path: Path) -> None:
    """Read-modify-write, then swap in atomically (temp file + os.replace)
    so a concurrent reader -- another request in this process, or a
    separate `refresh_layout`/`reprocess` invocation -- never observes a
    partially-written (e.g. truncated, momentarily empty) registry file."""
    registry_path = Path(registry_path)
    registry = load_registry(registry_path)
    registry[name] = str(Path(absolute_path).resolve())
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=registry_path.parent, prefix=".tmp-external-objects-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(registry, indent=2, sort_keys=True))
        os.replace(tmp_name, registry_path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def sample_root(input_root: Path, name: str, registry_path: Path) -> Path:
    """The root that `name`'s `DiscoveredImage.relative_path` fields are
    relative to -- `input_root` itself for a sample discovered there,
    otherwise the external folder's own parent (discover_sample's root when
    that folder was inspected). Callers that read `input_root / relative_path`
    (pipeline.run_sample, review_actions._load_images_by_level) need this
    exact root, not always `input_root`, once a sample can live elsewhere."""
    if find_sample(input_root, name) is not None:
        return Path(input_root)
    raw = load_registry(registry_path).get(name)
    return Path(raw).parent if raw is not None else Path(input_root)


def resolve_sample(input_root: Path, name: str, registry_path: Path) -> Sample | None:
    """Find a sample by name: first under the data root (the common case,
    and the one that needs no registry at all), then in the external
    registry. The folder's CURRENT contents are read fresh either way --
    the registry only remembers where a name points, never a snapshot."""
    sample = find_sample(input_root, name)
    if sample is not None:
        return sample
    raw = load_registry(registry_path).get(name)
    if raw is None:
        return None
    folder = Path(raw)
    if not folder.is_dir():
        return None
    return discover_sample(folder.parent, folder)
