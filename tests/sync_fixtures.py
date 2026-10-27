"""Shared builders for the round-trip tests (upload_features_PRD §6.9): small
real 8-bit images and manifests laid out like a data folder
(`output/`, `magnification images/`, `reviews/`)."""
import json
from pathlib import Path

import cv2
import numpy as np

from magniprep.manifest import ManifestRecord, pair_output_dir, write_manifest_json

IMAGES = "magnification images"


def image(path: Path, value: int = 7) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((48, 64), value, np.uint8))
    return path


def make_object(data: Path, name: str, extra_10x: int = 0) -> None:
    """5x overview + one 10x image (+ `extra_10x` more 10x images)."""
    root = data / IMAGES / name
    image(root / "5x.bmp", 1)
    for i in range(1, 2 + extra_10x):
        image(root / "10x images" / f"10x_{i}.bmp", 10 + i)


def record(name: str, high: str = "10x images/10x_1.bmp", crop_path: str | None = None) -> ManifestRecord:
    return ManifestRecord(
        sample=name, low_mag=5, high_mag=10, low_image=f"{name}/5x.bmp", high_image=f"{name}/{high}",
        pair_kind="adjacent", status="matched", crop_box=None, scale=0.5, confidence=0.9,
        confidence_threshold_used=None, registration_method="pyramid", chain_hops=(), chain_intermediate_images=(),
        reason=None,
        output_crop_path=crop_path if crop_path is not None else f"output/{name}/5x_to_10x/crops/c.bmp",
        run_id="r", pipeline_version="v",
    )


def analyse(data: Path, name: str, records: list[ManifestRecord] | None = None) -> Path:
    """Fake results for `name`: a manifest (one record for 10x_1) and its crop."""
    pair = pair_output_dir(data / "output", name, 5, 10)
    write_manifest_json(records or [record(name)], pair / "manifest.json")
    (pair / "crops").mkdir(parents=True, exist_ok=True)
    (pair / "crops" / "c.bmp").write_bytes(b"crop")
    return pair / "manifest.json"


def audit_line(at: str, action: str, obj: str, result: str = "ok", actor: str = "guest:Ana") -> str:
    return json.dumps({"at": at, "actor": actor, "action": action, "object": obj, "path": None, "bytes": None,
                       "sha256": None, "trash_path": None, "result": result})


def tree(root: Path) -> dict[str, bytes]:
    """Every file under `root` (relative path -> bytes), ignoring lock files."""
    return {p.relative_to(root).as_posix(): p.read_bytes()
            for p in sorted(Path(root).rglob("*")) if p.is_file() and p.name != ".write.lock"}
