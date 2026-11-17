"""Build a MagniGAN training bundle from an ``export_dataset`` folder (GAN-FR1-8).

    python -m magnigan.bundle EXPORT_DIR DEST --scale 2 [--config magnigan/config/bundle.toml]

One bundle serves one scale: x2 takes 5x->10x and 10x->20x together (tagged by
transition), x4 takes 5x->20x (GAN-FR7). Output (all paths relative, so the
folder can be copied to OSC as is):

    DEST/pairs.jsonl    one row per training pair (alignment, intensity map, position)
    DEST/lr/<id>.png    the exported low-mag crop, pixel-identical (never resampled)
    DEST/hr/<id>.png    the high-mag image warped onto the LR grid (GAN-FR3)
    DEST/mask/<id>.png  255 where the warped HR is valid, 0 where it is not
    DEST/splits.json    leave-one-specimen-out folds + the final all-specimen fold
    DEST/stats.json     counts, every exclusion with its reason, warnings, provenance

The bundle is built in a temporary sibling folder and renamed into place, so a
failure never leaves a half-written DEST.
"""
import argparse
import hashlib
import json
import re
import shutil
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from magnigan.align import refine_alignment
from magnigan.config import BundleConfig, Transition, load_bundle_config
from magnigan.normalise import fit_intensity_map
from magnigan.splits import assert_no_leakage, final_fold, loso_available, make_folds

DEFAULT_CONFIG_PATH = Path(__file__).parent / "config" / "bundle.toml"
BUNDLE_FORMAT_VERSION = 1
PAIR_ID_LENGTH = 16
MASK_VALID = 255
TEMP_SUFFIX_LENGTH = 8
# review_store.compute_pair_key is a sha256 hexdigest. An export is shared data: a key
# that is anything else could steer an output path, so it is refused (review M1).
PAIR_KEY_PATTERN = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class BundleSummary:
    dest: Path
    pairs: int
    excluded: int
    warnings: tuple[str, ...]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _inside(export_dir: Path, relative: str | None) -> Path | None:
    """The file `relative` names inside the export, or None if it would escape it (review M1)."""
    if not relative or Path(relative).is_absolute():
        return None
    root = export_dir.resolve()
    candidate = (root / relative).resolve()
    return candidate if candidate.is_relative_to(root) else None


def _load(path: Path) -> tuple[np.ndarray, str]:
    """Decode an 8-bit grayscale image and hash the very bytes decoded (no second read, review L2)."""
    data = path.read_bytes()
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError(f"not an 8-bit grayscale image: {path.name}")
    return image, hashlib.sha256(data).hexdigest()


def _transition(row: dict) -> Transition | None:
    try:
        return Transition(int(row["low_mag"]), int(row["high_mag"]))
    except ValueError:
        return None


def _exclusion_reason(row: dict, allowed: set[Transition], cfg: BundleConfig) -> str | None:
    if _transition(row) not in allowed:
        return "transition_not_in_bundle"
    if not row.get("crop_path"):
        return "no_crop"
    if row.get("decision") != "accept":
        return "not_accepted"
    if row["decision_stale"]:
        return "stale_decision"
    if row.get("is_padded"):
        return "padded"
    if row.get("quality_flag") in cfg.exclude_quality_flags:
        return f"quality_{row['quality_flag']}"
    return None


def select_rows(rows: list[dict], cfg: BundleConfig, scale: int) -> tuple[list[dict], list[dict]]:
    """GAN-FR2/4: keep current, unpadded, accepted pairs of this scale; explain every exclusion."""
    if any("decision_stale" not in row for row in rows):
        raise ValueError("this export predates the decision_stale field; re-export it with the current "
                         "magniprep.export_dataset (MagniGAN decision D1)")
    allowed = set(cfg.transitions_for_scale(scale))
    selected, excluded = [], []
    for row in sorted(rows, key=lambda r: r["pair_key"]):
        reason = _exclusion_reason(row, allowed, cfg)
        if reason:
            excluded.append({"pair_key": row["pair_key"], "reason": reason})
        else:
            selected.append(row)
    return selected, excluded


def _position(row: dict) -> list[float]:
    box = row.get("crop_box") or {}
    if not box:
        return [0.0, 0.0]
    return [(box["x_min"] + box["x_max"]) / 2.0, (box["y_min"] + box["y_max"]) / 2.0]


def _write_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"could not write {path}")


def _prepare_pair(row: dict, export_dir: Path, work: Path, cfg: BundleConfig) -> tuple[dict, dict]:
    """(bundle pair dict -- or {'pair_key', 'reason', ...} if rejected --, {input path: sha256})."""
    transition = _transition(row)
    lr_path, hr_path = _inside(export_dir, row["crop_path"]), _inside(export_dir, row["high_image"])
    if lr_path is None or hr_path is None:
        return {"pair_key": row["pair_key"], "reason": "unsafe_path"}, {}
    try:
        (lr, lr_sha), (hr, hr_sha) = _load(lr_path), _load(hr_path)
    except (ValueError, OSError) as exc:
        return {"pair_key": row["pair_key"], "reason": "unreadable", "detail": type(exc).__name__}, {}
    if hr.shape != (lr.shape[0] * transition.scale, lr.shape[1] * transition.scale):
        return {"pair_key": row["pair_key"], "reason": "shape_mismatch",
                "lr_shape": list(lr.shape), "hr_shape": list(hr.shape)}, {}
    result = refine_alignment(lr, hr, transition.scale, cfg.alignment)
    summary = result.summary()
    if not result.ok:
        metrics = {k: v for k, v in summary.items() if k not in ("ok", "reason")}
        return {"pair_key": row["pair_key"], "reason": f"alignment_{result.reason}", **metrics}, {}

    lr_size = (lr.shape[1], lr.shape[0])
    reduced = cv2.resize(result.hr_aligned, lr_size, interpolation=cv2.INTER_AREA)
    reduced_mask = cv2.resize(result.valid_mask * MASK_VALID, lr_size, interpolation=cv2.INTER_AREA) == MASK_VALID
    imap = fit_intensity_map(reduced, lr, mask=reduced_mask, reference_mask=reduced_mask,
                             method=cfg.intensity_method)
    pair_id = row["pair_key"][:PAIR_ID_LENGTH]
    names = {kind: f"{kind}/{pair_id}.png" for kind in ("lr", "hr", "mask")}
    _write_png(work / names["lr"], lr)
    _write_png(work / names["hr"], result.hr_aligned)
    _write_png(work / names["mask"], result.valid_mask * MASK_VALID)
    return {
        "id": pair_id, "pair_key": row["pair_key"], "specimen": row["sample"],
        "transition": [transition.from_mag, transition.to_mag], "scale": transition.scale,
        **names, "alignment": summary, "intensity": imap.to_dict(), "position": _position(row),
        "source": {"crop_path": row["crop_path"], "low_image": row.get("low_image"),
                   "high_image": row["high_image"]},
    }, {row["crop_path"]: lr_sha, row["high_image"]: hr_sha}


def _counts_and_warnings(pairs: list[dict], cfg: BundleConfig, scale: int) -> tuple[dict, dict, list[str]]:
    counts: dict[str, dict[str, int]] = {}
    availability: dict[str, bool] = {}
    warnings: list[str] = []
    for transition in cfg.transitions_for_scale(scale):
        members = [p for p in pairs if p["transition"] == [transition.from_mag, transition.to_mag]]
        if not members:
            warnings.append(f"{transition.label}: no pairs in this bundle")
            continue
        per_specimen: dict[str, int] = {}
        for p in members:
            per_specimen[p["specimen"]] = per_specimen.get(p["specimen"], 0) + 1
        counts[transition.label] = dict(sorted(per_specimen.items()))
        availability[transition.label] = loso_available(members)
        n = len(members)
        if n < cfg.small_n_warning:
            plural = "pair" if n == 1 else "pairs"
            warnings.append(f"{transition.label}: only {n} {plural} (< {cfg.small_n_warning}); its metrics are "
                            "reported separately with a small-sample warning")
        if not availability[transition.label]:
            warnings.append(f"{transition.label}: pairs from only one specimen ({next(iter(per_specimen))}); "
                            "leave-one-specimen-out evaluation is not possible for it")
    return counts, availability, warnings


def _splits(pairs: list[dict], cfg: BundleConfig) -> dict:
    folds = make_folds(pairs, cfg.val_fraction)
    final = final_fold(pairs, cfg.val_fraction)
    specimen_of = {p["id"]: p["specimen"] for p in pairs}
    for fold in folds:
        assert_no_leakage(fold, specimen_of, {"train": fold.train, "validation": fold.val})
    return {
        "val_fraction": cfg.val_fraction,
        "normalisation": "per_pair (each pair's map is fitted on that pair only)",
        "folds": [f.to_dict() for f in folds],
        "final": final.to_dict(),
    }


def _write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _build_into(work: Path, export_dir: Path, scale: int, cfg: BundleConfig) -> tuple[int, int, list[str]]:
    pairs_file = export_dir / "pairs.jsonl"
    rows = [json.loads(line) for line in pairs_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    valid_key = [r for r in rows if PAIR_KEY_PATTERN.fullmatch(str(r.get("pair_key", "")))]
    bad_keys = [{"pair_key": str(r.get("pair_key")), "reason": "invalid_pair_key"} for r in rows
                if not PAIR_KEY_PATTERN.fullmatch(str(r.get("pair_key", "")))]
    selected, excluded = select_rows(valid_key, cfg, scale)
    excluded = bad_keys + excluded
    inputs: dict[str, str] = {}
    pairs: list[dict] = []
    for index, row in enumerate(selected, start=1):
        print(f"[bundle] {index}/{len(selected)} {row['pair_key'][:PAIR_ID_LENGTH]}", file=sys.stderr)
        prepared, hashes = _prepare_pair(row, export_dir, work, cfg)
        inputs = {**inputs, **hashes}
        (pairs if "id" in prepared else excluded).append(prepared)
    if len({p["id"] for p in pairs}) != len(pairs):
        raise ValueError("pair id collision; increase PAIR_ID_LENGTH")

    counts, availability, warnings = _counts_and_warnings(pairs, cfg, scale)
    (work / "pairs.jsonl").write_text("".join(json.dumps(p, sort_keys=True) + "\n" for p in pairs), encoding="utf-8")
    _write_json(work / "splits.json", _splits(pairs, cfg))
    _write_json(work / "stats.json", {
        "format_version": BUNDLE_FORMAT_VERSION, "scale": scale, "pairs": len(pairs),
        "counts": counts, "loso_available": availability, "warnings": warnings,
        "excluded": sorted(excluded, key=lambda e: e["pair_key"]),
        "provenance": {
            "export_dir": str(export_dir.resolve()), "export_pairs_sha256": _sha256(pairs_file),
            "inputs_sha256": dict(sorted(inputs.items())), "config": cfg.to_dict(),
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    })
    return len(pairs), len(excluded), warnings


def build_bundle(export_dir: Path, dest: Path, scale: int, cfg: BundleConfig | None = None) -> BundleSummary:
    cfg = cfg or BundleConfig()
    export_dir, dest = Path(export_dir), Path(dest)
    if not cfg.transitions_for_scale(scale):
        raise ValueError(f"no configured transition has scale {scale}")
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"destination is not empty: {dest}")
    work = dest.parent / f".{dest.name}.tmp-{uuid.uuid4().hex[:TEMP_SUFFIX_LENGTH]}"
    work.mkdir(parents=True)
    try:
        n_pairs, n_excluded, warnings = _build_into(work, export_dir, scale, cfg)
        if dest.exists():
            dest.rmdir()
        work.rename(dest)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return BundleSummary(dest, n_pairs, n_excluded, tuple(warnings))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a MagniGAN training bundle from an export_dataset folder.")
    parser.add_argument("export_dir", type=Path)
    parser.add_argument("dest", type=Path, help="must not exist or must be empty")
    parser.add_argument("--scale", type=int, required=True, help="2 (5x->10x + 10x->20x) or 4 (5x->20x)")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args(argv)
    summary = build_bundle(args.export_dir, args.dest, args.scale, load_bundle_config(args.config))
    print(f"{summary.pairs} pairs written to {summary.dest}; {summary.excluded} excluded (reasons in stats.json)")
    for warning in summary.warnings:
        print(f"WARNING: {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
