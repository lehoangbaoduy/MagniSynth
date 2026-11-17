"""Build a publishable dataset release from the pipeline output and the
human review decisions.

Accepting a pair in the review app only appends to the decisions log; it
copies nothing anywhere. This module is the missing step: it joins every
manifest record with its latest decision and writes one self-contained
folder (raw images, crops, pairs.jsonl, README.md dataset card).

Privacy: reviewer identities (emails, once the hosted app is in use) and
free-text notes are deliberately NOT exported -- only whether a human or an
automated pass decided. Quality flags are added to every pair rather than
filtering any out, so consumers choose their own cut.
"""
import argparse
import json
import logging
import shutil
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from magniprep.geometry import CropBox
from magniprep.imaging import load_grayscale
from magniprep.manifest import ManifestRecord, read_manifest_json
from magniprep.pair_quality import (
    DEFAULT_BLUR_SIGMA_LOW_PX,
    LOW_CORRELATION_BELOW,
    WEAK_CORRELATION_BELOW,
    classify_correlation,
    pair_correlation,
)
from magniprep.review_store import ReviewDecision, compute_pair_key, read_latest_decisions

logger = logging.getLogger(__name__)

AUTOMATED_ACTOR_PREFIX = "claude-code"
NO_LICENSE = "none"  # explicit opt-in to publish with no license (all rights reserved)


@dataclass(frozen=True)
class ExportSummary:
    dest: Path
    pairs: int
    accepted: int
    quality_counts: dict[str, int]
    files_copied: int


def _box_dict(box: CropBox | None) -> dict | None:
    return asdict(box) if box is not None else None


def _resolve_crop(record: ManifestRecord, output_root: Path) -> Path | None:
    """output_crop_path is relative to the cwd the batch ran in, not to
    output_root (same rule as the review app). None if absent, outside
    output_root, or not a file."""
    if not record.output_crop_path:
        return None
    candidate = Path(record.output_crop_path).resolve()
    if not candidate.is_relative_to(output_root.resolve()) or not candidate.is_file():
        return None
    return candidate


def _resolve_source(input_root: Path, relative: str) -> Path:
    candidate = (input_root / relative).resolve()
    if not candidate.is_relative_to(input_root.resolve()) or not candidate.is_file():
        raise FileNotFoundError(f"manifest references a source image that is not under the input root: {relative}")
    return candidate


def _measure_quality(
    record: ManifestRecord, crop_src: Path | None, high_src: Path, compute_quality: bool, blur_sigma: float,
) -> tuple[float | None, str]:
    if crop_src is None:
        return None, "no_crop"
    if record.intended_box is not None:
        return None, "padded"  # padded background would distort the score
    if not compute_quality:
        return None, "unchecked"
    try:
        correlation = pair_correlation(load_grayscale(crop_src), load_grayscale(high_src), blur_sigma)
    except (ValueError, OSError) as exc:
        logger.warning("could not score %s: %s", record.high_image, exc)
        return None, "unreadable"
    return correlation, classify_correlation(correlation)


def _build_row(
    record: ManifestRecord, decision: ReviewDecision | None, crop_rel: Path | None,
    correlation: float | None, flag: str,
) -> dict:
    return {
        "pair_key": compute_pair_key(record.sample, record.low_mag, record.high_mag, record.high_image),
        "sample": record.sample,
        "low_mag": record.low_mag,
        "high_mag": record.high_mag,
        "pair_kind": record.pair_kind,
        "scale": record.scale,
        "low_image": f"raw/{record.low_image}" if record.low_image else None,
        "high_image": f"raw/{record.high_image}",
        "crop_path": f"crops/{crop_rel.as_posix()}" if crop_rel else None,
        "crop_box": _box_dict(record.crop_box),
        "intended_box": _box_dict(record.intended_box),
        "is_padded": record.intended_box is not None,
        "registration_method": record.registration_method,
        "decision": decision.decision if decision else None,
        "label_source": "manual_anchor" if record.registration_method == "manual_anchor" else "auto_reviewed",
        "reviewer_type": (
            None if decision is None
            else "automated" if decision.actor.startswith(AUTOMATED_ACTOR_PREFIX) else "human"
        ),
        "reviewed_at": decision.reviewed_at if decision else None,
        "correlation": None if correlation is None else round(correlation, 4),
        "quality_flag": flag,
        # MagniGAN D1 (plan/GAN_plan/gan_progress.md): a decision made on an earlier run of
        # this pair no longer describes the current crop -- the same reviewed_run_id == run_id
        # rule labels.collect_labels applies -- so consumers can drop stale accepts.
        "run_id": record.run_id,
        "reviewed_run_id": decision.reviewed_run_id if decision else None,
        "decision_stale": decision is not None and decision.reviewed_run_id != record.run_id,
    }


def _copy(src: Path, dst: Path, copied: set[Path]) -> None:
    if dst in copied:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    copied.add(dst)


def _render_card(license_id: str, rows: list[dict], repo_id: str | None) -> str:
    pairs = len(rows)
    accepted = sum(1 for r in rows if r["decision"] == "accept")
    flags = Counter(r["quality_flag"] for r in rows)
    flag_lines = "\n".join(f"- `{flag}`: {count}" for flag, count in sorted(flags.items()))
    repo = repo_id or "<this-repo-id>"
    unlicensed = license_id.lower() == NO_LICENSE
    license_front_matter = "" if unlicensed else f"license: {license_id}\n"
    license_section = (
        "## License\n\nNo license has been granted: all rights reserved by the dataset's owners. You may not "
        "copy, redistribute or build on these images without their permission.\n\n"
        if unlicensed else ""
    )
    # The explicit `configs` block is what makes hub loaders return the pairs
    # table. Without it they auto-detect the 225 image files as a plain image
    # folder and drop pairs.jsonl entirely.
    return f"""---
{license_front_matter}configs:
- config_name: default
  data_files: pairs.jsonl
  default: true
task_categories:
- image-to-image
tags:
- microscopy
- super-resolution
- image-registration
size_categories:
- n<1K
---

# MagniSynth: paired low/high-magnification microscope crops

Pairs of (low-magnification crop, real high-magnification capture) of the same
physical region, for training models that predict a higher-magnification image
from a lower-magnification one. All images are 8-bit grayscale; captures are
5120x3840 at every magnification, so a 5x -> 20x pair is a x4 upscaling task.

## Contents

- `raw/` source captures (5x, 10x, 20x), original folder layout.
- `crops/` the region of the lower-magnification image matching each
  high-magnification capture, at native low-magnification pixel density.
- `pairs.jsonl` one row per pair ({pairs} rows, {accepted} accepted by a reviewer).

## Loading

```python
from datasets import load_dataset
from huggingface_hub import hf_hub_download

pairs = load_dataset("{repo}", split="train")   # one row per pair
good = pairs.filter(lambda r: r["decision"] == "accept" and r["quality_flag"] == "ok")
row = good[0]
crop = hf_hub_download("{repo}", row["crop_path"], repo_type="dataset")   # low-mag crop
high = hf_hub_download("{repo}", row["high_image"], repo_type="dataset")  # real high-mag capture
```

Image paths in `pairs.jsonl` are relative to the repository root.

## How to use `pairs.jsonl`

`decision` is a human review outcome: `accept`, `regenerate` or
`manual_needed` (`null` = not reviewed). Train on `accept` rows. `label_source`
is `manual_anchor` (a reviewer located the crop by hand) or `auto_reviewed`
(the matcher proposed it and a reviewer accepted); manual anchors are stronger
evidence. Reviewer identities and free-text notes are not included.

`quality_flag` is an automatic sanity score, **not** a guarantee of alignment:
correlation between the high-magnification image (blurred, reduced to the
crop's size) and the crop. `low_correlation` is below {LOW_CORRELATION_BELOW},
`weak_correlation` below {WEAK_CORRELATION_BELOW}. Some accepted pairs score
near zero and should be audited or excluded. `padded` crops extend past the
low-magnification frame (background-filled) and should be masked in any loss.

Quality flags in this release:

{flag_lines}

{license_section}## Limitations

- Very small: two specimens. Split by specimen (leave-one-specimen-out), never
  by random patch -- neighbouring captures overlap physically and one
  high-magnification image appears in several pairs.
- Crops are integer-pixel slices of the low-magnification image, so even a
  perfect match is up to 0.5 low-mag pixel (2 high-mag pixels at x4) off.
- The low-magnification crop is a separate optical capture, not a downsample
  of the high-magnification image; it is softer and its noise differs.
- Models trained on this can invent plausible detail. Do not use outputs for
  measurement without checking against real captures.
"""


def export_dataset(
    output_root: Path, input_root: Path, decisions_path: Path, dest: Path, license_id: str,
    compute_quality: bool = True, blur_sigma_low_px: float = DEFAULT_BLUR_SIGMA_LOW_PX,
    repo_id: str | None = None,
) -> ExportSummary:
    if not license_id or not license_id.strip():
        raise ValueError("a license is required: pick one you are entitled to grant (e.g. cc-by-4.0)")
    output_root, input_root, dest = Path(output_root), Path(input_root), Path(dest)
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"destination is not empty: {dest}")

    records = [
        r for manifest in sorted(output_root.glob("**/manifest.json"))
        for r in read_manifest_json(manifest) if r.status != "excluded_input"
    ]
    records.sort(key=lambda r: (r.sample, r.low_mag, r.high_mag, r.high_image))
    latest = read_latest_decisions(Path(decisions_path))

    dest.mkdir(parents=True, exist_ok=True)
    copied: set[Path] = set()
    rows: list[dict] = []
    for record in records:
        decision = latest.get(compute_pair_key(record.sample, record.low_mag, record.high_mag, record.high_image))
        high_src = _resolve_source(input_root, record.high_image)
        crop_src = _resolve_crop(record, output_root)
        crop_rel = crop_src.relative_to(output_root.resolve()) if crop_src else None

        _copy(high_src, dest / "raw" / record.high_image, copied)
        if record.low_image:
            _copy(_resolve_source(input_root, record.low_image), dest / "raw" / record.low_image, copied)
        if crop_src and crop_rel:
            _copy(crop_src, dest / "crops" / crop_rel, copied)

        correlation, flag = _measure_quality(record, crop_src, high_src, compute_quality, blur_sigma_low_px)
        rows.append(_build_row(record, decision, crop_rel, correlation, flag))

    (dest / "pairs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (dest / "README.md").write_text(_render_card(license_id.strip(), rows, repo_id), encoding="utf-8")
    return ExportSummary(
        dest=dest, pairs=len(rows), accepted=sum(1 for r in rows if r["decision"] == "accept"),
        quality_counts=dict(Counter(r["quality_flag"] for r in rows)), files_copied=len(copied),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a publishable dataset release folder.")
    parser.add_argument("output_root", type=Path)
    parser.add_argument("input_root", type=Path)
    parser.add_argument("decisions_path", type=Path)
    parser.add_argument("dest", type=Path, help="must not exist or must be empty")
    parser.add_argument(
        "--license", dest="license_id", required=True,
        help="e.g. cc-by-4.0; yours to choose. Pass 'none' to publish with no license (all rights reserved).",
    )
    parser.add_argument("--skip-quality", action="store_true", help="skip the (slower) correlation scoring")
    parser.add_argument("--repo-id", default=None, help="Hub repo it will be published as, e.g. user/magnisynth (for the card)")
    args = parser.parse_args()
    summary = export_dataset(
        args.output_root, args.input_root, args.decisions_path, args.dest, args.license_id,
        compute_quality=not args.skip_quality, repo_id=args.repo_id,
    )
    print(f"Wrote {summary.pairs} pairs ({summary.accepted} accepted), {summary.files_copied} files -> {summary.dest}")
    print(f"Quality flags: {summary.quality_counts}")


if __name__ == "__main__":
    main()
