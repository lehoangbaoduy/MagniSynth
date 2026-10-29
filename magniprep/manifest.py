"""Structured run manifest: schema, JSON/CSV writers, run summary (spec
MAGNI-DOM-005, FR7, NFR5).

The manifest is the audit trail (plan §7): one record per attempted pair,
regardless of outcome. Field names/shape follow plan §7's JSON schema
exactly, with one addition not in the plan's literal example —
`chain_intermediate_images` — needed because a sample can have multiple
images at an intermediate magnification level, and recording only
`chain_hops` (e.g. "10x->20x") doesn't say WHICH 10x image was actually
used; per plan §7's own "the manifest is the audit trail" principle, that
provenance has to be recorded somewhere (see chaining.py's docstring and
the Unit D/E progress doc entries for the full rationale).
"""
import csv
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from magniprep.geometry import CropBox


@dataclass(frozen=True)
class ManifestRecord:
    sample: str
    low_mag: int
    high_mag: int
    low_image: str | None  # None only for an "error" record with no resolvable low-mag candidate
    high_image: str
    pair_kind: str  # adjacent | skip_level_chained | skip_level_direct
    status: str  # matched | skipped_low_confidence | skipped_out_of_bounds | out_of_frame | excluded_input | no_plausible_match | error
    crop_box: CropBox | None
    scale: float
    confidence: float | None
    confidence_threshold_used: float | None
    registration_method: str | None
    chain_hops: tuple[str, ...]
    chain_intermediate_images: tuple[str, ...]
    reason: str | None
    output_crop_path: str | None
    run_id: str
    pipeline_version: str
    # Unit K verification results -- all optional so every manifest written
    # before this unit existed still loads (see _json_dict_to_record).
    # Overhang is signed pixels the tile extends past the low-mag frame per
    # axis (positive = past the right/bottom edge, negative = past the
    # left/top edge); only set when status == "out_of_frame".
    # Set whenever a crop's box legitimately extends past the low-mag frame:
    # a manual anchor overhang (Unit P), or an automatic out_of_frame/
    # skipped_out_of_bounds match (Unit U). Since Unit U, crop_box equals
    # intended_box exactly in that case (the written crop is the full
    # intended size, padded) -- a record written before Unit U existed may
    # instead have crop_box genuinely narrower than intended_box (only the
    # in-frame part was cropped; nothing padded).
    intended_box: CropBox | None = None
    # Unit O: where the neighbour-tile layout suggests the tile sits on the
    # low-mag frame (suggest-only; may be off-frame). None when not computed.
    layout_x: int | None = None
    layout_y: int | None = None
    layout_agreeing_tiles: int | None = None
    out_of_frame_overhang_x: int | None = None
    out_of_frame_overhang_y: int | None = None
    # "agree" | "disagree" | "unavailable" (no geometrically sane SIFT fit);
    # None when the check was not run (e.g. a manual-anchor record).
    sift_agreement: str | None = None
    sift_dx: float | None = None
    sift_dy: float | None = None
    sift_inliers: int | None = None
    sift_scale_ratio: float | None = None


@dataclass(frozen=True)
class RunSummary:
    total_pairs: int
    status_counts: dict[str, int]
    confidence_min: float | None
    confidence_max: float | None
    samples_needing_review: tuple[str, ...]


def pair_output_dir(output_root: Path, sample: str, low_mag: int, high_mag: int) -> Path:
    """The per-pair-kind output directory, per plan §4:
    output/<sample>/<low>x_to_<high>x/"""
    return Path(output_root) / sample / f"{low_mag}x_to_{high_mag}x"


def _record_to_json_dict(record: ManifestRecord) -> dict:
    d = asdict(record)
    d["crop_box"] = asdict(record.crop_box) if record.crop_box is not None else None
    d["intended_box"] = asdict(record.intended_box) if record.intended_box is not None else None
    d["chain_hops"] = list(record.chain_hops)
    d["chain_intermediate_images"] = list(record.chain_intermediate_images)
    return d


def _json_dict_to_record(d: dict) -> ManifestRecord:
    crop_box = CropBox(**d["crop_box"]) if d["crop_box"] is not None else None
    return ManifestRecord(
        sample=d["sample"],
        low_mag=d["low_mag"],
        high_mag=d["high_mag"],
        low_image=d["low_image"],
        high_image=d["high_image"],
        pair_kind=d["pair_kind"],
        status=d["status"],
        crop_box=crop_box,
        scale=d["scale"],
        confidence=d["confidence"],
        confidence_threshold_used=d["confidence_threshold_used"],
        registration_method=d["registration_method"],
        chain_hops=tuple(d["chain_hops"]),
        chain_intermediate_images=tuple(d["chain_intermediate_images"]),
        reason=d["reason"],
        output_crop_path=d["output_crop_path"],
        run_id=d["run_id"],
        pipeline_version=d["pipeline_version"],
        intended_box=CropBox(**d["intended_box"]) if d.get("intended_box") else None,
        layout_x=d.get("layout_x"),
        layout_y=d.get("layout_y"),
        layout_agreeing_tiles=d.get("layout_agreeing_tiles"),
        out_of_frame_overhang_x=d.get("out_of_frame_overhang_x"),
        out_of_frame_overhang_y=d.get("out_of_frame_overhang_y"),
        sift_agreement=d.get("sift_agreement"),
        sift_dx=d.get("sift_dx"),
        sift_dy=d.get("sift_dy"),
        sift_inliers=d.get("sift_inliers"),
        sift_scale_ratio=d.get("sift_scale_ratio"),
    )


def write_manifest_json(records: list[ManifestRecord], path: Path) -> None:
    """Written to a temp file and renamed into place, so a crash or full disk
    leaves the previous manifest intact rather than a truncated one, which
    object_state would treat as unreadable (locking the whole object)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps([_record_to_json_dict(r) for r in records], indent=2))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_manifest_json(path: Path) -> list[ManifestRecord]:
    raw = json.loads(Path(path).read_text())
    return [_json_dict_to_record(d) for d in raw]


def patch_manifest_record(path: Path, updated_record: ManifestRecord) -> None:
    """Replaces the one existing record in the manifest at `path` whose
    (sample, low_mag, high_mag, high_image) identity matches
    updated_record's -- the same identity review_store.compute_pair_key
    uses, never low_image (the algorithm's answer, not the pair's
    identity) and never list position. Every other record in the file is
    rewritten unchanged. Used after a manual anchor override or a
    reprocess re-run touches exactly one pair -- write_manifest_json's
    full-list replacement would silently discard every other pair's own
    recorded outcome in that directory if called with a partial list.
    Raises if no record matches: this patches an existing pair, it never
    silently appends a new one.

    Also rewrites the sibling manifest_summary.csv in the same directory,
    matching run_sample's own convention of always writing both files
    together -- otherwise a patch would leave the CSV's status column
    disagreeing with the JSON it's supposed to summarize."""
    path = Path(path)
    records = read_manifest_json(path)
    identity = (updated_record.sample, updated_record.low_mag, updated_record.high_mag, updated_record.high_image)
    for i, r in enumerate(records):
        if (r.sample, r.low_mag, r.high_mag, r.high_image) == identity:
            records[i] = updated_record
            write_manifest_json(records, path)
            write_manifest_csv(records, path.parent / "manifest_summary.csv")
            return
    raise ValueError(f"no existing manifest record matches identity {identity} in {path}")


def write_debug_log_jsonl(records: list[ManifestRecord], path: Path) -> None:
    """Per-run JSON-lines debug log (plan §7 line 263), distinct from the
    per-pair manifest.json/csv files: one line per record across an
    entire run, for full traceability without needing to know in advance
    which pair-dirs a run touched."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(_record_to_json_dict(r)) for r in records]
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


_CSV_FIELDS = (
    "sample", "low_mag", "high_mag", "low_image", "high_image", "pair_kind", "status",
    "crop_x_min", "crop_y_min", "crop_x_max", "crop_y_max",
    "scale", "confidence", "confidence_threshold_used", "registration_method",
    "chain_hops", "chain_intermediate_images", "reason", "output_crop_path",
    "run_id", "pipeline_version",
    "out_of_frame_overhang_x", "out_of_frame_overhang_y",
    "sift_agreement", "sift_dx", "sift_dy", "sift_inliers", "sift_scale_ratio",
    "intended_x_min", "intended_y_min", "intended_x_max", "intended_y_max",
    "layout_x", "layout_y", "layout_agreeing_tiles",
)


def _csv_optional(value) -> object:
    return "" if value is None else value


def write_manifest_csv(records: list[ManifestRecord], path: Path) -> None:
    """Flat, per-pair table view of the manifest (plan §4's
    manifest_summary.csv) — the crop box is flattened into 4 columns since
    CSV has no native nested-object representation."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        for record in records:
            box = record.crop_box
            intended = record.intended_box
            writer.writerow({
                "sample": record.sample,
                "low_mag": record.low_mag,
                "high_mag": record.high_mag,
                "low_image": record.low_image,
                "high_image": record.high_image,
                "pair_kind": record.pair_kind,
                "status": record.status,
                "crop_x_min": box.x_min if box else "",
                "crop_y_min": box.y_min if box else "",
                "crop_x_max": box.x_max if box else "",
                "crop_y_max": box.y_max if box else "",
                "scale": record.scale,
                "confidence": record.confidence if record.confidence is not None else "",
                "confidence_threshold_used": record.confidence_threshold_used
                if record.confidence_threshold_used is not None else "",
                "registration_method": record.registration_method or "",
                "chain_hops": ";".join(record.chain_hops),
                "chain_intermediate_images": ";".join(record.chain_intermediate_images),
                "reason": record.reason or "",
                "output_crop_path": record.output_crop_path or "",
                "run_id": record.run_id,
                "pipeline_version": record.pipeline_version,
                "out_of_frame_overhang_x": _csv_optional(record.out_of_frame_overhang_x),
                "out_of_frame_overhang_y": _csv_optional(record.out_of_frame_overhang_y),
                "sift_agreement": _csv_optional(record.sift_agreement),
                "sift_dx": _csv_optional(record.sift_dx),
                "sift_dy": _csv_optional(record.sift_dy),
                "sift_inliers": _csv_optional(record.sift_inliers),
                "sift_scale_ratio": _csv_optional(record.sift_scale_ratio),
                "intended_x_min": _csv_optional(intended.x_min if intended else None),
                "intended_y_min": _csv_optional(intended.y_min if intended else None),
                "intended_x_max": _csv_optional(intended.x_max if intended else None),
                "intended_y_max": _csv_optional(intended.y_max if intended else None),
                "layout_x": _csv_optional(record.layout_x),
                "layout_y": _csv_optional(record.layout_y),
                "layout_agreeing_tiles": _csv_optional(record.layout_agreeing_tiles),
            })


def summarize(records: list[ManifestRecord]) -> RunSummary:
    """Human-readable-report-backing counts (NFR5): counts by status,
    confidence range, and which samples have at least one non-`matched`
    outcome (i.e. need human review)."""
    status_counts: dict[str, int] = {}
    confidences = []
    samples_needing_review = set()
    for record in records:
        status_counts[record.status] = status_counts.get(record.status, 0) + 1
        if record.confidence is not None:
            confidences.append(record.confidence)
        if record.status != "matched":
            samples_needing_review.add(record.sample)

    return RunSummary(
        total_pairs=len(records),
        status_counts=status_counts,
        confidence_min=min(confidences) if confidences else None,
        confidence_max=max(confidences) if confidences else None,
        samples_needing_review=tuple(sorted(samples_needing_review)),
    )
