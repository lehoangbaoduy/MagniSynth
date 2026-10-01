"""Manual anchor override (spec MAGNI-DOM-007), plan §13.

When automated registration produces no usable crop for a pair, a human
operator can click one corresponding point on the low-mag image and one on
the high-mag image and have that correspondence drive the crop directly,
bypassing registration entirely. This is the same anchor-point idea as the
MATLAB reference script (`MATLAB files/crop_images_from_point_v3 1 1.m`,
`ginput(1)` on each image in turn) -- geometry.compute_crop_box already
generalizes that script's formula to an arbitrary anchor-point
correspondence (the automated path just always happens to pass
anchor_x_high=0, anchor_y_high=0), so this module supplies human-chosen
anchor coordinates in place of registration's own answer and reuses the
same crop-box math, bounds check, and crop-writing code as the rest of the
pipeline.

Coordinate handoff: the browser reports a click as a position within the
image element's own on-screen display box (from getBoundingClientRect()),
not a source-image pixel. `scale_click_to_source` converts using the
display box's OWN reported width/height -- never a hardcoded constant --
because CSS (e.g. width:100% on a grid column) can stretch the
server-resized preview image further than its intrinsic size.
"""
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from magniprep.chaining import ChainConfig
from magniprep.config import PipelineConfig
from magniprep.cropper import crop_filename, write_padded_crop
from magniprep.discovery import Sample
from magniprep.object_paths import REGISTRY_FILENAME, resolve_sample, sample_root
from magniprep.geometry import BoundaryCheckResult, CropBox, check_bounds, clip_box, compute_crop_box, matlab_round
from magniprep.imaging import load_grayscale
from magniprep.manifest import ManifestRecord, pair_output_dir, patch_manifest_record, read_manifest_json
from magniprep.pipeline import resolve_high_image
from magniprep.registration import RegistrationConfig
from magniprep.review_store import ReviewItem, load_review_queue, read_latest_decisions, save_review


# A manual anchor may overhang the low-mag frame (the tile really can extend
# past it); the in-frame part is cropped as long as at least this fraction
# of the tile is inside. Below it there is too little to be a useful crop.
MIN_PARTIAL_VISIBLE_FRACTION = 0.10


def _safe_resolve_relative(base: Path, relative: str) -> Path:
    """Joins `relative` onto `base` and confirms the resolved result stays
    inside `base` -- defense in depth against a corrupted/hand-edited
    manifest.json (review_store's own docstring treats this as a real
    scenario: "a partial append from a killed process... or a manual
    edit"), matching review_app.py's identically-named helper for the same
    two fields (item.low_image/high_image) on the GET-image code path.
    Raises ValueError rather than silently reading outside `base`."""
    base = base.resolve()
    candidate = (base / relative).resolve()
    if not candidate.is_relative_to(base):
        raise ValueError(f"path {relative!r} escapes {base}")
    return candidate


def scale_click_to_source(
    display_x: float, display_y: float, display_width: float, display_height: float,
    source_width: int, source_height: int,
) -> tuple[float, float]:
    """Converts a browser-reported click position, expressed within the
    displayed image's own box, to source-image pixel coordinates. Both
    axes are scaled independently since the display box's aspect ratio is
    not guaranteed to match the source image's."""
    if display_width <= 0 or display_height <= 0:
        raise ValueError(
            f"display_width/display_height must be positive, got {display_width}x{display_height}"
        )
    scale_x = source_width / display_width
    scale_y = source_height / display_height
    return display_x * scale_x, display_y * scale_y


@dataclass(frozen=True)
class ManualAnchorRequest:
    """Two click positions, each in its own image's on-screen display box."""

    low_click_x: float
    low_click_y: float
    low_display_width: float
    low_display_height: float
    high_click_x: float
    high_click_y: float
    high_display_width: float
    high_display_height: float


@dataclass(frozen=True)
class ManualPlacementRequest:
    """Unit Q: the operator dragged the scaled high-mag tile over the
    low-mag image. The tile origin in low-mag SOURCE pixels (may be negative
    or past the far edge when the tile overhangs the frame)."""

    x_min: float
    y_min: float


AnchorRequest = ManualAnchorRequest | ManualPlacementRequest


def _find_existing_record(manifest_path: Path, item: ReviewItem) -> ManifestRecord:
    for record in read_manifest_json(manifest_path):
        if (record.sample, record.low_mag, record.high_mag, record.high_image) == (
            item.sample, item.low_mag, item.high_mag, item.high_image,
        ):
            return record
    raise ValueError(
        f"no existing manifest record for {item.sample}/{item.low_mag}x/{item.high_mag}x/"
        f"{item.high_image} at {manifest_path}"
    )


def _compute_anchor_box(
    item: ReviewItem, request: AnchorRequest, input_root: Path,
) -> tuple[np.ndarray, CropBox, BoundaryCheckResult]:
    """Shared by apply_manual_anchor and preview_manual_anchor so the live
    preview can never disagree with what Apply will actually do. Reads the
    two source images; writes nothing."""
    if item.low_image is None:
        raise ValueError(
            f"cannot manually anchor {item.pair_key}: no low-mag image is associated with this pair"
        )

    low_img = load_grayscale(_safe_resolve_relative(input_root, item.low_image))
    high_img = load_grayscale(_safe_resolve_relative(input_root, item.high_image))
    low_h, low_w = low_img.shape[:2]
    high_h, high_w = high_img.shape[:2]

    scale = item.low_mag / item.high_mag
    if isinstance(request, ManualPlacementRequest):
        x_min, y_min = matlab_round(request.x_min), matlab_round(request.y_min)
        box = CropBox(
            x_min=x_min, y_min=y_min,
            x_max=x_min + matlab_round(high_w * scale) - 1, y_max=y_min + matlab_round(high_h * scale) - 1,
        )
        return low_img, box, check_bounds(box, low_w, low_h)

    anchor_x_low, anchor_y_low = scale_click_to_source(
        request.low_click_x, request.low_click_y,
        request.low_display_width, request.low_display_height,
        low_w, low_h,
    )
    anchor_x_high, anchor_y_high = scale_click_to_source(
        request.high_click_x, request.high_click_y,
        request.high_display_width, request.high_display_height,
        high_w, high_h,
    )

    box = compute_crop_box(
        scale=scale,
        anchor_x_low=anchor_x_low, anchor_y_low=anchor_y_low,
        anchor_x_high=anchor_x_high, anchor_y_high=anchor_y_high,
        high_w=high_w, high_h=high_h,
    )
    return low_img, box, check_bounds(box, low_w, low_h)


@dataclass(frozen=True)
class AnchorPreview:
    """What a click pair would produce, without writing anything. The
    overflow fields are how many pixels the box sticks out past each low-mag
    image edge (0 when it doesn't). `visible_box` is the in-frame part of
    the box (None when nothing overlaps) and `visible_fraction` its share of
    the full box's area; `applicable` says whether Apply would accept it."""

    box: CropBox
    in_bounds: bool
    low_width: int
    low_height: int
    overflow_left: int
    overflow_top: int
    overflow_right: int
    overflow_bottom: int
    visible_box: CropBox | None
    visible_fraction: float
    applicable: bool


def _box_area(box: CropBox) -> int:
    return (box.x_max - box.x_min + 1) * (box.y_max - box.y_min + 1)


def _visible_part(box: CropBox, bounds: BoundaryCheckResult) -> tuple[CropBox | None, float, bool]:
    visible = clip_box(box, bounds.image_width, bounds.image_height)
    fraction = _box_area(visible) / _box_area(box) if visible is not None else 0.0
    return visible, fraction, visible is not None and fraction >= MIN_PARTIAL_VISIBLE_FRACTION


def preview_manual_anchor(
    item: ReviewItem, request: AnchorRequest, input_root: Path,
) -> AnchorPreview:
    """Read-only counterpart to apply_manual_anchor: same box math, same
    visibility rule, no crop file, manifest patch, or decision. Raises
    ValueError only for an item that cannot be anchored at all; a box that
    overhangs is a normal, informative result, not an error."""
    _, box, bounds = _compute_anchor_box(item, request, Path(input_root))
    visible, fraction, applicable = _visible_part(box, bounds)
    return AnchorPreview(
        box=box, in_bounds=bounds.in_bounds,
        low_width=bounds.image_width, low_height=bounds.image_height,
        overflow_left=max(0, -box.x_min), overflow_top=max(0, -box.y_min),
        overflow_right=max(0, box.x_max - (bounds.image_width - 1)),
        overflow_bottom=max(0, box.y_max - (bounds.image_height - 1)),
        visible_box=visible, visible_fraction=fraction, applicable=applicable,
    )


def describe_overflow(box: CropBox, bounds: BoundaryCheckResult) -> str:
    sides = (
        ("left", -box.x_min), ("top", -box.y_min),
        ("right", box.x_max - (bounds.image_width - 1)), ("bottom", box.y_max - (bounds.image_height - 1)),
    )
    return ", ".join(f"{px}px past the {side} edge" for side, px in sides if px > 0)


def apply_manual_anchor(
    item: ReviewItem,
    request: AnchorRequest,
    input_root: Path,
    output_root: Path,
    decisions_path: Path,
    run_id: str,
    pipeline_version: str,
    actor: str = "human",
    background_fill_value: int = 255,
) -> ManifestRecord:
    """Crops `item`'s low-mag image at the box implied by the two clicks in
    `request`, patches the pair's manifest record in place, and records an
    "accept" decision (a human who has just hand-placed the crop has
    already made the accept/reject call implicitly -- there is nothing
    left to separately review). Raises ValueError, writing nothing, if
    `item` has no low-mag image or if the resulting box falls outside the
    low-mag image's bounds.

    Unit U: the crop written is always the box's FULL intended size, not
    just the part inside the low-mag frame -- an overhang (anchor placed
    close enough to the edge that the tile legitimately extends past it) is
    filled with `background_fill_value` rather than shrinking the output,
    so the low-mag crop and the real high-mag capture reviewed beside it
    cover the same field of view. `_visible_part`'s minimum-visible-
    fraction guard is unchanged -- it decides whether the anchor is
    trustworthy at all, not how much of the box gets written.
    """
    input_root = Path(input_root)
    output_root = Path(output_root)

    low_img, intended, bounds = _compute_anchor_box(item, request, input_root)
    _visible, fraction, applicable = _visible_part(intended, bounds)
    if not applicable:
        raise ValueError(
            f"manual anchor for {item.pair_key} leaves only {fraction:.0%} of the tile inside the "
            f"{bounds.image_width}x{bounds.image_height} low-mag image (box {intended}); "
            f"at least {MIN_PARTIAL_VISIBLE_FRACTION:.0%} must be visible"
        )
    is_partial = not bounds.in_bounds
    reason = "manually anchored by operator"
    if is_partial:
        reason += f" (partial crop: tile is {describe_overflow(intended, bounds)}; only {fraction:.0%} is inside the frame)"
    scale = item.low_mag / item.high_mag

    pair_dir = pair_output_dir(output_root, item.sample, item.low_mag, item.high_mag)
    manifest_path = pair_dir / "manifest.json"
    existing = _find_existing_record(manifest_path, item)

    filename = crop_filename(
        high_stem=Path(item.high_image).stem,
        low_stem=Path(item.low_image).stem,
        low_ext=Path(item.low_image).suffix,
    )
    crop_path = pair_dir / "crops" / filename
    write_padded_crop(low_img, intended, crop_path, fill_value=background_fill_value)

    updated = replace(
        existing,
        low_image=item.low_image,
        status="matched",
        crop_box=intended,
        scale=scale,
        confidence=None,
        confidence_threshold_used=None,
        registration_method="manual_anchor",
        reason=reason,
        intended_box=intended if is_partial else None,
        output_crop_path=str(crop_path),
        run_id=run_id,
        pipeline_version=pipeline_version,
        # Verification results describe the automatic match this override
        # replaces; leaving them would show stale "disagree"/out-of-frame
        # flags on a crop a human just placed.
        out_of_frame_overhang_x=None, out_of_frame_overhang_y=None,
        sift_agreement=None, sift_dx=None, sift_dy=None, sift_inliers=None, sift_scale_ratio=None,
    )
    patch_manifest_record(manifest_path, updated)

    reviewed_item = ReviewItem(
        pair_key=item.pair_key, sample=item.sample, low_mag=item.low_mag, high_mag=item.high_mag,
        high_image=item.high_image, low_image=item.low_image,
        output_crop_path=str(crop_path), crop_box=intended, confidence=None,
        status="matched", reason=reason, run_id=run_id,
    )
    save_review(decisions_path, reviewed_item, decision="accept", notes="manually anchored crop", actor=actor)

    return updated


@dataclass(frozen=True)
class ReprocessOutcome:
    """One pair's result from a reprocess-flagged-pairs run.

    `changed` compares the new manifest record against the one it
    replaced (status, crop_box, confidence, low_image, registration_method,
    chain_hops, chain_intermediate_images, reason -- everything except the
    run-scoped run_id/confidence_threshold_used, which differ on every run
    even when nothing else does). Registration is deterministic (no
    randomness, no adaptive state), so reprocessing a pair whose inputs
    haven't changed since the last run will reliably come back
    changed=False -- the expected common case, not a bug. Surfacing that
    explicitly is the point: silently treating an unchanged re-run as a
    fresh pending result is exactly the infinite-regenerate-loop confusion
    this feature exists to resolve.
    """

    pair_key: str
    sample: str
    high_image: str
    changed: bool
    new_record: ManifestRecord | None
    # None on success. Set (and new_record left None, changed False) when
    # this pair could not be reprocessed at all -- e.g. its sample's input
    # directory is gone, its high-mag image is unreadable, or its manifest
    # identity no longer matches anything on disk (a pair dir rewritten by
    # a newer run out from under this reprocess). Also logged to stderr at
    # the point of failure, matching review_store.read_decision_history's
    # own "report, don't silently drop" convention for a bad record.
    error: str | None = None


def _records_differ(old: ManifestRecord, new: ManifestRecord) -> bool:
    fields = (
        "status", "crop_box", "confidence", "low_image", "registration_method",
        "chain_hops", "chain_intermediate_images", "reason",
    )
    return any(getattr(old, f) != getattr(new, f) for f in fields)


def _load_images_by_level(sample: Sample, input_root: Path) -> dict[int, dict[str, np.ndarray]]:
    """Mirrors pipeline.run_sample's own image-loading loop -- reprocessing
    even a single pair needs every image at every level for the sample,
    since candidate selection (pipeline.select_low_mag_candidate) considers
    every low-mag image at that level, not just the one the original run
    happened to pick."""
    images_by_level: dict[int, dict[str, np.ndarray]] = {}
    for level in sample.levels:
        images_by_level[level.magnification] = {}
        for discovered in level.images:
            relative_to_sample = discovered.relative_path[len(sample.name) + 1 :]
            try:
                images_by_level[level.magnification][relative_to_sample] = load_grayscale(
                    input_root / discovered.relative_path
                )
            except (FileNotFoundError, ValueError):
                # Same per-image tolerance as run_sample: one unreadable
                # image narrows the candidate pool for this reprocess, it
                # doesn't abort it.
                continue
    return images_by_level


def reprocess_flagged_pairs(
    output_root: Path,
    input_root: Path,
    decisions_path: Path,
    config: PipelineConfig,
    registration_config: RegistrationConfig,
    chain_config: ChainConfig,
    run_id: str,
    sample: str | None = None,
) -> list[ReprocessOutcome]:
    """Re-runs registration for every review item whose LATEST decision is
    "regenerate" -- explicitly excluding "manual_needed" pairs (those stay
    untouched until re-flagged, per the stakeholder's own stated scoping)
    and pairs with no decision or an "accept" decision. Groups flagged
    pairs by sample so each sample's images are loaded once and reused
    across every flagged pair within it.

    Does not touch decisions_path: a decision is a record of what a human
    (or a manual-anchor override) reviewed, and reprocessing produces a
    new candidate result for a human to look at, not a review of it. The
    "regenerate" decision stays in the append-only history unless and
    until a new decision is recorded against the same pair_key.
    """
    input_root = Path(input_root)
    output_root = Path(output_root)

    items = load_review_queue(output_root)
    latest = read_latest_decisions(decisions_path)
    flagged = [
        item for item in items
        if (sample is None or item.sample == sample)
        and latest.get(item.pair_key) and latest[item.pair_key].decision == "regenerate"
    ]
    if not flagged:
        return []

    flagged_by_sample: dict[str, list[ReviewItem]] = {}
    for item in flagged:
        flagged_by_sample.setdefault(item.sample, []).append(item)

    outcomes: list[ReprocessOutcome] = []

    def _failed(item: ReviewItem, message: str) -> ReprocessOutcome:
        print(f"[review_actions] reprocess failed for {item.pair_key} ({item.sample}/{item.high_image}): "
              f"{message}", file=sys.stderr)
        return ReprocessOutcome(
            pair_key=item.pair_key, sample=item.sample, high_image=item.high_image,
            changed=False, new_record=None, error=message,
        )

    registry_path = decisions_path.parent / REGISTRY_FILENAME
    for sample_name, sample_items in flagged_by_sample.items():
        sample = resolve_sample(input_root, sample_name, registry_path)
        if sample is None:
            for item in sample_items:
                outcomes.append(_failed(
                    item, f"sample directory not found under input_root {input_root} or in {registry_path}"
                ))
            continue
        images_by_level = _load_images_by_level(sample, sample_root(input_root, sample_name, registry_path))

        for item in sample_items:
            # Per-pair isolation, matching pipeline.run_sample's own
            # tolerance for the identical resolve_high_image call: one bad
            # pair (a stale manifest identity, an unreadable image, a
            # write failure) must not lose the outcome -- and the
            # loop-prevention auto-mark -- for every OTHER flagged pair in
            # this batch.
            try:
                manifest_path = (
                    pair_output_dir(output_root, item.sample, item.low_mag, item.high_mag) / "manifest.json"
                )
                old_record = _find_existing_record(manifest_path, item)

                high_path = item.high_image[len(item.sample) + 1 :]
                high_img = images_by_level.get(item.high_mag, {}).get(high_path)
                if high_img is None:
                    raise ValueError(f"high-mag image {item.high_image} is unreadable or missing")

                new_record = resolve_high_image(
                    sample_name, item.low_mag, item.high_mag, high_path, high_img, images_by_level,
                    output_root, config, registration_config, chain_config, run_id,
                )
                # The layout suggestion depends only on the inputs, not on this
                # pair's registration, so a single-pair reprocess keeps it.
                new_record = replace(
                    new_record, layout_x=old_record.layout_x, layout_y=old_record.layout_y,
                    layout_agreeing_tiles=old_record.layout_agreeing_tiles,
                )
                patch_manifest_record(manifest_path, new_record)
            except Exception as exc:  # noqa: BLE001 - see pipeline.run_sample's identical rationale
                outcomes.append(_failed(item, f"{type(exc).__name__}: {exc}"))
                continue
            outcomes.append(ReprocessOutcome(
                pair_key=item.pair_key, sample=item.sample, high_image=item.high_image,
                changed=_records_differ(old_record, new_record), new_record=new_record,
            ))

    return outcomes
