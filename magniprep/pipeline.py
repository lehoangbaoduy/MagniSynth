"""Pipeline orchestration: discovery -> chaining/registration -> geometry
-> cropper -> manifest (spec MAGNI-DOM-005, FR2/FR3/FR6/FR7/FR11).

Open design question the plan did not address, resolved here and flagged
for the record: Unit D's chaining.py already flagged that a sample can
have multiple images at an INTERMEDIATE magnification level, deferring
candidate selection to this module. Real sample data confirms the SAME
problem exists for plain ADJACENT pairs whenever the low-mag side of the
pair isn't the sample's single 5x image (e.g. a (10x, 20x) pair, where the
sample can have many 10x captures) — every level above 5x can have
multiple tiled captures, so "which low-mag image is THIS high-mag image's
parent" is a real question for adjacent pairs too, not just chaining.
`select_low_mag_candidate` below is therefore a single, general function
used both directly (adjacent pairs) and recursively (picking each
intermediate image in a chain, from the high-mag end down to the low-mag
end) — chaining.py's own resolve_skip_level_pair still only ever receives
ONE already-chosen image per level, per its own documented scope.

Performance note (see progress doc for the measured numbers): candidate
selection means every high-mag image can require one register() call per
low-mag candidate at that pair's level — for a level with many captures
this is real, non-trivial cost (NFR3 governs the pyramid search's own
internal cost, not this). Not optimized further here (e.g. via the
plan's disabled-by-default raster-order soft prior) — that optimization is
explicitly deferred in the plan to after Phase 7's real-data validation,
and speculatively building it now would be exactly the kind of
premature-generality this project's own coding-style rules warn against.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from magniprep.chaining import (
    ChainConfig,
    intermediate_levels,
    resolve_skip_level_pair,
)
from magniprep.config import PipelineConfig
from magniprep.cropper import crop_filename, write_crop, write_padded_crop
from magniprep.discovery import Sample
from magniprep.file_lock import output_write_lock
from magniprep.geometry import CropBox, check_bounds, compute_crop_box
from magniprep.imaging import load_grayscale
from magniprep.manifest import (
    ManifestRecord,
    RunSummary,
    pair_output_dir,
    summarize,
    write_debug_log_jsonl,
    write_manifest_csv,
    write_manifest_json,
)
from magniprep.registration import (
    CONFIDENCE_EPSILON,
    RegistrationConfig,
    RegistrationResult,
    register,
)
from magniprep.layout_stage import attach_sample_layout
from magniprep.verification import OutOfFrameResult, detect_out_of_frame, sift_cross_check


@dataclass(frozen=True)
class BatchResult:
    records: tuple[ManifestRecord, ...]
    run_summary: RunSummary
    failed_samples: tuple[str, ...] = field(default_factory=tuple)


def select_low_mag_candidate(
    high_img: np.ndarray,
    candidates: dict[str, np.ndarray],
    scale: float,
    registration_config: RegistrationConfig,
    candidate_confidence_floor: float,
) -> tuple[str, RegistrationResult] | None:
    """Registers `high_img` against every candidate low-mag image and
    returns the (path, RegistrationResult) of whichever scores highest by
    `peak_best`, provided the winner is a genuine (non-tied) best relative
    to the runner-up: winner.peak_best / runner_up.peak_best must exceed
    `candidate_confidence_floor`. Returns None when `candidates` is empty
    or when there's no clear winner — see module docstring for why this
    generalizes chaining.py's own intermediate-selection question to every
    non-5x magnification level."""
    if not candidates:
        return None
    scored = [(path, register(img, high_img, scale, registration_config)) for path, img in candidates.items()]
    scored.sort(key=lambda item: item[1].peak_best, reverse=True)
    if len(scored) == 1:
        return scored[0]
    winner_path, winner_result = scored[0]
    _, runner_up_result = scored[1]
    ratio = winner_result.peak_best / max(runner_up_result.peak_best, CONFIDENCE_EPSILON)
    if ratio <= candidate_confidence_floor:
        return None
    return winner_path, winner_result


def determine_status(
    confidence: float, peak_at_final: float | None, box_in_bounds: bool, config: PipelineConfig,
    out_of_frame: bool = False,
) -> tuple[str, str | None]:
    """Per plan §6's status precedence: no_plausible_match (absolute-floor
    gate) is checked before out_of_frame (Unit K: the tile itself extends
    past the low-mag frame, so no valid crop exists), which is checked
    before boundary validity, which is checked before the confidence gate —
    an out-of-bounds box computed from a genuinely implausible match is
    still most usefully reported as no_plausible_match, and a well-
    correlated match that happens to fall out of bounds is still most
    usefully reported as out-of-bounds rather than conflated with a routine
    low-confidence skip."""
    if peak_at_final is not None and peak_at_final < config.no_plausible_match_floor:
        return "no_plausible_match", (
            f"peak_at_final={peak_at_final:.3f} below no_plausible_match_floor={config.no_plausible_match_floor}"
        )
    if out_of_frame:
        return "out_of_frame", (
            "the high-mag tile extends past the low-mag frame, so no valid in-bounds crop exists "
            "(the in-bounds match is pinned to the frame edge and would be a different region)"
        )
    if not box_in_bounds:
        return "skipped_out_of_bounds", "computed crop box falls outside the low-mag image bounds"
    if config.default_to_manual_review:
        return "skipped_low_confidence", (
            "routed to manual review by default; no validated automatic-accept confidence "
            "threshold exists (see Unit C/D progress doc findings)"
        )
    if confidence < config.confidence_threshold:
        return "skipped_low_confidence", f"confidence={confidence:.3f} below threshold={config.confidence_threshold}"
    return "matched", None


def _select_chain_images(
    high_img: np.ndarray,
    high_mag: int,
    low_mag: int,
    images_by_level: dict[int, dict[str, np.ndarray]],
    registration_config: RegistrationConfig,
    candidate_confidence_floor: float,
) -> tuple[dict[int, np.ndarray], dict[int, str]]:
    """Walks down from high_mag to low_mag through the intermediate
    LEVELS, selecting the best-matching candidate at each intermediate
    level for the previously-selected image one level up. Stops (leaving
    remaining levels unselected) as soon as a level has no confident
    candidate — chaining.resolve_skip_level_pair's own "all intermediates
    must be present" check then correctly falls back to direct, rather
    than this module needing to special-case a partial chain."""
    images_for_chain: dict[int, np.ndarray] = {}
    selected_paths: dict[int, str] = {}
    current_img, current_mag = high_img, high_mag
    for level in reversed(intermediate_levels(low_mag, high_mag)):
        candidates = images_by_level.get(level, {})
        selection = select_low_mag_candidate(
            current_img, candidates, level / current_mag, registration_config, candidate_confidence_floor
        )
        if selection is None:
            break
        path, _ = selection
        images_for_chain[level] = candidates[path]
        selected_paths[level] = path
        current_img, current_mag = candidates[path], level
    return images_for_chain, selected_paths


def resolve_high_image(
    sample_name: str,
    low_mag: int,
    high_mag: int,
    high_path: str,
    high_img: np.ndarray,
    images_by_level: dict[int, dict[str, np.ndarray]],
    output_root: Path,
    config: PipelineConfig,
    registration_config: RegistrationConfig,
    chain_config: ChainConfig,
    run_id: str,
) -> ManifestRecord:
    """Resolves ONE (low_mag, high_mag, specific high-mag image) pair for a
    sample into a manifest record: selects the low-mag candidate, registers
    (directly for adjacent pairs, via chaining.resolve_skip_level_pair for
    skip-level pairs), determines status, and writes a crop if matched."""
    is_adjacent = not intermediate_levels(low_mag, high_mag)
    common = dict(
        sample=sample_name, low_mag=low_mag, high_mag=high_mag,
        high_image=f"{sample_name}/{high_path}",
        scale=low_mag / high_mag,
        # Only a genuine number when it was actually used to decide the
        # outcome (config.default_to_manual_review=False) -- per plan §7
        # this field is meant as an audit trail of the threshold actually
        # applied, not the placeholder value that sits unused otherwise.
        confidence_threshold_used=None if config.default_to_manual_review else config.confidence_threshold,
        run_id=run_id, pipeline_version=config.pipeline_version,
    )

    low_candidates = images_by_level.get(low_mag, {})
    selection = select_low_mag_candidate(
        high_img, low_candidates, low_mag / high_mag, registration_config, config.candidate_confidence_floor
    )
    if selection is None:
        return ManifestRecord(
            **common, low_image=None, confidence=None,
            pair_kind="adjacent" if is_adjacent else "skip_level_direct",
            status="error", crop_box=None, registration_method=None, chain_hops=(), chain_intermediate_images=(),
            reason=f"no confident low-mag candidate found at {low_mag}x for this sample", output_crop_path=None,
        )
    low_path, low_direct_result = selection
    low_img = low_candidates[low_path]
    common["low_image"] = f"{sample_name}/{low_path}"

    if is_adjacent:
        pair_kind = "adjacent"
        x_min, y_min, confidence, peak_at_final = (
            low_direct_result.x_min, low_direct_result.y_min,
            low_direct_result.confidence, low_direct_result.peak_at_final,
        )
        registration_method = low_direct_result.method
        chain_hops: tuple[str, ...] = ()
        chain_intermediate_images: tuple[str, ...] = ()
    else:
        chain_images, selected_paths = _select_chain_images(
            high_img, high_mag, low_mag, images_by_level, registration_config, config.candidate_confidence_floor
        )
        full_images = {low_mag: low_img, high_mag: high_img, **chain_images}
        chain_result = resolve_skip_level_pair(full_images, low_mag, high_mag, registration_config, chain_config)
        pair_kind = chain_result.pair_kind
        x_min, y_min, confidence = chain_result.x_min, chain_result.y_min, chain_result.confidence
        peak_at_final = None  # not tracked at the composed-chain level; per-hop values live in the chain's own hops
        registration_method = "chained" if pair_kind == "skip_level_chained" else "direct_fallback"
        chain_hops = chain_result.chain_hops
        # Only when the chain was actually used: _select_chain_images may
        # have already picked SOME intermediate candidates before hitting
        # a level with no confident match and bailing out, leaving a
        # partial selected_paths that resolve_skip_level_pair correctly
        # ignored in favor of a direct fallback -- recording those
        # partial, unused selections would falsely imply they contributed
        # to the crop.
        chain_intermediate_images = (
            tuple(f"{sample_name}/{selected_paths[level]}" for level in sorted(selected_paths))
            if pair_kind == "skip_level_chained" else ()
        )

    box = compute_crop_box(
        scale=low_mag / high_mag, anchor_x_low=x_min, anchor_y_low=y_min,
        anchor_x_high=0, anchor_y_high=0, high_w=high_img.shape[1], high_h=high_img.shape[0],
    )
    bounds = check_bounds(box, image_width=low_img.shape[1], image_height=low_img.shape[0])

    # Unit K verification. A box already out of bounds is reported as such;
    # out-of-frame detection is only meaningful for an in-bounds (clamped)
    # match. Both checks use the final position, including a composed chain's.
    nominal_scale = low_mag / high_mag
    out_of_frame = OutOfFrameResult(False, 0, 0)
    if bounds.in_bounds:
        out_of_frame = detect_out_of_frame(
            low_img, high_img, nominal_scale, x_min, y_min, peak_at_final, config.verification,
        )
    sift = sift_cross_check(low_img, high_img, nominal_scale, x_min, y_min, config.verification)
    status, reason = determine_status(
        confidence, peak_at_final, bounds.in_bounds, config, out_of_frame=out_of_frame.is_out_of_frame,
    )
    if status == "out_of_frame":
        reason = f"{reason}; estimated overhang (x, y) = ({out_of_frame.overhang_x}, {out_of_frame.overhang_y}) px"

    output_crop_path = None
    # Diagnostic default, per plan §5 step 6 / §6's table: an out-of-bounds
    # box is explicitly "logged with the invalid box for diagnostic
    # purposes" even when (for no_plausible_match) no crop is ever written
    # for it. Only a genuine `error` (no box was ever computed) has none.
    crop_box = box if status != "error" else None
    intended_box = None
    # Unit U (background padding): a box that legitimately extends past the
    # low-mag frame -- out_of_frame (the in-bounds match is the WRONG
    # region; the TRUE position is this same box shifted by the estimated
    # overhang) or skipped_out_of_bounds (the box itself already says so) --
    # still gets a crop: the full intended size, with config.background_
    # fill_value standing in for the part that doesn't exist, so the low-mag
    # crop and the real high-mag capture reviewed beside it cover the same
    # field of view. no_plausible_match is deliberately excluded: that
    # status means the match itself isn't trustworthy, independent of
    # geometry, so it keeps the old "no crop when out of bounds" behaviour
    # rather than risk masking a bad match behind a plausible-looking
    # padded image.
    if status != "error":
        low_stem = Path(low_path).stem
        high_stem = Path(high_path).stem
        low_ext = Path(low_path).suffix
        out_dir = pair_output_dir(output_root, sample_name, low_mag, high_mag) / "crops"
        out_path = out_dir / crop_filename(high_stem, low_stem, low_ext)
        if status == "out_of_frame":
            # Code review finding: `box.x_min` is only GUARANTEED to be
            # within `config.verification.clamp_tolerance_px` of the true
            # clamp boundary (see verification._clamp_side), not exactly
            # equal to it -- using it directly as the shift origin can be
            # off by up to that tolerance. The exact boundary each axis's
            # overhang was measured against is max_x/max_y (the largest
            # valid full-tile origin) on the clamped-high side, or 0 on the
            # clamped-low side; overhang_x/overhang_y's sign (see
            # OutOfFrameResult's docstring: positive = past right/bottom,
            # negative = past left/top) says which, and an axis with no
            # overhang (0) is left at its original clamped position.
            max_x = bounds.image_width - box.width
            max_y = bounds.image_height - box.height
            intended_x_min = (
                max_x + out_of_frame.overhang_x if out_of_frame.overhang_x > 0
                else out_of_frame.overhang_x if out_of_frame.overhang_x < 0
                else box.x_min
            )
            intended_y_min = (
                max_y + out_of_frame.overhang_y if out_of_frame.overhang_y > 0
                else out_of_frame.overhang_y if out_of_frame.overhang_y < 0
                else box.y_min
            )
            intended_box = CropBox(
                x_min=intended_x_min, y_min=intended_y_min,
                x_max=intended_x_min + box.width - 1, y_max=intended_y_min + box.height - 1,
            )
            # Security review finding: remove any crop left by an earlier run
            # BEFORE attempting the write, not after -- if write_padded_crop
            # then raises (e.g. a genuine disk-full/permission-denied
            # cv2.imwrite failure), a stale wrong-region crop must not
            # survive at this path for something that globs crops/ to find,
            # even though the manifest record correctly becomes status="error".
            out_path.unlink(missing_ok=True)
            write_padded_crop(low_img, intended_box, out_path, fill_value=config.background_fill_value)
            output_crop_path = str(out_path)
            crop_box = intended_box
        elif status == "skipped_out_of_bounds":
            intended_box = box
            out_path.unlink(missing_ok=True)
            write_padded_crop(low_img, box, out_path, fill_value=config.background_fill_value)
            output_crop_path = str(out_path)
        elif bounds.in_bounds:
            write_crop(low_img, box, out_path)
            output_crop_path = str(out_path)
        # else: no_plausible_match with an out-of-bounds box -- no crop,
        # matching the pre-Unit-U behaviour for this status exactly.

    return ManifestRecord(
        **common, pair_kind=pair_kind, status=status, confidence=confidence,
        crop_box=crop_box,
        registration_method=registration_method, chain_hops=chain_hops,
        chain_intermediate_images=chain_intermediate_images, reason=reason, output_crop_path=output_crop_path,
        intended_box=intended_box,
        out_of_frame_overhang_x=out_of_frame.overhang_x if status == "out_of_frame" else None,
        out_of_frame_overhang_y=out_of_frame.overhang_y if status == "out_of_frame" else None,
        sift_agreement=sift.agreement, sift_dx=sift.dx, sift_dy=sift.dy,
        sift_inliers=sift.inliers, sift_scale_ratio=sift.scale_ratio,
    )


def run_sample(
    sample: Sample,
    input_root: Path,
    output_root: Path,
    config: PipelineConfig,
    registration_config: RegistrationConfig,
    chain_config: ChainConfig,
    run_id: str,
) -> list[ManifestRecord]:
    """Resolves every requested magnification pair for one sample (every
    combination of levels actually present, adjacent and skip-level
    alike), for every high-mag image at each level, into manifest records —
    including an `error` record for any image that fails to load, isolated
    to that single image rather than aborting the sample (plan §7's
    pair-level error handling)."""
    images_by_level, records = load_sample_images(sample, input_root, config, run_id)

    for excluded in sample.excluded:
        # FR9/§6: "!"-marked files are excluded from processing but still
        # recorded, as `excluded_input`, so the manifest accounts for
        # every discovered file, not just the ones that were registered.
        records.append(level_scoped_record(
            sample.name, excluded.magnification, excluded.relative_path, "excluded_input", excluded.reason,
            config, run_id,
        ))

    present_levels = sorted(mag for mag, imgs in images_by_level.items() if imgs)
    for i, low_mag in enumerate(present_levels):
        for high_mag in present_levels[i + 1 :]:
            for high_path, high_img in images_by_level[high_mag].items():
                records.append(resolve_or_error(
                    sample.name, low_mag, high_mag, high_path, high_img, images_by_level,
                    Path(output_root), config, registration_config, chain_config, run_id,
                ))

    # Unit O: suggest-only neighbour-tile layout positions, one pass per pair kind.
    records = attach_sample_layout(records, sample.name, images_by_level, config.layout)

    # `all_levels` (not just `present_levels`) so a level whose images are
    # ALL error/excluded_input (zero successfully-loaded images) still gets
    # its records persisted somewhere, per plan §7's "the manifest is the
    # audit trail; nothing lives only in a log line" -- a level-scoped
    # record has no pair of its own, so it's included in every pair-dir
    # that touches its magnification (deliberate duplication, not a bug:
    # each such dir genuinely was affected by that image).
    all_levels = sorted(images_by_level.keys())
    # upload_features_PRD UP-NFR6: the review app, refresh_layout and sync_apply
    # write these same manifests from other threads and processes.
    with output_write_lock(output_root):
        for low_mag in all_levels:
            for high_mag in all_levels:
                if low_mag >= high_mag:
                    continue
                pair_dir = pair_output_dir(output_root, sample.name, low_mag, high_mag)
                pair_records = records_for_pair(records, low_mag, high_mag)
                if pair_records:
                    write_manifest_json(pair_records, pair_dir / "manifest.json")
                    write_manifest_csv(pair_records, pair_dir / "manifest_summary.csv")

    return records


def level_scoped_record(
    sample_name: str, magnification: int, relative_path: str, status: str, reason: str,
    config: PipelineConfig, run_id: str,
) -> ManifestRecord:
    """No single image's magnification is itself a "pair", so these follow
    the low_mag==high_mag convention for a single-image-scoped outcome;
    `records_for_pair` fans each one out into every pair-dir touching that level."""
    return ManifestRecord(
        sample=sample_name, low_mag=magnification, high_mag=magnification,
        low_image=relative_path, high_image=relative_path,
        pair_kind="adjacent", status=status, crop_box=None, scale=1.0, confidence=None,
        confidence_threshold_used=None, registration_method=None, chain_hops=(),
        chain_intermediate_images=(), reason=reason, output_crop_path=None,
        run_id=run_id, pipeline_version=config.pipeline_version,
    )


def records_for_pair(records: list[ManifestRecord], low_mag: int, high_mag: int) -> list[ManifestRecord]:
    """The records that belong in the `low_mag`x_to_`high_mag`x manifest."""
    return [
        r for r in records
        if (r.low_mag == low_mag and r.high_mag == high_mag)
        or (r.low_mag == r.high_mag and r.low_mag in (low_mag, high_mag))
    ]


def load_sample_images(
    sample: Sample, input_root: Path, config: PipelineConfig, run_id: str,
) -> tuple[dict[int, dict[str, np.ndarray]], list[ManifestRecord]]:
    """Every image of every level, keyed by path relative to the sample, plus
    an `error` record for each one that fails to load."""
    input_root = Path(input_root)
    images_by_level: dict[int, dict[str, np.ndarray]] = {}
    errors: list[ManifestRecord] = []
    for level in sample.levels:
        images_by_level[level.magnification] = {}
        for discovered in level.images:
            relative_to_sample = discovered.relative_path[len(sample.name) + 1 :]
            try:
                images_by_level[level.magnification][relative_to_sample] = load_grayscale(
                    input_root / discovered.relative_path
                )
            except (FileNotFoundError, ValueError) as exc:
                # Data-root-relative, like every other manifest path: reasons are shown to hosted visitors.
                reason = str(exc).replace(str(input_root / discovered.relative_path), discovered.relative_path)
                errors.append(level_scoped_record(
                    sample.name, level.magnification, discovered.relative_path, "error", reason, config, run_id,
                ))
    return images_by_level, errors


def resolve_or_error(
    sample_name: str, low_mag: int, high_mag: int, high_path: str, high_img: np.ndarray,
    images_by_level: dict[int, dict[str, np.ndarray]], output_root: Path, config: PipelineConfig,
    registration_config: RegistrationConfig, chain_config: ChainConfig, run_id: str,
) -> ManifestRecord:
    try:
        return resolve_high_image(
            sample_name, low_mag, high_mag, high_path, high_img, images_by_level,
            output_root, config, registration_config, chain_config, run_id,
        )
    except Exception as exc:  # noqa: BLE001 - per plan §7, a malformed/mismatched
        # pair fails that pair, not the whole sample (NFR6); every OTHER already-
        # resolved pair in this sample must still reach the manifest on disk. Only
        # a genuinely sample-wide failure (e.g. no recognized levels at all) is
        # allowed to abort the whole sample, via run_batch's own isolation.
        return ManifestRecord(
            sample=sample_name, low_mag=low_mag, high_mag=high_mag,
            low_image=None, high_image=f"{sample_name}/{high_path}",
            pair_kind="adjacent" if not intermediate_levels(low_mag, high_mag) else "skip_level_direct",
            status="error", crop_box=None, scale=low_mag / high_mag, confidence=None,
            confidence_threshold_used=None, registration_method=None, chain_hops=(),
            chain_intermediate_images=(), reason=f"{type(exc).__name__}: {exc}",
            output_crop_path=None, run_id=run_id, pipeline_version=config.pipeline_version,
        )


def run_batch(
    samples: list[Sample],
    input_root: Path,
    output_root: Path,
    config: PipelineConfig,
    registration_config: RegistrationConfig,
    chain_config: ChainConfig,
    run_id: str = "batch",
) -> BatchResult:
    """Runs every sample, isolating a sample-level catastrophic failure
    (plan §7: 'sample directory contains no recognized magnification
    levels at all' and similar) to that sample rather than aborting the
    whole batch."""
    all_records: list[ManifestRecord] = []
    failed_samples: list[str] = []
    for sample in samples:
        try:
            all_records.extend(
                run_sample(
                    sample, input_root=input_root, output_root=output_root, config=config,
                    registration_config=registration_config, chain_config=chain_config, run_id=run_id,
                )
            )
        except Exception:  # noqa: BLE001 - sample-level isolation is the explicit point here
            failed_samples.append(sample.name)

    write_debug_log_jsonl(all_records, Path(output_root) / f"debug_log_{run_id}.jsonl")

    return BatchResult(
        records=tuple(all_records), run_summary=summarize(all_records), failed_samples=tuple(failed_samples)
    )
