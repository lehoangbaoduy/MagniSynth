"""Incremental analysis: add an object's new images to its existing results
(upload_features_PRD §6.8, UP-FR28-32; spec MAGNI-DOM-012).

`run_sample` rewrites every manifest of an object, which would replace manual
anchors. This analyses only the images no manifest refers to yet and APPENDS
their records: every existing record is written back with the same values in
the same order, except the layout suggestion fields, which are refreshed for
the whole object (UP-FR30). Crops, anchors and review decisions are never
touched (UP-NFR1).

A new image at level H is paired with every lower level present, using every
image at that level (existing and new) as a candidate. Existing pairs are not
reconsidered against new parent images; that is the accepted limitation in
UP-FR32.

Registration runs without the write lock, since it can take minutes. The lock
is held only for the short re-read, merge and write at the end, which
re-checks what is referenced, so a record that appeared in the meantime is
never duplicated. Every merged manifest is computed before the first one is
written, and each write is atomic, so a failure cannot leave an image recorded
in some pair directories but not others.

A new image whose stem matches another image at its level gets an `error`
record instead of being analysed: crop file names are built from the stem
(cropper.crop_filename), so its crop would overwrite the other image's.
"""
from collections import Counter
from pathlib import Path

from magniprep.chaining import ChainConfig
from magniprep.config import PipelineConfig
from magniprep.discovery import Sample
from magniprep.file_lock import output_write_lock
from magniprep.layout_stage import attach_from_layouts, compute_sample_layouts
from magniprep.manifest import (
    ManifestRecord,
    pair_output_dir,
    read_manifest_json,
    write_debug_log_jsonl,
    write_manifest_csv,
    write_manifest_json,
)
from magniprep.object_state import has_results, object_references
from magniprep.pipeline import level_scoped_record, load_sample_images, records_for_pair, resolve_or_error
from magniprep.registration import RegistrationConfig


def run_sample_incremental(
    sample: Sample,
    input_root: Path,
    output_root: Path,
    config: PipelineConfig,
    registration_config: RegistrationConfig,
    chain_config: ChainConfig,
    run_id: str,
) -> list[ManifestRecord]:
    """The records added for `sample`'s new images; [] (and nothing written)
    when there are none. Raises ValueError when the object has no results yet,
    and ManifestUnreadableError when its results cannot be read: guessing which
    images are new from damaged manifests could duplicate or lose records."""
    output_root = Path(output_root)
    if not has_results(output_root, sample.name):
        raise ValueError(f"{sample.name} has no results to add to; run the full analysis first")
    referenced = object_references(output_root, sample.name)
    if not sample.levels:
        return []
    lowest = min(level.magnification for level in sample.levels)
    new_images = [
        (level.magnification, image) for level in sample.levels for image in level.images
        if image.relative_path not in referenced and level.magnification > lowest
    ]
    new_excluded = [ex for ex in sample.excluded if ex.relative_path not in referenced]
    if not new_images and not new_excluded:
        return []

    images_by_level, load_errors = load_sample_images(sample, input_root, config, run_id)
    new_paths = {image.relative_path for _, image in new_images}
    records = [r for r in load_errors if r.high_image in new_paths]
    records += [
        level_scoped_record(
            sample.name, ex.magnification, ex.relative_path, "excluded_input", ex.reason, config, run_id,
        )
        for ex in new_excluded
    ]
    present_levels = sorted(mag for mag, images in images_by_level.items() if images)
    prefix = len(sample.name) + 1
    stems = Counter(
        (level.magnification, Path(image.relative_path).stem.casefold())
        for level in sample.levels for image in level.images
    )
    for high_mag, image in new_images:
        high_path = image.relative_path[prefix:]
        stem = Path(high_path).stem
        if stems[(high_mag, stem.casefold())] > 1:
            records.append(level_scoped_record(
                sample.name, high_mag, image.relative_path, "error",
                f"another {high_mag}x image is also named '{stem}'; rename one so their crops cannot overwrite "
                "each other", config, run_id,
            ))
            continue
        high_img = images_by_level[high_mag].get(high_path)
        if high_img is None:  # failed to load: its error record is already in `records`
            continue
        for low_mag in (mag for mag in present_levels if mag < high_mag):
            records.append(resolve_or_error(
                sample.name, low_mag, high_mag, high_path, high_img, images_by_level,
                output_root, config, registration_config, chain_config, run_id,
            ))

    layouts = compute_sample_layouts(sample.name, images_by_level, config.layout)
    with output_write_lock(output_root):
        return _append(sample.name, records, images_by_level.keys(), layouts, output_root, run_id)


def _append(name, records, levels, layouts, output_root: Path, run_id: str) -> list[ManifestRecord]:
    referenced = object_references(output_root, name)  # re-read under the lock
    records = [r for r in records if r.high_image not in referenced]
    if not records:
        return []
    if layouts is not None:
        records = attach_from_layouts(records, name, *layouts)
    levels = sorted(levels)
    changed = []
    for low_mag in levels:
        for high_mag in (mag for mag in levels if mag > low_mag):
            path = pair_output_dir(output_root, name, low_mag, high_mag) / "manifest.json"
            existing = read_manifest_json(path) if path.is_file() else []
            merged = existing + records_for_pair(records, low_mag, high_mag)
            if layouts is not None:
                merged = attach_from_layouts(merged, name, *layouts)
            if merged != existing:
                changed.append((path, merged))
    for path, merged in changed:
        write_manifest_json(merged, path)
        write_manifest_csv(merged, path.with_name("manifest_summary.csv"))
    write_debug_log_jsonl(records, output_root / name / f"debug_log_{run_id}.jsonl")
    return records
