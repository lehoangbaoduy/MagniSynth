"""Add neighbour-tile layout suggestions to EXISTING manifests (Unit O).

    python -m magniprep.refresh_layout OUTPUT_ROOT INPUT_ROOT

A full pipeline re-run rewrites every manifest, which would replace your
manual-anchor records. This only sets `layout_x/layout_y/layout_agreeing_tiles`
and leaves every other field of every record exactly as it was, so the review
app can show layout badges (and start the drag overlay at the suggestion) on
data that already has anchors and decisions. Layout is computed once per
sample. Run it while the review app is idle: it rewrites manifest files with
the same read-then-write the app uses, without the app's lock.
"""
import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

from magniprep.discovery import find_sample
from magniprep.layout import LayoutConfig
from magniprep.layout_stage import attach_from_layouts, compute_sample_layouts
from magniprep.manifest import read_manifest_json, write_manifest_csv, write_manifest_json
from magniprep.object_paths import resolve_sample, sample_root
from magniprep.review_actions import _load_images_by_level


@dataclass(frozen=True)
class RefreshSummary:
    samples_laid_out: int
    records_updated: int


def refresh_layout(
    output_root: Path, input_root: Path, config: LayoutConfig = LayoutConfig(), registry_path: Path | None = None
) -> RefreshSummary:
    """`registry_path` resolves objects chosen via the review app's native
    folder picker, which may live outside `input_root` (spec MAGNI-DOM-008
    follow-up: reviews/external_objects.json next to the review decisions).
    Without it, only objects under `input_root` are found -- unchanged from
    before that feature existed."""
    output_root, input_root = Path(output_root), Path(input_root)
    by_sample: dict[str, list[Path]] = {}
    for manifest_path in sorted(output_root.glob("**/manifest.json")):
        name = manifest_path.parent.parent.relative_to(output_root).as_posix()
        by_sample.setdefault(name, []).append(manifest_path)
    laid_out_samples = 0
    updated = 0
    for name, manifest_paths in by_sample.items():
        sample = resolve_sample(input_root, name, registry_path) if registry_path else find_sample(input_root, name)
        if sample is None:
            print(f"[refresh_layout] {name}: not found under {input_root}, skipped", file=sys.stderr)
            continue
        sample_input_root = sample_root(input_root, name, registry_path) if registry_path else input_root
        computed = compute_sample_layouts(sample.name, _load_images_by_level(sample, sample_input_root), config)
        if computed is None:
            continue
        laid_out_samples += 1
        for manifest_path in manifest_paths:
            records = read_manifest_json(manifest_path)
            refreshed = attach_from_layouts(records, sample.name, *computed)
            if refreshed != records:
                write_manifest_json(refreshed, manifest_path)
                write_manifest_csv(refreshed, manifest_path.with_name("manifest_summary.csv"))
                updated += sum(1 for a, b in zip(records, refreshed) if a != b)
    return RefreshSummary(samples_laid_out=laid_out_samples, records_updated=updated)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Add layout suggestions to existing manifests")
    parser.add_argument("output_root", type=Path)
    parser.add_argument("input_root", type=Path)
    parser.add_argument(
        "--registry", type=Path, default=None,
        help="reviews/external_objects.json, to also resolve objects chosen via the native folder picker "
             "(outside input_root); defaults to none, matching pre-picker behaviour.",
    )
    args = parser.parse_args(argv)
    summary = refresh_layout(args.output_root, args.input_root, registry_path=args.registry)
    print(f"Laid out {summary.samples_laid_out} sample(s); updated {summary.records_updated} record(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
