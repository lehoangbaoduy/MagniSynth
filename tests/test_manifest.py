"""Tests for magniprep.manifest (spec MAGNI-DOM-005, FR7, NFR5).

Schema round-trip (write -> read -> equal) and CSV/JSON consistency, per
plan §9's stated unit-test list for this module.
"""
import csv
import json

import pytest

from magniprep.geometry import CropBox
from magniprep.manifest import (
    ManifestRecord,
    pair_output_dir,
    patch_manifest_record,
    read_manifest_json,
    summarize,
    write_manifest_csv,
    write_manifest_json,
)


def _matched_record(**overrides):
    defaults = dict(
        sample="Hydrilla Verticillata Leaf",
        low_mag=10,
        high_mag=20,
        low_image="Hydrilla Verticillata Leaf/10x/10x-1.tif",
        high_image="Hydrilla Verticillata Leaf/20x/20x-1.tif",
        pair_kind="adjacent",
        status="matched",
        crop_box=CropBox(x_min=166, y_min=1641, x_max=2725, y_max=3560),
        scale=0.5,
        confidence=1.07,
        confidence_threshold_used=None,
        registration_method="pyramid_ncc",
        chain_hops=(),
        chain_intermediate_images=(),
        reason=None,
        output_crop_path="output/Hydrilla Verticillata Leaf/10x_to_20x/crops/20x-1__crop_from_10x-1.tif",
        run_id="2026-09-18T00:00:00Z-testrun",
        pipeline_version="0.1.0",
    )
    defaults.update(overrides)
    return ManifestRecord(**defaults)


class TestManifestRecordRoundTrip:
    def test_single_record_round_trips_through_json(self, tmp_path):
        record = _matched_record()
        path = tmp_path / "manifest.json"
        write_manifest_json([record], path)
        loaded = read_manifest_json(path)
        assert loaded == [record]

    def test_multiple_records_including_null_fields_round_trip(self, tmp_path):
        skipped = _matched_record(
            status="skipped_low_confidence",
            crop_box=None,
            confidence=0.0,
            confidence_threshold_used=None,
            output_crop_path=None,
            reason="routed to manual review by default",
        )
        error_record = _matched_record(
            status="error",
            crop_box=None,
            confidence=None,
            registration_method=None,
            output_crop_path=None,
            reason="Could not decode image file",
        )
        path = tmp_path / "manifest.json"
        write_manifest_json([_matched_record(), skipped, error_record], path)
        loaded = read_manifest_json(path)
        assert loaded == [_matched_record(), skipped, error_record]

    def test_json_uses_plan_schema_field_names_and_crop_box_shape(self, tmp_path):
        record = _matched_record()
        path = tmp_path / "manifest.json"
        write_manifest_json([record], path)
        raw = json.loads(path.read_text())
        assert isinstance(raw, list)
        entry = raw[0]
        for key in (
            "sample", "low_mag", "high_mag", "low_image", "high_image", "pair_kind",
            "status", "crop_box", "scale", "confidence", "confidence_threshold_used",
            "registration_method", "chain_hops", "reason", "output_crop_path",
            "run_id", "pipeline_version",
        ):
            assert key in entry, f"missing plan §7 schema field: {key}"
        assert entry["crop_box"] == {"x_min": 166, "y_min": 1641, "x_max": 2725, "y_max": 3560}


class TestVerificationFields:
    """Unit K: out-of-frame overhang + SIFT cross-check fields. All optional
    so every manifest written before this unit still loads."""

    def test_verification_fields_round_trip_through_json(self, tmp_path):
        record = _matched_record(
            status="out_of_frame", crop_box=None, output_crop_path=None,
            out_of_frame_overhang_x=276, out_of_frame_overhang_y=0,
            sift_agreement="disagree", sift_dx=-1078.5, sift_dy=353.0,
            sift_inliers=9, sift_scale_ratio=0.986,
        )
        path = tmp_path / "manifest.json"
        write_manifest_json([record], path)
        assert read_manifest_json(path) == [record]

    def test_fields_default_to_none(self):
        record = _matched_record()
        assert record.out_of_frame_overhang_x is None
        assert record.out_of_frame_overhang_y is None
        assert record.sift_agreement is None
        assert record.sift_dx is None and record.sift_dy is None
        assert record.sift_inliers is None and record.sift_scale_ratio is None

    def test_a_manifest_written_before_these_fields_existed_still_loads(self, tmp_path):
        path = tmp_path / "manifest.json"
        write_manifest_json([_matched_record()], path)
        raw = json.loads(path.read_text())
        for key in ("out_of_frame_overhang_x", "out_of_frame_overhang_y", "sift_agreement",
                    "sift_dx", "sift_dy", "sift_inliers", "sift_scale_ratio"):
            raw[0].pop(key, None)
        path.write_text(json.dumps(raw))
        loaded = read_manifest_json(path)
        assert loaded == [_matched_record()]

    def test_csv_includes_the_verification_columns(self, tmp_path):
        record = _matched_record(
            out_of_frame_overhang_x=-200, out_of_frame_overhang_y=0,
            sift_agreement="agree", sift_dx=6.0, sift_dy=7.0, sift_inliers=17, sift_scale_ratio=0.992,
        )
        path = tmp_path / "manifest_summary.csv"
        write_manifest_csv([record, _matched_record()], path)
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        assert rows[0]["out_of_frame_overhang_x"] == "-200"
        assert rows[0]["sift_agreement"] == "agree"
        assert rows[0]["sift_inliers"] == "17"
        assert rows[1]["sift_agreement"] == ""
        assert rows[1]["out_of_frame_overhang_x"] == ""


class TestWriteManifestCsv:
    def test_produces_one_row_per_record_with_a_header(self, tmp_path):
        records = [_matched_record(), _matched_record(status="skipped_low_confidence", crop_box=None, confidence=0.5)]
        path = tmp_path / "manifest_summary.csv"
        write_manifest_csv(records, path)
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2
        assert rows[0]["status"] == "matched"
        assert rows[1]["status"] == "skipped_low_confidence"
        assert rows[0]["sample"] == "Hydrilla Verticillata Leaf"

    def test_flattens_crop_box_into_separate_columns(self, tmp_path):
        path = tmp_path / "manifest_summary.csv"
        write_manifest_csv([_matched_record()], path)
        with open(path, newline="") as f:
            row = next(csv.DictReader(f))
        assert row["crop_x_min"] == "166"
        assert row["crop_y_min"] == "1641"


class TestWriteDebugLogJsonl:
    # Plan §7 line 263: "structured (JSON-lines) debug log per run for
    # full traceability, plus a human-readable end-of-run summary" -- a
    # separate artifact from the per-pair manifest.json/csv files, meant
    # to span an entire run (potentially many samples/pairs) as one
    # append-friendly file, one JSON object per line.
    def test_writes_one_json_line_per_record(self, tmp_path):
        from magniprep.manifest import write_debug_log_jsonl

        records = [_matched_record(), _matched_record(status="error", crop_box=None, confidence=None,
                                                        reason="could not decode image")]
        path = tmp_path / "debug_log_testrun.jsonl"
        write_debug_log_jsonl(records, path)

        lines = path.read_text().strip("\n").split("\n")
        assert len(lines) == 2
        parsed = [json.loads(line) for line in lines]
        assert parsed[0]["status"] == "matched"
        assert parsed[1]["status"] == "error"
        assert parsed[1]["reason"] == "could not decode image"

    def test_handles_an_empty_record_list(self, tmp_path):
        from magniprep.manifest import write_debug_log_jsonl

        path = tmp_path / "debug_log_testrun.jsonl"
        write_debug_log_jsonl([], path)
        assert path.read_text() == ""

    def test_creates_parent_directories(self, tmp_path):
        from magniprep.manifest import write_debug_log_jsonl

        path = tmp_path / "nested" / "dir" / "debug_log_testrun.jsonl"
        write_debug_log_jsonl([_matched_record()], path)
        assert path.is_file()


class TestPairOutputDir:
    def test_matches_plan_directory_structure(self, tmp_path):
        result = pair_output_dir(tmp_path, sample="Hydrilla Verticillata Leaf", low_mag=10, high_mag=20)
        assert result == tmp_path / "Hydrilla Verticillata Leaf" / "10x_to_20x"


class TestPatchManifestRecord:
    # Used by magniprep.review_actions (spec MAGNI-DOM-007) after a manual
    # anchor override or a reprocess re-run: exactly one pair's outcome
    # changed, and rewriting the whole manifest.json blind (as
    # write_manifest_json does for a full batch run) would silently
    # destroy every other pair's own recorded outcome in that directory.

    def test_replaces_only_the_matching_record_by_identity(self, tmp_path):
        # Identity is (sample, low_mag, high_mag, high_image) -- the same
        # tuple review_store.compute_pair_key uses -- never low_image
        # (the algorithm's answer, not the pair's identity) and never list
        # position/index.
        path = tmp_path / "manifest.json"
        original = [
            _matched_record(high_image="Sample/10x/10x-1.tif", status="skipped_low_confidence"),
            _matched_record(high_image="Sample/10x/10x-2.tif", status="skipped_low_confidence"),
            _matched_record(high_image="Sample/10x/10x-3.tif", status="skipped_low_confidence"),
        ]
        write_manifest_json(original, path)

        updated = _matched_record(
            high_image="Sample/10x/10x-2.tif", status="matched", registration_method="manual_anchor",
            confidence=None,
        )
        patch_manifest_record(path, updated)

        result = read_manifest_json(path)
        assert len(result) == 3
        by_high_image = {r.high_image: r for r in result}
        assert by_high_image["Sample/10x/10x-2.tif"].status == "matched"
        assert by_high_image["Sample/10x/10x-2.tif"].registration_method == "manual_anchor"

    def test_other_records_are_byte_identical_after_a_patch(self, tmp_path):
        # The expensive failure mode here is a partial write that silently
        # clobbers neighboring pairs' own recorded outcomes -- assert the
        # untouched records round-trip with every field unchanged, not
        # just "still 3 records".
        path = tmp_path / "manifest.json"
        untouched_a = _matched_record(high_image="Sample/10x/10x-1.tif", confidence=1.11)
        untouched_b = _matched_record(high_image="Sample/10x/10x-3.tif", confidence=3.33)
        target = _matched_record(high_image="Sample/10x/10x-2.tif", status="skipped_low_confidence")
        write_manifest_json([untouched_a, target, untouched_b], path)

        updated = _matched_record(high_image="Sample/10x/10x-2.tif", status="matched")
        patch_manifest_record(path, updated)

        result = {r.high_image: r for r in read_manifest_json(path)}
        assert result["Sample/10x/10x-1.tif"] == untouched_a
        assert result["Sample/10x/10x-3.tif"] == untouched_b

    def test_raises_when_no_record_matches_the_identity(self, tmp_path):
        # This patches an EXISTING pair -- it must never silently append a
        # new record for an identity the manifest doesn't already have.
        path = tmp_path / "manifest.json"
        write_manifest_json([_matched_record(high_image="Sample/10x/10x-1.tif")], path)

        nonexistent = _matched_record(high_image="Sample/10x/10x-99.tif")
        with pytest.raises(ValueError):
            patch_manifest_record(path, nonexistent)

    def test_also_refreshes_the_sibling_manifest_summary_csv(self, tmp_path):
        # manifest.json and manifest_summary.csv are both shipped as the
        # audit trail (plan §4/§7) -- a patch that updates only the JSON
        # leaves the two files disagreeing about the same pair's status,
        # which is exactly the kind of drift the audit trail exists to
        # prevent. write_manifest_csv is given the same directory
        # write_manifest_json used, matching run_sample's own convention
        # of always writing both together.
        path = tmp_path / "manifest.json"
        csv_path = tmp_path / "manifest_summary.csv"
        original = [
            _matched_record(high_image="Sample/10x/10x-1.tif", status="skipped_low_confidence"),
            _matched_record(high_image="Sample/10x/10x-2.tif", status="skipped_low_confidence"),
        ]
        write_manifest_json(original, path)
        write_manifest_csv(original, csv_path)

        updated = _matched_record(
            high_image="Sample/10x/10x-2.tif", status="matched", registration_method="manual_anchor",
        )
        patch_manifest_record(path, updated)

        with open(csv_path, newline="") as f:
            rows = {row["high_image"]: row for row in csv.DictReader(f)}
        assert rows["Sample/10x/10x-1.tif"]["status"] == "skipped_low_confidence"
        assert rows["Sample/10x/10x-2.tif"]["status"] == "matched"
        assert rows["Sample/10x/10x-2.tif"]["registration_method"] == "manual_anchor"


class TestSummarize:
    def test_counts_by_status(self):
        records = [
            _matched_record(status="matched"),
            _matched_record(status="matched"),
            _matched_record(status="skipped_low_confidence", crop_box=None, confidence=1.1),
            _matched_record(status="error", crop_box=None, confidence=None),
        ]
        summary = summarize(records)
        assert summary.total_pairs == 4
        assert summary.status_counts["matched"] == 2
        assert summary.status_counts["skipped_low_confidence"] == 1
        assert summary.status_counts["error"] == 1

    def test_confidence_min_max_ignores_null_confidence(self):
        records = [
            _matched_record(confidence=0.9),
            _matched_record(confidence=2.5),
            _matched_record(status="error", crop_box=None, confidence=None),
        ]
        summary = summarize(records)
        assert summary.confidence_min == 0.9
        assert summary.confidence_max == 2.5

    def test_confidence_min_max_are_none_when_no_record_has_a_confidence(self):
        records = [_matched_record(status="error", crop_box=None, confidence=None)]
        summary = summarize(records)
        assert summary.confidence_min is None
        assert summary.confidence_max is None

    def test_samples_needing_review_lists_distinct_sorted_non_matched_samples(self):
        records = [
            _matched_record(sample="B Sample", status="matched"),
            _matched_record(sample="A Sample", status="skipped_low_confidence", crop_box=None, confidence=1.0),
            _matched_record(sample="A Sample", status="skipped_out_of_bounds", crop_box=None, confidence=1.0),
            _matched_record(sample="C Sample", status="error", crop_box=None, confidence=None),
        ]
        summary = summarize(records)
        assert summary.samples_needing_review == ("A Sample", "C Sample")

    def test_empty_manifest_summarizes_without_error(self):
        summary = summarize([])
        assert summary.total_pairs == 0
        assert summary.status_counts == {}
        assert summary.confidence_min is None
        assert summary.samples_needing_review == ()


class TestIntendedBox:
    """Unit P: a manual partial crop keeps the full box the anchor implied
    (the ground truth for evaluation) next to the clipped crop_box."""

    def test_intended_box_round_trips_through_json(self, tmp_path):
        from magniprep.geometry import CropBox

        record = _matched_record(intended_box=CropBox(x_min=-100, y_min=200, x_max=199, y_max=399))
        path = tmp_path / "manifest.json"
        write_manifest_json([record], path)
        assert read_manifest_json(path) == [record]

    def test_defaults_to_none_and_old_manifests_still_load(self, tmp_path):
        import json

        assert _matched_record().intended_box is None
        path = tmp_path / "manifest.json"
        write_manifest_json([_matched_record()], path)
        data = json.loads(path.read_text())
        for row in data:
            row.pop("intended_box", None)
        path.write_text(json.dumps(data))
        assert read_manifest_json(path)[0].intended_box is None


class TestLayoutFields:
    """Unit O: where the neighbour-tile layout suggests the tile sits on the
    low-mag frame (suggest-only; never changes status or crop)."""

    def test_layout_fields_round_trip_and_default_to_none(self, tmp_path):
        assert _matched_record().layout_x is None and _matched_record().layout_y is None
        assert _matched_record().layout_agreeing_tiles is None
        record = _matched_record(layout_x=-1124, layout_y=340, layout_agreeing_tiles=3)
        path = tmp_path / "manifest.json"
        write_manifest_json([record], path)
        assert read_manifest_json(path) == [record]

    def test_an_old_manifest_without_the_fields_still_loads(self, tmp_path):
        import json

        path = tmp_path / "manifest.json"
        write_manifest_json([_matched_record()], path)
        data = json.loads(path.read_text())
        for row in data:
            for key in ("layout_x", "layout_y", "layout_agreeing_tiles"):
                row.pop(key, None)
        path.write_text(json.dumps(data))
        assert read_manifest_json(path)[0].layout_x is None

    def test_csv_has_the_layout_columns(self, tmp_path):
        import csv

        path = tmp_path / "m.csv"
        write_manifest_csv([_matched_record(layout_x=5, layout_y=6, layout_agreeing_tiles=3)], path)
        (row,) = list(csv.DictReader(path.open()))
        assert (row["layout_x"], row["layout_y"], row["layout_agreeing_tiles"]) == ("5", "6", "3")
