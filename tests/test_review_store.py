"""Tests for magniprep.review_store (spec MAGNI-DOM-006).

FR: a human can review every crop the pipeline produced and record an
accept/regenerate decision with optional notes, independent of the
pipeline's own output directory (a regenerated batch run must never
destroy prior review history).
"""
import json

import pytest

from magniprep.geometry import CropBox
from magniprep.manifest import ManifestRecord, write_manifest_json
from magniprep.review_store import (
    ReviewDecision,
    ReviewItem,
    compute_pair_key,
    load_review_queue,
    read_decision_history,
    read_latest_decisions,
    reset_all_reviews,
    save_review,
)


def _record(**overrides) -> ManifestRecord:
    defaults = dict(
        sample="Hydrilla Verticillata Leaf",
        low_mag=5,
        high_mag=10,
        low_image="Hydrilla Verticillata Leaf/5x.tif",
        high_image="Hydrilla Verticillata Leaf/10x/10x-1.tif",
        pair_kind="adjacent",
        status="skipped_low_confidence",
        crop_box=CropBox(x_min=10, y_min=20, x_max=110, y_max=220),
        scale=0.5,
        confidence=1.23,
        confidence_threshold_used=None,
        registration_method="direct",
        chain_hops=(),
        chain_intermediate_images=(),
        reason="below threshold",
        output_crop_path="/fake/output/crops/10x-1__from__5x.tif",
        run_id="run1",
        pipeline_version="0.1.0",
    )
    defaults.update(overrides)
    return ManifestRecord(**defaults)


class TestComputePairKey:
    def test_stable_across_different_low_image_answers(self):
        # low_image is the algorithm's ANSWER, not the item's identity -- a
        # re-run picking a different low-mag candidate must not re-key (and
        # thereby orphan) an in-flight review.
        a = compute_pair_key("Sample", 5, 10, "Sample/10x/10x-1.tif")
        b = compute_pair_key("Sample", 5, 10, "Sample/10x/10x-1.tif")
        assert a == b

    def test_differs_for_different_high_image(self):
        a = compute_pair_key("Sample", 5, 10, "Sample/10x/10x-1.tif")
        b = compute_pair_key("Sample", 5, 10, "Sample/10x/10x-2.tif")
        assert a != b

    def test_differs_for_different_pair_level(self):
        a = compute_pair_key("Sample", 5, 10, "Sample/10x/10x-1.tif")
        b = compute_pair_key("Sample", 10, 20, "Sample/10x/10x-1.tif")
        assert a != b

    def test_differs_for_different_sample(self):
        a = compute_pair_key("Sample A", 5, 10, "shared/10x-1.tif")
        b = compute_pair_key("Sample B", 5, 10, "shared/10x-1.tif")
        assert a != b


class TestLoadReviewQueue:
    def test_includes_items_with_a_crop_and_excludes_those_without(self, tmp_path):
        pair_dir = tmp_path / "Sample" / "5x_to_10x"
        write_manifest_json(
            [
                _record(output_crop_path=str(tmp_path / "crop1.tif")),
                _record(high_image="Sample/10x/10x-2.tif", status="excluded_input",
                        output_crop_path=None, crop_box=None, confidence=None, reason="excluded"),
            ],
            pair_dir / "manifest.json",
        )

        items = load_review_queue(tmp_path)

        assert len(items) == 1
        assert items[0].output_crop_path == str(tmp_path / "crop1.tif")

    def test_out_of_frame_items_are_included_even_though_they_have_no_crop(self, tmp_path):
        # Unit K: an out_of_frame pair has no crop file by design, but must
        # still reach the review queue -- otherwise it is invisible to the
        # human it was routed to.
        pair_dir = tmp_path / "Sample" / "5x_to_10x"
        write_manifest_json(
            [_record(status="out_of_frame", output_crop_path=None, crop_box=None,
                     out_of_frame_overhang_x=276, out_of_frame_overhang_y=0,
                     sift_agreement="disagree", sift_dx=-40.0, sift_dy=3.0, sift_inliers=12, sift_scale_ratio=0.99)],
            pair_dir / "manifest.json",
        )
        items = load_review_queue(tmp_path)
        assert len(items) == 1
        item = items[0]
        assert item.status == "out_of_frame"
        assert item.output_crop_path is None
        assert (item.out_of_frame_overhang_x, item.out_of_frame_overhang_y) == (276, 0)
        assert item.sift_agreement == "disagree"
        assert (item.sift_dx, item.sift_dy, item.sift_inliers) == (-40.0, 3.0, 12)

    def test_other_crop_less_statuses_stay_excluded(self, tmp_path):
        pair_dir = tmp_path / "Sample" / "5x_to_10x"
        write_manifest_json(
            [_record(high_image="Sample/10x/a.tif", status="skipped_out_of_bounds", output_crop_path=None),
             _record(high_image="Sample/10x/b.tif", status="error", output_crop_path=None, crop_box=None),
             _record(high_image="Sample/10x/c.tif", status="no_plausible_match", output_crop_path=None)],
            pair_dir / "manifest.json",
        )
        assert load_review_queue(tmp_path) == []

    def test_sift_fields_are_carried_for_a_normal_item(self, tmp_path):
        pair_dir = tmp_path / "Sample" / "5x_to_10x"
        write_manifest_json(
            [_record(output_crop_path=str(tmp_path / "c.tif"), sift_agreement="agree", sift_dx=6.0, sift_dy=7.0,
                     sift_inliers=17, sift_scale_ratio=0.992)],
            pair_dir / "manifest.json",
        )
        item = load_review_queue(tmp_path)[0]
        assert item.sift_agreement == "agree"
        assert item.out_of_frame_overhang_x is None

    def test_dedupes_across_manifest_files_sharing_the_same_pair_key(self, tmp_path):
        # Defense in depth: if the same (sample, low_mag, high_mag,
        # high_image) identity is ever written into more than one
        # manifest.json (as level-scoped records can be, per pipeline.py),
        # the queue must show it once, not once per file.
        shared = _record(output_crop_path=str(tmp_path / "shared_crop.tif"))
        write_manifest_json([shared], tmp_path / "Sample" / "5x_to_10x" / "manifest.json")
        write_manifest_json([shared], tmp_path / "Sample" / "5x_to_20x" / "manifest.json")

        items = load_review_queue(tmp_path)

        assert len(items) == 1

    def test_sorted_deterministically(self, tmp_path):
        write_manifest_json(
            [
                _record(high_image="Sample/10x/10x-2.tif", output_crop_path=str(tmp_path / "b.tif")),
                _record(high_image="Sample/10x/10x-1.tif", output_crop_path=str(tmp_path / "a.tif")),
            ],
            tmp_path / "Sample" / "5x_to_10x" / "manifest.json",
        )

        items = load_review_queue(tmp_path)

        assert [i.high_image for i in items] == ["Sample/10x/10x-1.tif", "Sample/10x/10x-2.tif"]

    def test_returns_empty_list_when_no_manifests_exist(self, tmp_path):
        assert load_review_queue(tmp_path) == []

    def test_item_carries_the_pair_key_and_confidence_fields_through(self, tmp_path):
        write_manifest_json([_record()], tmp_path / "Sample" / "5x_to_10x" / "manifest.json")

        items = load_review_queue(tmp_path)

        assert len(items) == 1
        item = items[0]
        assert isinstance(item, ReviewItem)
        assert item.pair_key == compute_pair_key(item.sample, item.low_mag, item.high_mag, item.high_image)
        assert item.confidence == 1.23
        assert item.crop_box == CropBox(x_min=10, y_min=20, x_max=110, y_max=220)


class TestSaveAndReadReviews:
    def _item(self, tmp_path, **overrides):
        write_manifest_json([_record(**overrides)], tmp_path / "Sample" / "5x_to_10x" / "manifest.json")
        return load_review_queue(tmp_path)[0]

    def test_save_review_appends_and_does_not_overwrite_history(self, tmp_path):
        item = self._item(tmp_path)
        decisions_path = tmp_path / "reviews" / "review_decisions.jsonl"

        save_review(decisions_path, item, "regenerate", notes="box looks off-target")
        save_review(decisions_path, item, "accept", notes="looks right after re-check")

        lines = decisions_path.read_text().splitlines()
        assert len(lines) == 2

    def test_save_review_rejects_an_invalid_decision_value(self, tmp_path):
        item = self._item(tmp_path)
        with pytest.raises(ValueError):
            save_review(tmp_path / "reviews" / "review_decisions.jsonl", item, "maybe")

    def test_save_review_survives_deletion_of_the_output_directory(self, tmp_path):
        # The whole point: decisions_path is never inside output_root, so a
        # `rm -rf output && rerun` (the actual verification workflow used
        # elsewhere in this project) must not destroy review history.
        output_root = tmp_path / "output"
        item = self._item(output_root)
        decisions_path = tmp_path / "reviews" / "review_decisions.jsonl"

        save_review(decisions_path, item, "regenerate", notes="investigate this one")

        import shutil
        shutil.rmtree(output_root)

        history = read_decision_history(decisions_path)
        assert len(history) == 1
        assert history[0].notes == "investigate this one"

    def test_save_review_records_a_snapshot_of_what_was_reviewed(self, tmp_path):
        item = self._item(tmp_path, confidence=7.5)
        decisions_path = tmp_path / "reviews" / "review_decisions.jsonl"

        record = save_review(decisions_path, item, "accept")

        assert record.reviewed_confidence == 7.5
        assert record.reviewed_low_image == item.low_image
        assert record.reviewed_crop_box == item.crop_box
        assert record.reviewed_run_id == item.run_id

    def test_read_latest_decisions_returns_the_most_recent_entry_per_key(self, tmp_path):
        item = self._item(tmp_path)
        decisions_path = tmp_path / "reviews" / "review_decisions.jsonl"
        save_review(decisions_path, item, "regenerate", notes="first look")
        save_review(decisions_path, item, "accept", notes="second look")

        latest = read_latest_decisions(decisions_path)

        assert latest[item.pair_key].decision == "accept"
        assert latest[item.pair_key].notes == "second look"

    def test_read_decision_history_returns_full_history_oldest_first(self, tmp_path):
        item = self._item(tmp_path)
        decisions_path = tmp_path / "reviews" / "review_decisions.jsonl"
        save_review(decisions_path, item, "regenerate", notes="first look")
        save_review(decisions_path, item, "accept", notes="second look")

        history = read_decision_history(decisions_path, pair_key=item.pair_key)

        assert [h.notes for h in history] == ["first look", "second look"]

    def test_read_decision_history_filters_by_pair_key(self, tmp_path):
        write_manifest_json(
            [
                _record(high_image="Sample/10x/10x-1.tif", output_crop_path="/fake/a.tif"),
                _record(high_image="Sample/10x/10x-2.tif", output_crop_path="/fake/b.tif"),
            ],
            tmp_path / "Sample" / "5x_to_10x" / "manifest.json",
        )
        item_a, item_b = load_review_queue(tmp_path)
        decisions_path = tmp_path / "reviews" / "review_decisions.jsonl"
        save_review(decisions_path, item_a, "accept")
        save_review(decisions_path, item_b, "regenerate")

        history = read_decision_history(decisions_path, pair_key=item_a.pair_key)

        assert len(history) == 1
        assert history[0].pair_key == item_a.pair_key

    def test_read_functions_return_empty_when_file_does_not_exist(self, tmp_path):
        missing = tmp_path / "reviews" / "review_decisions.jsonl"
        assert read_decision_history(missing) == []
        assert read_latest_decisions(missing) == {}

    def test_save_review_defaults_actor_to_human(self, tmp_path):
        # The normal review-app HTTP path never passes actor explicitly --
        # every click a person makes in the browser is a human decision by
        # default. Only an investigation pass (Claude, not a browser click)
        # passes actor="claude-code" explicitly.
        item = self._item(tmp_path)
        decisions_path = tmp_path / "reviews" / "review_decisions.jsonl"

        record = save_review(decisions_path, item, "accept")

        assert record.actor == "human"

    def test_save_review_records_an_explicit_non_human_actor(self, tmp_path):
        item = self._item(tmp_path)
        decisions_path = tmp_path / "reviews" / "review_decisions.jsonl"

        record = save_review(decisions_path, item, "manual_needed", notes="no fix found", actor="claude-code")

        assert record.actor == "claude-code"
        assert record.decision == "manual_needed"

    def test_manual_needed_is_a_valid_decision_value(self, tmp_path):
        # Third state alongside accept/regenerate: parked until re-flagged,
        # excluded from the reprocess-flagged-pairs action (magniprep.
        # review_actions, spec MAGNI-DOM-007) rather than endlessly retried
        # by a deterministic algorithm that will never fix it unchanged.
        item = self._item(tmp_path)
        decisions_path = tmp_path / "reviews" / "review_decisions.jsonl"

        record = save_review(decisions_path, item, "manual_needed")

        assert record.decision == "manual_needed"

    def test_read_decision_history_defaults_actor_for_legacy_lines_without_it(self, tmp_path):
        # Real pre-existing review_decisions.jsonl lines (written before
        # this field existed) have no "actor" key at all -- these must
        # keep parsing as "human", not get treated as corrupt lines.
        decisions_path = tmp_path / "reviews" / "review_decisions.jsonl"
        decisions_path.parent.mkdir(parents=True)
        legacy_line = json.dumps({
            "pair_key": "abc123", "decision": "accept", "notes": None,
            "reviewed_at": "2026-09-18T15:14:15.885577+00:00",
            "reviewed_low_image": "Sample/5x.tif",
            "reviewed_crop_box": {"x_min": 0, "y_min": 0, "x_max": 9, "y_max": 9},
            "reviewed_confidence": 1.2, "reviewed_run_id": "realrun2",
        })
        decisions_path.write_text(legacy_line + "\n")

        history = read_decision_history(decisions_path)

        assert len(history) == 1
        assert history[0].actor == "human"

    def test_read_decision_history_skips_a_corrupt_line_instead_of_raising(self, tmp_path, capsys):
        # A partial append from a killed process, a full disk, or a manual
        # edit can leave one malformed JSONL line -- per this project's own
        # error-handling rules (never silently swallow, never let one bad
        # record take down the whole read), a corrupt line must not make
        # /api/queue and /api/history unusable for every other item.
        item = self._item(tmp_path)
        decisions_path = tmp_path / "reviews" / "review_decisions.jsonl"
        save_review(decisions_path, item, "accept", notes="good entry")
        with decisions_path.open("a", encoding="utf-8") as f:
            f.write("not valid json at all\n")

        history = read_decision_history(decisions_path)

        assert len(history) == 1
        assert history[0].notes == "good entry"
        assert "corrupt" in capsys.readouterr().err.lower()


class TestResetAllReviews:
    """A reset appends a "reset" marker per reviewed pair (history is never
    rewritten); the latest-decision view then treats those pairs as pending."""

    def _setup(self, tmp_path):
        output_root = tmp_path / "output"
        records = [_record(high_image=f"Sample/10x/10x-{i}.tif") for i in (1, 2, 3)]
        write_manifest_json(records, output_root / "Sample" / "5x_to_10x" / "manifest.json")
        return output_root, tmp_path / "reviews" / "d.jsonl", load_review_queue(output_root)

    def test_reset_makes_every_reviewed_pair_pending_but_keeps_history(self, tmp_path):
        output_root, decisions, items = self._setup(tmp_path)
        save_review(decisions, items[0], "accept")
        save_review(decisions, items[1], "regenerate", notes="off")
        assert reset_all_reviews(output_root, decisions) == 2
        assert read_latest_decisions(decisions) == {}
        assert len(read_decision_history(decisions)) == 4  # 2 originals + 2 reset markers
        assert {d.decision for d in read_decision_history(decisions)} == {"accept", "regenerate", "reset"}

    def test_a_pair_reviewed_again_after_a_reset_counts_again(self, tmp_path):
        output_root, decisions, items = self._setup(tmp_path)
        save_review(decisions, items[0], "accept")
        reset_all_reviews(output_root, decisions)
        save_review(decisions, items[0], "manual_needed", notes="n")
        assert read_latest_decisions(decisions)[items[0].pair_key].decision == "manual_needed"

    def test_reset_is_idempotent_and_a_no_op_with_no_decisions(self, tmp_path):
        output_root, decisions, items = self._setup(tmp_path)
        assert reset_all_reviews(output_root, decisions) == 0
        assert not decisions.exists()
        save_review(decisions, items[2], "accept")
        assert reset_all_reviews(output_root, decisions) == 1
        assert reset_all_reviews(output_root, decisions) == 0

    def test_latest_view_can_include_resets(self, tmp_path):
        output_root, decisions, items = self._setup(tmp_path)
        save_review(decisions, items[0], "accept")
        reset_all_reviews(output_root, decisions)
        assert read_latest_decisions(decisions, include_resets=True)[items[0].pair_key].decision == "reset"

    def test_the_review_item_carries_the_intended_box_of_a_partial_crop(self, tmp_path):
        box = CropBox(x_min=-100, y_min=5, x_max=199, y_max=204)
        write_manifest_json(
            [_record(intended_box=box, crop_box=CropBox(0, 5, 199, 204))],
            tmp_path / "Sample" / "5x_to_10x" / "manifest.json",
        )
        assert load_review_queue(tmp_path)[0].intended_box == box


class TestLayoutFieldsOnReviewItem:
    def test_the_review_item_carries_the_layout_suggestion(self, tmp_path):
        write_manifest_json(
            [_record(layout_x=-1124, layout_y=340, layout_agreeing_tiles=3)],
            tmp_path / "Sample" / "5x_to_10x" / "manifest.json",
        )
        (item,) = load_review_queue(tmp_path)
        assert (item.layout_x, item.layout_y, item.layout_agreeing_tiles) == (-1124, 340, 3)


class TestResetScopedToOneObject:
    """Unit T: with per-object tabs, 'Reset' applies to the active object only."""

    def _setup(self, tmp_path):
        output_root = tmp_path / "output"
        for name in ("Bee", "nested/Hydrilla"):
            write_manifest_json([_record(sample=name, high_image=f"{name}/10x/10x-1.tif")],
                                output_root / name / "5x_to_10x" / "manifest.json")
        return output_root, tmp_path / "reviews" / "d.jsonl", load_review_queue(output_root)

    def test_only_the_named_objects_pairs_are_reset(self, tmp_path):
        output_root, decisions, items = self._setup(tmp_path)
        for item in items:
            save_review(decisions, item, "accept")
        assert reset_all_reviews(output_root, decisions, sample="Bee") == 1
        latest = read_latest_decisions(decisions)
        assert [i.sample for i in items if i.pair_key in latest] == ["nested/Hydrilla"]

    def test_a_nested_object_name_is_matched_exactly(self, tmp_path):
        output_root, decisions, items = self._setup(tmp_path)
        for item in items:
            save_review(decisions, item, "accept")
        assert reset_all_reviews(output_root, decisions, sample="Hydrilla") == 0
        assert reset_all_reviews(output_root, decisions, sample="nested/Hydrilla") == 1
