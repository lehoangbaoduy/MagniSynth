"""Tests for magniprep.review_actions (spec MAGNI-DOM-007): manual anchor
override + reprocess-flagged-pairs.

Per plan §13 / progress doc Unit H: when the automated registration
algorithm produces no usable crop for a pair, a human can click one
corresponding point on the low-mag image and one on the high-mag image
(same anchor-point-correspondence idea as the MATLAB reference script,
generalized by geometry.compute_crop_box) and have that override drive the
crop directly, bypassing registration entirely.
"""
import numpy as np
import pytest

from magniprep.chaining import ChainConfig
from magniprep.config import PipelineConfig
from magniprep.geometry import CropBox
from magniprep.manifest import ManifestRecord, pair_output_dir, read_manifest_json, write_manifest_json
from magniprep.registration import RegistrationConfig
from magniprep.review_actions import (
    ManualAnchorRequest,
    ManualPlacementRequest,
    apply_manual_anchor,
    preview_manual_anchor,
    reprocess_flagged_pairs,
    scale_click_to_source,
)
from magniprep.review_store import ReviewItem, read_decision_history, save_review


class TestScaleClickToSource:
    # Hand-computed expected values -- per advisor's explicit caution, these
    # must not be asserted by re-running the implementation's own
    # expression, or an off-by-one/inverted-axis bug would pass silently.

    def test_uniform_half_scale_display(self):
        # source 800x600 shown at half size (400x300): every displayed
        # pixel is 2 source pixels in both axes.
        x, y = scale_click_to_source(
            display_x=100, display_y=60, display_width=400, display_height=300,
            source_width=800, source_height=600,
        )
        assert x == 200.0
        assert y == 120.0

    def test_independent_x_and_y_scale_factors(self):
        # source 1000x400 shown at 500x100: scale_x=2, scale_y=4 -- proves
        # the two axes are scaled independently, not by one shared factor
        # (a common transpose/mix-up bug).
        x, y = scale_click_to_source(
            display_x=100, display_y=10, display_width=500, display_height=100,
            source_width=1000, source_height=400,
        )
        assert x == 200.0
        assert y == 40.0

    def test_click_at_origin_maps_to_source_origin(self):
        x, y = scale_click_to_source(
            display_x=0, display_y=0, display_width=350, display_height=245,
            source_width=700, source_height=490,
        )
        assert x == 0.0
        assert y == 0.0

    def test_css_stretched_display_wider_than_server_resized_source(self):
        # The exact scenario the module docstring calls out: CSS
        # (width:100% on a grid column) stretches a 700px server-resized
        # JPEG to a wider on-screen box. A click at the stretched box's own
        # midpoint must still map to the source's midpoint, computed from
        # the caller-reported display_width, never a hardcoded constant.
        x, y = scale_click_to_source(
            display_x=525, display_y=245, display_width=1050, display_height=490,
            source_width=700, source_height=490,
        )
        assert x == 350.0
        assert y == 245.0

    def test_raises_on_non_positive_display_width(self):
        with pytest.raises(ValueError):
            scale_click_to_source(
                display_x=1, display_y=1, display_width=0, display_height=100,
                source_width=100, source_height=100,
            )

    def test_raises_on_non_positive_display_height(self):
        with pytest.raises(ValueError):
            scale_click_to_source(
                display_x=1, display_y=1, display_width=100, display_height=-5,
                source_width=100, source_height=100,
            )


def _write_solid_image(path, width, height, value=128):
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((height, width), value, dtype=np.uint8)
    cv2.imwrite(str(path), img)
    return img


def _matched_record(**overrides):
    defaults = dict(
        sample="Sample",
        low_mag=10,
        high_mag=20,
        low_image="Sample/10x/10x-1.tif",
        high_image="Sample/20x/20x-1.tif",
        pair_kind="adjacent",
        status="skipped_low_confidence",
        crop_box=None,
        scale=0.5,
        confidence=0.2,
        confidence_threshold_used=0.6,
        registration_method="pyramid_ncc",
        chain_hops=(),
        chain_intermediate_images=(),
        reason="confidence below threshold",
        output_crop_path=None,
        run_id="2026-09-18T00:00:00Z-testrun",
        pipeline_version="0.1.0",
    )
    defaults.update(overrides)
    return ManifestRecord(**defaults)


@pytest.fixture
def anchor_env(tmp_path):
    input_root = tmp_path / "input"
    output_root = tmp_path / "output"
    decisions_path = tmp_path / "reviews" / "review_decisions.jsonl"

    low_path = input_root / "Sample" / "10x" / "10x-1.tif"
    high_path = input_root / "Sample" / "20x" / "20x-1.tif"
    low_img = _write_solid_image(low_path, width=1000, height=800, value=100)
    _write_solid_image(high_path, width=600, height=400, value=200)

    original = _matched_record()
    manifest_path = pair_output_dir(output_root, "Sample", 10, 20) / "manifest.json"
    write_manifest_json([original], manifest_path)

    item = ReviewItem(
        pair_key="irrelevant-key-not-used-for-manifest-identity",
        sample="Sample", low_mag=10, high_mag=20,
        high_image="Sample/20x/20x-1.tif", low_image="Sample/10x/10x-1.tif",
        output_crop_path=None, crop_box=None, confidence=0.2,
        status="skipped_low_confidence", reason="confidence below threshold",
        run_id="2026-09-18T00:00:00Z-testrun",
    )

    return dict(
        input_root=input_root, output_root=output_root, decisions_path=decisions_path,
        manifest_path=manifest_path, item=item, low_img=low_img,
    )


class TestApplyManualAnchor:
    def test_writes_a_crop_file_at_the_computed_box(self, anchor_env):
        # scale = 10/20 = 0.5. High-mag image is 600x400, so crop_w=300,
        # crop_h=200. Anchor: high-mag click at its own origin (0, 0),
        # low-mag click at (400, 300) -- so x_min = 400 - 0*0.5 = 400,
        # y_min = 300 - 0*0.5 = 300, x_max = 699, y_max = 499.
        request = ManualAnchorRequest(
            low_click_x=400, low_click_y=300, low_display_width=1000, low_display_height=800,
            high_click_x=0, high_click_y=0, high_display_width=600, high_display_height=400,
        )
        updated = apply_manual_anchor(
            item=anchor_env["item"], request=request,
            input_root=anchor_env["input_root"], output_root=anchor_env["output_root"],
            decisions_path=anchor_env["decisions_path"],
            run_id="2026-09-18T01:00:00Z-manualrun", pipeline_version="0.1.0",
        )

        assert updated.crop_box == CropBox(x_min=400, y_min=300, x_max=699, y_max=499)
        assert updated.status == "matched"
        assert updated.registration_method == "manual_anchor"
        assert updated.confidence is None

        crop_file = anchor_env["output_root"] / updated.output_crop_path if not str(
            updated.output_crop_path
        ).startswith(str(anchor_env["output_root"])) else updated.output_crop_path
        # output_crop_path is written relative to/under output_root by
        # apply_manual_anchor itself -- just verify the file exists on disk
        # at whatever path was recorded.
        from pathlib import Path

        assert Path(updated.output_crop_path).is_file()

        import cv2

        written = cv2.imread(str(updated.output_crop_path), cv2.IMREAD_UNCHANGED)
        assert written.shape == (200, 300)
        assert (written == anchor_env["low_img"][300:500, 400:700]).all()

    def test_patches_the_manifest_record_in_place(self, anchor_env):
        request = ManualAnchorRequest(
            low_click_x=400, low_click_y=300, low_display_width=1000, low_display_height=800,
            high_click_x=0, high_click_y=0, high_display_width=600, high_display_height=400,
        )
        apply_manual_anchor(
            item=anchor_env["item"], request=request,
            input_root=anchor_env["input_root"], output_root=anchor_env["output_root"],
            decisions_path=anchor_env["decisions_path"],
            run_id="2026-09-18T01:00:00Z-manualrun", pipeline_version="0.1.0",
        )
        records = read_manifest_json(anchor_env["manifest_path"])
        assert len(records) == 1
        assert records[0].status == "matched"
        assert records[0].registration_method == "manual_anchor"
        # Fields not touched by the manual override must survive untouched.
        assert records[0].pair_kind == "adjacent"
        assert records[0].sample == "Sample"

    def test_records_an_accept_decision(self, anchor_env):
        request = ManualAnchorRequest(
            low_click_x=400, low_click_y=300, low_display_width=1000, low_display_height=800,
            high_click_x=0, high_click_y=0, high_display_width=600, high_display_height=400,
        )
        apply_manual_anchor(
            item=anchor_env["item"], request=request,
            input_root=anchor_env["input_root"], output_root=anchor_env["output_root"],
            decisions_path=anchor_env["decisions_path"],
            run_id="2026-09-18T01:00:00Z-manualrun", pipeline_version="0.1.0",
            actor="human",
        )
        history = read_decision_history(anchor_env["decisions_path"])
        assert len(history) == 1
        assert history[0].decision == "accept"
        assert history[0].actor == "human"

    def test_records_claude_code_as_actor_when_specified(self, anchor_env):
        request = ManualAnchorRequest(
            low_click_x=400, low_click_y=300, low_display_width=1000, low_display_height=800,
            high_click_x=0, high_click_y=0, high_display_width=600, high_display_height=400,
        )
        apply_manual_anchor(
            item=anchor_env["item"], request=request,
            input_root=anchor_env["input_root"], output_root=anchor_env["output_root"],
            decisions_path=anchor_env["decisions_path"],
            run_id="2026-09-18T01:00:00Z-manualrun", pipeline_version="0.1.0",
            actor="claude-code",
        )
        history = read_decision_history(anchor_env["decisions_path"])
        assert history[0].actor == "claude-code"

    def test_raises_and_writes_nothing_when_too_little_of_the_box_is_inside_the_frame(self, anchor_env):
        # Low-mag image is 1000x800. crop_w=300, crop_h=200 (scale 0.5 of
        # the 600x400 high-mag image). x_min=985 leaves 15 of 300 columns
        # (5%) inside the frame, below the 10% partial-crop minimum.
        request = ManualAnchorRequest(
            low_click_x=985, low_click_y=300, low_display_width=1000, low_display_height=800,
            high_click_x=0, high_click_y=0, high_display_width=600, high_display_height=400,
        )
        with pytest.raises(ValueError):
            apply_manual_anchor(
                item=anchor_env["item"], request=request,
                input_root=anchor_env["input_root"], output_root=anchor_env["output_root"],
                decisions_path=anchor_env["decisions_path"],
                run_id="2026-09-18T01:00:00Z-manualrun", pipeline_version="0.1.0",
            )
        # Manifest and decisions must be untouched on a rejected override.
        records = read_manifest_json(anchor_env["manifest_path"])
        assert records[0].status == "skipped_low_confidence"
        assert read_decision_history(anchor_env["decisions_path"]) == []

    def test_raises_when_item_has_no_low_image(self, anchor_env):
        item_without_low_image = anchor_env["item"].__class__(
            **{**anchor_env["item"].__dict__, "low_image": None},
        )
        request = ManualAnchorRequest(
            low_click_x=400, low_click_y=300, low_display_width=1000, low_display_height=800,
            high_click_x=0, high_click_y=0, high_display_width=600, high_display_height=400,
        )
        with pytest.raises(ValueError):
            apply_manual_anchor(
                item=item_without_low_image, request=request,
                input_root=anchor_env["input_root"], output_root=anchor_env["output_root"],
                decisions_path=anchor_env["decisions_path"],
                run_id="2026-09-18T01:00:00Z-manualrun", pipeline_version="0.1.0",
            )

    def test_rejects_a_low_image_path_that_escapes_input_root(self, anchor_env, tmp_path):
        # Code-review finding (LOW): review_app.py's GET routes resolve the
        # identical item.low_image/high_image fields through a
        # containment-checked helper as defense in depth against a
        # corrupted/hand-edited manifest.json -- apply_manual_anchor read
        # the same two fields with no equivalent check. Not client-
        # reachable today (the client only ever sends pair_key), but
        # worth the same belt-and-suspenders treatment for consistency.
        # Same dimensions as anchor_env's real low-mag image, so a request
        # that would otherwise succeed only fails if the path-escape
        # itself is what's rejected -- not a coincidental bounds failure
        # from a mismatched image size.
        outside_secret = tmp_path / "outside_secret.tif"
        _write_solid_image(outside_secret, width=1000, height=800)
        item_with_escaping_path = anchor_env["item"].__class__(
            **{**anchor_env["item"].__dict__, "low_image": "../outside_secret.tif"},
        )
        request = ManualAnchorRequest(
            low_click_x=400, low_click_y=300, low_display_width=1000, low_display_height=800,
            high_click_x=0, high_click_y=0, high_display_width=600, high_display_height=400,
        )
        with pytest.raises(ValueError):
            apply_manual_anchor(
                item=item_with_escaping_path, request=request,
                input_root=anchor_env["input_root"], output_root=anchor_env["output_root"],
                decisions_path=anchor_env["decisions_path"],
                run_id="2026-09-18T01:00:00Z-manualrun", pipeline_version="0.1.0",
            )


@pytest.fixture
def reprocess_env(tmp_path):
    from magniprep.discovery import discover_samples
    from magniprep.pipeline import run_sample

    input_root = tmp_path / "input"
    output_root = tmp_path / "output"
    decisions_path = tmp_path / "reviews" / "review_decisions.jsonl"

    _write_solid_image(input_root / "Sample" / "10x" / "10x-1.tif", width=800, height=600, value=90)
    _write_solid_image(input_root / "Sample" / "20x" / "20x-1.tif", width=400, height=300, value=90)

    samples = discover_samples(input_root)
    assert len(samples) == 1
    sample = samples[0]

    config = PipelineConfig()
    registration_config = RegistrationConfig()
    chain_config = ChainConfig()
    run_sample(sample, input_root, output_root, config, registration_config, chain_config, run_id="baseline-run")

    return dict(
        input_root=input_root, output_root=output_root, decisions_path=decisions_path,
        config=config, registration_config=registration_config, chain_config=chain_config,
    )


def _load_the_one_review_item(output_root):
    from magniprep.review_store import load_review_queue

    items = load_review_queue(output_root)
    assert len(items) == 1
    return items[0]


class TestReprocessFlaggedPairs:
    def test_reprocessing_an_unmodified_pair_reports_unchanged(self, reprocess_env):
        item = _load_the_one_review_item(reprocess_env["output_root"])
        save_review(reprocess_env["decisions_path"], item, decision="regenerate", notes="please retry")

        outcomes = reprocess_flagged_pairs(
            output_root=reprocess_env["output_root"], input_root=reprocess_env["input_root"],
            decisions_path=reprocess_env["decisions_path"], config=reprocess_env["config"],
            registration_config=reprocess_env["registration_config"], chain_config=reprocess_env["chain_config"],
            run_id="reprocess-run-1",
        )
        # The registration algorithm is deterministic and nothing about the
        # input changed between the baseline run and this reprocess -- the
        # common case, and the one advisor flagged as needing to be
        # surfaced explicitly rather than silently treated like a fresh
        # pending result.
        assert len(outcomes) == 1
        assert outcomes[0].pair_key == item.pair_key
        assert outcomes[0].changed is False

    def test_reprocessing_keeps_the_layout_suggestion_of_the_old_record(self, reprocess_env):
        from dataclasses import replace

        from magniprep.manifest import patch_manifest_record, pair_output_dir

        item = _load_the_one_review_item(reprocess_env["output_root"])
        manifest_path = pair_output_dir(reprocess_env["output_root"], item.sample, item.low_mag, item.high_mag) / "manifest.json"
        (old,) = read_manifest_json(manifest_path)
        patch_manifest_record(manifest_path, replace(old, layout_x=11, layout_y=22, layout_agreeing_tiles=3))
        save_review(reprocess_env["decisions_path"], item, decision="regenerate", notes="n")
        outcomes = reprocess_flagged_pairs(
            output_root=reprocess_env["output_root"], input_root=reprocess_env["input_root"],
            decisions_path=reprocess_env["decisions_path"], config=reprocess_env["config"],
            registration_config=reprocess_env["registration_config"], chain_config=reprocess_env["chain_config"],
            run_id="reprocess-run-layout",
        )
        assert (outcomes[0].new_record.layout_x, outcomes[0].new_record.layout_y) == (11, 22)
        (stored,) = read_manifest_json(manifest_path)
        assert (stored.layout_x, stored.layout_y, stored.layout_agreeing_tiles) == (11, 22, 3)

    def test_excludes_manual_needed_pairs(self, reprocess_env):
        item = _load_the_one_review_item(reprocess_env["output_root"])
        save_review(reprocess_env["decisions_path"], item, decision="manual_needed", notes="needs a human anchor")

        outcomes = reprocess_flagged_pairs(
            output_root=reprocess_env["output_root"], input_root=reprocess_env["input_root"],
            decisions_path=reprocess_env["decisions_path"], config=reprocess_env["config"],
            registration_config=reprocess_env["registration_config"], chain_config=reprocess_env["chain_config"],
            run_id="reprocess-run-2",
        )
        assert outcomes == []

    def test_excludes_pairs_with_no_decision_or_an_accept_decision(self, reprocess_env):
        item = _load_the_one_review_item(reprocess_env["output_root"])
        save_review(reprocess_env["decisions_path"], item, decision="accept")

        outcomes = reprocess_flagged_pairs(
            output_root=reprocess_env["output_root"], input_root=reprocess_env["input_root"],
            decisions_path=reprocess_env["decisions_path"], config=reprocess_env["config"],
            registration_config=reprocess_env["registration_config"], chain_config=reprocess_env["chain_config"],
            run_id="reprocess-run-3",
        )
        assert outcomes == []

    def test_only_the_latest_decision_per_pair_governs_reprocessing(self, reprocess_env):
        # Append-only history: an earlier "regenerate" followed by a later
        # "accept" must NOT be reprocessed -- read_latest_decisions'
        # last-write-wins view is what governs, not "was regenerate ever
        # recorded".
        item = _load_the_one_review_item(reprocess_env["output_root"])
        save_review(reprocess_env["decisions_path"], item, decision="regenerate", notes="first look")
        save_review(reprocess_env["decisions_path"], item, decision="accept", notes="changed my mind")

        outcomes = reprocess_flagged_pairs(
            output_root=reprocess_env["output_root"], input_root=reprocess_env["input_root"],
            decisions_path=reprocess_env["decisions_path"], config=reprocess_env["config"],
            registration_config=reprocess_env["registration_config"], chain_config=reprocess_env["chain_config"],
            run_id="reprocess-run-4",
        )
        assert outcomes == []

    def test_reprocessing_patches_the_manifest_with_a_fresh_run_id(self, reprocess_env):
        item = _load_the_one_review_item(reprocess_env["output_root"])
        save_review(reprocess_env["decisions_path"], item, decision="regenerate")

        reprocess_flagged_pairs(
            output_root=reprocess_env["output_root"], input_root=reprocess_env["input_root"],
            decisions_path=reprocess_env["decisions_path"], config=reprocess_env["config"],
            registration_config=reprocess_env["registration_config"], chain_config=reprocess_env["chain_config"],
            run_id="reprocess-run-5",
        )
        manifest_path = pair_output_dir(reprocess_env["output_root"], "Sample", 10, 20) / "manifest.json"
        records = read_manifest_json(manifest_path)
        assert len(records) == 1
        assert records[0].run_id == "reprocess-run-5"

    def test_a_per_pair_failure_does_not_abort_other_flagged_pairs(self, tmp_path, monkeypatch):
        # Code-review finding (HIGH): pipeline.run_sample wraps its own
        # per-pair resolve_high_image call in try/except specifically so
        # "every OTHER already-resolved pair... must still reach the
        # manifest on disk" -- reprocess_flagged_pairs must give the same
        # guarantee for the identical call, or one bad pair (e.g. a
        # cv2.imwrite failure writing its crop, one of the concrete
        # failure modes cited in review) silently freezes every OTHER
        # flagged pair in the same batch at "regenerate" forever with no
        # outcome reported for any of them.
        from magniprep.discovery import discover_samples
        from magniprep.pipeline import run_sample
        from magniprep.review_store import load_review_queue
        import magniprep.pipeline as pipeline_module

        input_root = tmp_path / "input"
        output_root = tmp_path / "output"
        decisions_path = tmp_path / "reviews" / "review_decisions.jsonl"

        _write_solid_image(input_root / "SampleA" / "10x" / "10x-1.tif", width=800, height=600, value=90)
        _write_solid_image(input_root / "SampleA" / "20x" / "20x-1.tif", width=400, height=300, value=90)
        _write_solid_image(input_root / "SampleB" / "10x" / "10x-1.tif", width=800, height=600, value=90)
        _write_solid_image(input_root / "SampleB" / "20x" / "20x-1.tif", width=400, height=300, value=90)

        config, reg_config, chain_config = PipelineConfig(), RegistrationConfig(), ChainConfig()
        for sample in discover_samples(input_root):
            run_sample(sample, input_root, output_root, config, reg_config, chain_config, run_id="baseline")

        items = load_review_queue(output_root)
        assert len(items) == 2
        for item in items:
            save_review(decisions_path, item, decision="regenerate", notes="please retry")

        # Simulate a write failure (e.g. disk full) for exactly one
        # sample's crop write, leaving the other sample's write to behave
        # normally -- this exercises resolve_high_image's own write_crop
        # call, the same call pipeline.run_sample already isolates
        # per-pair.
        real_write_crop = pipeline_module.write_crop

        def flaky_write_crop(image, box, output_path):
            if "SampleB" in str(output_path):
                raise OSError("simulated disk-full failure writing SampleB's crop")
            return real_write_crop(image, box, output_path)

        monkeypatch.setattr(pipeline_module, "write_crop", flaky_write_crop)

        outcomes = reprocess_flagged_pairs(
            output_root=output_root, input_root=input_root, decisions_path=decisions_path,
            config=config, registration_config=reg_config, chain_config=chain_config, run_id="reprocess-1",
        )

        assert len(outcomes) == 2
        by_sample = {o.sample: o for o in outcomes}
        assert by_sample["SampleA"].error is None
        assert by_sample["SampleA"].new_record is not None
        assert by_sample["SampleB"].error is not None
        assert "disk-full" in by_sample["SampleB"].error
        assert by_sample["SampleB"].new_record is None
        assert by_sample["SampleB"].changed is False

        # SampleA's manifest must still have been patched despite SampleB's failure.
        manifest_path_a = pair_output_dir(output_root, "SampleA", 10, 20) / "manifest.json"
        records_a = read_manifest_json(manifest_path_a)
        assert records_a[0].run_id == "reprocess-1"

    def test_a_missing_sample_directory_is_reported_as_an_error_outcome_not_silently_skipped(self, reprocess_env):
        item = _load_the_one_review_item(reprocess_env["output_root"])
        save_review(reprocess_env["decisions_path"], item, decision="regenerate")

        import shutil
        shutil.rmtree(reprocess_env["input_root"] / "Sample")

        outcomes = reprocess_flagged_pairs(
            output_root=reprocess_env["output_root"], input_root=reprocess_env["input_root"],
            decisions_path=reprocess_env["decisions_path"], config=reprocess_env["config"],
            registration_config=reprocess_env["registration_config"], chain_config=reprocess_env["chain_config"],
            run_id="reprocess-run-6",
        )
        assert len(outcomes) == 1
        assert outcomes[0].error is not None
        assert outcomes[0].new_record is None

    def test_an_unreadable_high_mag_image_is_reported_as_an_error_outcome_not_silently_skipped(self, reprocess_env):
        item = _load_the_one_review_item(reprocess_env["output_root"])
        save_review(reprocess_env["decisions_path"], item, decision="regenerate")

        (reprocess_env["input_root"] / "Sample" / "20x" / "20x-1.tif").unlink()

        outcomes = reprocess_flagged_pairs(
            output_root=reprocess_env["output_root"], input_root=reprocess_env["input_root"],
            decisions_path=reprocess_env["decisions_path"], config=reprocess_env["config"],
            registration_config=reprocess_env["registration_config"], chain_config=reprocess_env["chain_config"],
            run_id="reprocess-run-7",
        )
        assert len(outcomes) == 1
        assert outcomes[0].error is not None
        assert outcomes[0].new_record is None


class TestManualAnchorClearsVerificationFields:
    def test_a_manually_anchored_record_carries_no_stale_verification_results(self, anchor_env):
        stale = _matched_record(
            out_of_frame_overhang_x=276, out_of_frame_overhang_y=0,
            sift_agreement="disagree", sift_dx=-40.0, sift_dy=3.0, sift_inliers=12, sift_scale_ratio=0.99,
        )
        write_manifest_json([stale], anchor_env["manifest_path"])
        request = ManualAnchorRequest(
            low_click_x=400, low_click_y=300, low_display_width=1000, low_display_height=800,
            high_click_x=0, high_click_y=0, high_display_width=600, high_display_height=400,
        )
        updated = apply_manual_anchor(
            item=anchor_env["item"], request=request,
            input_root=anchor_env["input_root"], output_root=anchor_env["output_root"],
            decisions_path=anchor_env["decisions_path"], run_id="r1", pipeline_version="0.1.0",
        )
        for record in (updated, read_manifest_json(anchor_env["manifest_path"])[0]):
            assert record.out_of_frame_overhang_x is None and record.out_of_frame_overhang_y is None
            assert record.sift_agreement is None and record.sift_dx is None
            assert record.sift_inliers is None and record.sift_scale_ratio is None


class TestPreviewManualAnchor:
    def _request(self, low_x, low_y, high_x=0, high_y=0):
        return ManualAnchorRequest(
            low_click_x=low_x, low_click_y=low_y, low_display_width=1000, low_display_height=800,
            high_click_x=high_x, high_click_y=high_y, high_display_width=600, high_display_height=400,
        )

    def test_in_bounds_click_pair_reports_the_box_with_no_overflow(self, anchor_env):
        preview = preview_manual_anchor(
            anchor_env["item"], self._request(400, 300), anchor_env["input_root"],
        )
        assert preview.box == CropBox(x_min=400, y_min=300, x_max=699, y_max=499)
        assert preview.in_bounds is True
        assert (preview.low_width, preview.low_height) == (1000, 800)
        assert (preview.overflow_left, preview.overflow_top, preview.overflow_right, preview.overflow_bottom) == (0, 0, 0, 0)

    def test_box_touching_the_last_pixel_exactly_is_in_bounds(self, anchor_env):
        preview = preview_manual_anchor(
            anchor_env["item"], self._request(700, 600), anchor_env["input_root"],
        )
        assert preview.box.x_max == 999 and preview.box.y_max == 799
        assert preview.in_bounds is True

    def test_box_past_the_right_and_bottom_edges_reports_pixel_overflow(self, anchor_env):
        preview = preview_manual_anchor(
            anchor_env["item"], self._request(900, 700), anchor_env["input_root"],
        )
        assert preview.in_bounds is False
        assert preview.overflow_right == 200  # x_max 1199 vs last pixel 999
        assert preview.overflow_bottom == 100  # y_max 899 vs last pixel 799
        assert preview.overflow_left == 0 and preview.overflow_top == 0

    def test_box_past_the_left_and_top_edges_reports_pixel_overflow(self, anchor_env):
        # High-mag click at (200, 100) => offset 200*0.5=100, 100*0.5=50
        # from the box origin; low click (10, 10) => x_min=-90, y_min=-40.
        preview = preview_manual_anchor(
            anchor_env["item"], self._request(10, 10, high_x=200, high_y=100), anchor_env["input_root"],
        )
        assert preview.in_bounds is False
        assert preview.overflow_left == 90
        assert preview.overflow_top == 40

    def test_preview_writes_nothing(self, anchor_env):
        before = anchor_env["manifest_path"].read_bytes()
        preview_manual_anchor(anchor_env["item"], self._request(900, 700), anchor_env["input_root"])
        assert anchor_env["manifest_path"].read_bytes() == before
        assert not anchor_env["decisions_path"].exists()
        assert not any(anchor_env["output_root"].rglob("crops/*"))

    def test_preview_and_apply_agree_on_the_box(self, anchor_env):
        request = self._request(400, 300)
        preview = preview_manual_anchor(anchor_env["item"], request, anchor_env["input_root"])
        updated = apply_manual_anchor(
            item=anchor_env["item"], request=request,
            input_root=anchor_env["input_root"], output_root=anchor_env["output_root"],
            decisions_path=anchor_env["decisions_path"], run_id="r1", pipeline_version="0.1.0",
        )
        assert updated.crop_box == preview.box

    def test_rejects_an_item_with_no_low_mag_image(self, anchor_env):
        from dataclasses import replace
        item = replace(anchor_env["item"], low_image=None)
        with pytest.raises(ValueError):
            preview_manual_anchor(item, self._request(400, 300), anchor_env["input_root"])


class TestPartialAnchorCrop:
    """Unit P / Unit U: an anchor whose box overhangs the low-mag frame still
    produces a crop at the box's full intended size -- synthetic background-
    fill pixels stand in for the part that doesn't exist -- as long as enough
    of the tile is inside the frame to trust the placement at all."""

    def _request(self, low_x, low_y, high_x=0, high_y=0):
        return ManualAnchorRequest(
            low_click_x=low_x, low_click_y=low_y, low_display_width=1000, low_display_height=800,
            high_click_x=high_x, high_click_y=high_y, high_display_width=600, high_display_height=400,
        )

    def _apply(self, env, request):
        return apply_manual_anchor(
            item=env["item"], request=request,
            input_root=env["input_root"], output_root=env["output_root"],
            decisions_path=env["decisions_path"],
            run_id="2026-09-18T01:00:00Z-manualrun", pipeline_version="0.1.0",
        )

    def test_preview_of_an_overhanging_box_is_applicable_and_reports_the_visible_part(self, anchor_env):
        # Box x 900..1199, y 700..899 in a 1000x800 frame: 100x100 of 300x200 visible.
        preview = preview_manual_anchor(anchor_env["item"], self._request(900, 700), anchor_env["input_root"])
        assert preview.in_bounds is False
        assert preview.applicable is True
        assert preview.visible_box == CropBox(x_min=900, y_min=700, x_max=999, y_max=799)
        assert preview.visible_fraction == pytest.approx(100 * 100 / (300 * 200))

    def test_preview_of_a_fully_inside_box_is_applicable_with_fraction_one(self, anchor_env):
        preview = preview_manual_anchor(anchor_env["item"], self._request(400, 300), anchor_env["input_root"])
        assert preview.applicable is True
        assert preview.visible_fraction == 1.0
        assert preview.visible_box == preview.box

    def test_preview_below_the_minimum_visible_fraction_is_not_applicable(self, anchor_env):
        preview = preview_manual_anchor(anchor_env["item"], self._request(985, 300), anchor_env["input_root"])
        assert preview.applicable is False
        assert preview.visible_fraction == pytest.approx(15 / 300)

    def test_preview_with_no_overlap_at_all_is_not_applicable(self, anchor_env):
        preview = preview_manual_anchor(anchor_env["item"], self._request(1200, 300), anchor_env["input_root"])
        assert preview.applicable is False
        assert preview.visible_box is None
        assert preview.visible_fraction == 0.0

    def test_apply_writes_the_full_padded_crop(self, anchor_env):
        import cv2
        from pathlib import Path

        updated = self._apply(anchor_env, self._request(900, 700))
        assert updated.status == "matched"
        assert updated.crop_box == CropBox(x_min=900, y_min=700, x_max=1199, y_max=899)
        written = cv2.imread(str(Path(updated.output_crop_path)), cv2.IMREAD_UNCHANGED)
        assert written.shape == (200, 300)
        assert (written[:100, :100] == anchor_env["low_img"][700:800, 900:1000]).all()
        assert (written[100:, :] == 255).all()  # past the bottom edge: synthetic fill
        assert (written[:, 100:] == 255).all()  # past the right edge: synthetic fill

    def test_apply_pads_with_the_configured_background_fill_value(self, anchor_env):
        import cv2
        from pathlib import Path

        updated = apply_manual_anchor(
            item=anchor_env["item"], request=self._request(900, 700),
            input_root=anchor_env["input_root"], output_root=anchor_env["output_root"],
            decisions_path=anchor_env["decisions_path"],
            run_id="2026-09-18T01:00:00Z-manualrun", pipeline_version="0.1.0",
            background_fill_value=50,
        )
        written = cv2.imread(str(Path(updated.output_crop_path)), cv2.IMREAD_UNCHANGED)
        assert (written[100:, :] == 50).all()
        assert (written[:, 100:] == 50).all()

    def test_apply_records_the_full_intended_box_and_says_the_crop_is_partial(self, anchor_env):
        updated = self._apply(anchor_env, self._request(900, 700))
        assert updated.intended_box == CropBox(x_min=900, y_min=700, x_max=1199, y_max=899)
        assert updated.crop_box == updated.intended_box
        assert "partial" in updated.reason
        assert "200px past the right edge" in updated.reason

    def test_apply_of_a_box_fully_inside_records_no_intended_box(self, anchor_env):
        updated = self._apply(anchor_env, self._request(400, 300))
        assert updated.intended_box is None
        assert "partial" not in updated.reason

    def test_apply_accepts_a_negative_origin_like_the_honeybee_case(self, anchor_env):
        # High click (400, 200) => offset (200, 100); low click (100, 300) => x_min=-100.
        updated = self._apply(anchor_env, self._request(100, 300, high_x=400, high_y=200))
        assert updated.intended_box == CropBox(x_min=-100, y_min=200, x_max=199, y_max=399)
        assert updated.crop_box == updated.intended_box

    def test_apply_with_no_overlap_raises_and_writes_nothing(self, anchor_env):
        with pytest.raises(ValueError):
            self._apply(anchor_env, self._request(1200, 300))
        assert read_manifest_json(anchor_env["manifest_path"])[0].status == "skipped_low_confidence"
        assert read_decision_history(anchor_env["decisions_path"]) == []


class TestManualPlacement:
    """Unit Q: the operator drags the scaled high-mag tile over the low-mag
    image; the request is just the tile origin in low-mag source pixels."""

    def _apply(self, env, x, y):
        return apply_manual_anchor(
            item=env["item"], request=ManualPlacementRequest(x_min=x, y_min=y),
            input_root=env["input_root"], output_root=env["output_root"],
            decisions_path=env["decisions_path"],
            run_id="2026-09-18T01:00:00Z-placement", pipeline_version="0.1.0",
        )

    def test_preview_puts_a_tile_sized_box_at_the_requested_origin(self, anchor_env):
        # 600x400 high-mag at scale 0.5 => 300x200 tile.
        preview = preview_manual_anchor(anchor_env["item"], ManualPlacementRequest(120, 340), anchor_env["input_root"])
        assert preview.box == CropBox(x_min=120, y_min=340, x_max=419, y_max=539)
        assert preview.in_bounds is True and preview.applicable is True

    def test_preview_of_an_overhanging_placement_is_a_partial_crop(self, anchor_env):
        preview = preview_manual_anchor(anchor_env["item"], ManualPlacementRequest(-100, 300), anchor_env["input_root"])
        assert preview.overflow_left == 100
        assert preview.applicable is True
        assert preview.visible_fraction == pytest.approx(200 / 300)

    def test_fractional_origins_are_rounded_to_whole_pixels(self, anchor_env):
        preview = preview_manual_anchor(anchor_env["item"], ManualPlacementRequest(120.6, 340.4), anchor_env["input_root"])
        assert (preview.box.x_min, preview.box.y_min) == (121, 340)

    def test_apply_writes_the_crop_and_records_a_manual_anchor(self, anchor_env):
        import cv2
        from pathlib import Path

        updated = self._apply(anchor_env, 120, 340)
        assert updated.registration_method == "manual_anchor" and updated.status == "matched"
        assert updated.crop_box == CropBox(x_min=120, y_min=340, x_max=419, y_max=539)
        assert updated.intended_box is None
        written = cv2.imread(str(Path(updated.output_crop_path)), cv2.IMREAD_UNCHANGED)
        assert (written == anchor_env["low_img"][340:540, 120:420]).all()
        assert [d.decision for d in read_decision_history(anchor_env["decisions_path"])] == ["accept"]

    def test_apply_of_an_overhanging_placement_keeps_the_intended_origin(self, anchor_env):
        updated = self._apply(anchor_env, -100, 300)
        assert updated.intended_box == CropBox(x_min=-100, y_min=300, x_max=199, y_max=499)
        assert updated.crop_box == updated.intended_box

    def test_apply_with_too_little_overlap_raises_and_writes_nothing(self, anchor_env):
        with pytest.raises(ValueError):
            self._apply(anchor_env, 985, 300)
        assert read_decision_history(anchor_env["decisions_path"]) == []


class TestReprocessScopedToOneObject:
    def _run(self, env, sample):
        return reprocess_flagged_pairs(
            output_root=env["output_root"], input_root=env["input_root"],
            decisions_path=env["decisions_path"], config=env["config"],
            registration_config=env["registration_config"], chain_config=env["chain_config"],
            run_id="reprocess-scoped", sample=sample,
        )

    def test_only_flagged_pairs_of_the_named_object_are_reprocessed(self, reprocess_env):
        item = _load_the_one_review_item(reprocess_env["output_root"])
        save_review(reprocess_env["decisions_path"], item, decision="regenerate", notes="n")
        assert self._run(reprocess_env, "SomeOtherObject") == []
        assert len(self._run(reprocess_env, item.sample)) == 1

    def test_no_sample_means_every_object(self, reprocess_env):
        item = _load_the_one_review_item(reprocess_env["output_root"])
        save_review(reprocess_env["decisions_path"], item, decision="regenerate", notes="n")
        assert len(self._run(reprocess_env, None)) == 1


class TestReprocessResolvesExternalObjects:
    def test_a_flagged_pair_of_an_external_object_is_found_via_the_registry(self, tmp_path):
        from magniprep.discovery import discover_sample
        from magniprep.object_paths import register_external_object
        from magniprep.pipeline import run_sample

        external = tmp_path / "elsewhere" / "Gadget"
        output_root = tmp_path / "output"
        decisions_path = tmp_path / "reviews" / "review_decisions.jsonl"
        _write_solid_image(external / "10x" / "10x-1.tif", width=800, height=600, value=90)
        _write_solid_image(external / "20x" / "20x-1.tif", width=400, height=300, value=90)
        sample = discover_sample(external.parent, external)
        config, registration_config, chain_config = PipelineConfig(), RegistrationConfig(), ChainConfig()
        run_sample(sample, external.parent, output_root, config, registration_config, chain_config, run_id="baseline")
        register_external_object(decisions_path.parent / "external_objects.json", "Gadget", external)

        item = _load_the_one_review_item(output_root)
        save_review(decisions_path, item, decision="regenerate", notes="n")
        outcomes = reprocess_flagged_pairs(
            output_root=output_root, input_root=tmp_path / "unrelated_root", decisions_path=decisions_path,
            config=config, registration_config=registration_config, chain_config=chain_config, run_id="r2",
        )
        assert len(outcomes) == 1 and outcomes[0].error is None
