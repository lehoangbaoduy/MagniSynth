"""Tests for magniprep.labels (Unit L): a ground-truth set built from human
manual anchors and human Accepts, plus a harness that scores a matcher
against it. Accepts are weaker evidence than anchors (a quick Accept can be
wrong), so every label carries its source and results are scored per source.
"""
import cv2
import numpy as np
import pytest

from magniprep.geometry import CropBox
from magniprep.labels import (
    LabelledPair, LabelResult, baseline_matcher, collect_labels, evaluate_labels, summarise,
)
from magniprep.manifest import ManifestRecord, pair_output_dir, write_manifest_json
from magniprep.review_store import ReviewItem, compute_pair_key, save_review

SAMPLE, LOW, HIGH = "Sample", "Sample/10x/10x-1.tif", "Sample/20x/20x-1.tif"


def _record(**overrides):
    defaults = dict(
        sample=SAMPLE, low_mag=10, high_mag=20, low_image=LOW, high_image=HIGH,
        pair_kind="adjacent", status="matched", crop_box=CropBox(300, 200, 599, 399), scale=0.5,
        confidence=1.4, confidence_threshold_used=1.5, registration_method="pyramid_ncc",
        chain_hops=(), chain_intermediate_images=(), reason="ok", output_crop_path="x.tif",
        run_id="run-1", pipeline_version="0.1.0",
    )
    defaults.update(overrides)
    return ManifestRecord(**defaults)


def _decide(decisions_path, record, decision, run_id=None, box="record"):
    item = ReviewItem(
        pair_key=compute_pair_key(record.sample, record.low_mag, record.high_mag, record.high_image),
        sample=record.sample, low_mag=record.low_mag, high_mag=record.high_mag,
        high_image=record.high_image, low_image=record.low_image,
        output_crop_path=record.output_crop_path,
        crop_box=record.crop_box if box == "record" else box,
        confidence=record.confidence, status=record.status, reason=record.reason,
        run_id=run_id or record.run_id,
    )
    save_review(decisions_path, item, decision=decision, actor="human")


@pytest.fixture
def env(tmp_path):
    return tmp_path / "output", tmp_path / "reviews" / "decisions.jsonl"


def _write(output_root, *records):
    write_manifest_json(list(records), pair_output_dir(output_root, SAMPLE, 10, 20) / "manifest.json")


class TestLabelsAndReset:
    def test_a_reset_drops_an_accepted_label_but_keeps_a_manual_anchor_label(self, env):
        from magniprep.review_store import reset_all_reviews

        output_root, decisions = env
        anchor = _record(registration_method="manual_anchor", confidence=None)
        other = _record(high_image="Sample/20x/20x-2.tif")
        _write(output_root, anchor, other)
        _decide(decisions, anchor, "accept")
        _decide(decisions, other, "accept")
        assert len(collect_labels(output_root, decisions)) == 2
        reset_all_reviews(output_root, decisions)
        assert [l.source for l in collect_labels(output_root, decisions)] == ["manual_anchor"]

    def test_an_explicit_rejection_after_the_anchor_removes_its_label(self, env):
        output_root, decisions = env
        anchor = _record(registration_method="manual_anchor", confidence=None)
        _write(output_root, anchor)
        _decide(decisions, anchor, "accept")
        _decide(decisions, anchor, "regenerate")
        assert collect_labels(output_root, decisions) == []


class TestCollectLabels:
    def test_an_accepted_automatic_crop_becomes_an_accepted_label_at_its_box_origin(self, env):
        output_root, decisions = env
        record = _record()
        _write(output_root, record)
        _decide(decisions, record, "accept")
        labels = collect_labels(output_root, decisions)
        assert len(labels) == 1
        assert (labels[0].x_min, labels[0].y_min, labels[0].source) == (300, 200, "accepted")
        assert labels[0].low_image == LOW and labels[0].high_image == HIGH

    def test_a_manual_anchor_is_labelled_manual_anchor(self, env):
        output_root, decisions = env
        record = _record(registration_method="manual_anchor", confidence=None)
        _write(output_root, record)
        _decide(decisions, record, "accept")
        assert [l.source for l in collect_labels(output_root, decisions)] == ["manual_anchor"]

    def test_a_partial_manual_anchor_uses_the_intended_origin_not_the_clipped_one(self, env):
        output_root, decisions = env
        record = _record(
            registration_method="manual_anchor", confidence=None,
            crop_box=CropBox(0, 200, 199, 399), intended_box=CropBox(-100, 200, 199, 399),
        )
        _write(output_root, record)
        _decide(decisions, record, "accept")
        (label,) = collect_labels(output_root, decisions)
        assert (label.x_min, label.y_min) == (-100, 200)

    @pytest.mark.parametrize("decision", ["regenerate", "manual_needed"])
    def test_non_accept_decisions_give_no_label(self, env, decision):
        output_root, decisions = env
        record = _record()
        _write(output_root, record)
        _decide(decisions, record, decision)
        assert collect_labels(output_root, decisions) == []

    def test_only_the_latest_decision_counts(self, env):
        output_root, decisions = env
        record = _record()
        _write(output_root, record)
        _decide(decisions, record, "accept")
        _decide(decisions, record, "regenerate")
        assert collect_labels(output_root, decisions) == []

    def test_an_accept_of_an_older_run_is_stale_after_a_reprocess(self, env):
        output_root, decisions = env
        old = _record(run_id="run-1")
        _decide(decisions, old, "accept")
        _write(output_root, _record(run_id="run-2", crop_box=CropBox(10, 10, 309, 209)))
        assert collect_labels(output_root, decisions) == []

    def test_an_accept_of_a_different_box_is_stale(self, env):
        output_root, decisions = env
        record = _record()
        _write(output_root, record)
        _decide(decisions, record, "accept", box=CropBox(1, 1, 300, 200))
        assert collect_labels(output_root, decisions) == []

    def test_a_record_with_no_crop_box_gives_no_label(self, env):
        output_root, decisions = env
        record = _record(status="out_of_frame", crop_box=None, output_crop_path=None)
        _write(output_root, record)
        _decide(decisions, record, "accept")
        assert collect_labels(output_root, decisions) == []

    def test_an_accepted_out_of_frame_padded_crop_gives_no_label(self, env):
        # Security/code review finding on Unit U: out_of_frame and
        # skipped_out_of_bounds crops are a heuristic reconstruction (the
        # original box shifted by an estimated overhang, or just the
        # out-of-bounds box itself) with synthetic background fill, not a
        # verified pixel match -- an Accept on one is not equivalent
        # evidence to an Accept on a normal in-bounds automatic crop, and
        # must not become a label at all (same rationale as excluding
        # no_plausible_match from padding in the first place: a heuristic
        # guess must not masquerade as ground truth).
        output_root, decisions = env
        box = CropBox(300, 200, 599, 399)
        record = _record(status="out_of_frame", crop_box=box, intended_box=box)
        _write(output_root, record)
        _decide(decisions, record, "accept")
        assert collect_labels(output_root, decisions) == []

    def test_an_accepted_skipped_out_of_bounds_padded_crop_gives_no_label(self, env):
        output_root, decisions = env
        box = CropBox(300, 200, 599, 399)
        record = _record(status="skipped_out_of_bounds", crop_box=box, intended_box=box)
        _write(output_root, record)
        _decide(decisions, record, "accept")
        assert collect_labels(output_root, decisions) == []

    def test_a_missing_decisions_file_gives_no_labels(self, env):
        output_root, decisions = env
        _write(output_root, _record())
        assert collect_labels(output_root, decisions) == []


def _texture(h, w, seed):
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w), np.float32)
    for sigma, weight in ((3, 1.0), (10, 1.5), (30, 2.0)):
        img += weight * cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), sigma) * sigma
    img = (img - img.min()) / (img.max() - img.min())
    return (img * 255).astype(np.uint8)


@pytest.fixture
def images(tmp_path):
    low = _texture(800, 1000, seed=7)
    high = cv2.resize(low[200:400, 300:600], (600, 400), interpolation=cv2.INTER_LINEAR)
    root = tmp_path / "input"
    for rel, img in ((LOW, low), (HIGH, high)):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(root / rel), img)
    return root


def _label(x=300, y=200, source="manual_anchor"):
    return LabelledPair(
        pair_key="k", sample=SAMPLE, low_mag=10, high_mag=20, low_image=LOW, high_image=HIGH,
        x_min=x, y_min=y, source=source,
    )


class TestEvaluateLabels:
    def test_the_baseline_matcher_recovers_a_known_position(self, images):
        (result,) = evaluate_labels([_label()], images, baseline_matcher)
        assert result.error is None
        assert result.error_px == pytest.approx(0, abs=3)
        assert result.hit is True

    def test_a_wrong_label_scores_as_a_miss_with_the_pixel_distance(self, images):
        (result,) = evaluate_labels([_label(x=300 + 30, y=200 + 40)], images, baseline_matcher, hit_px=25)
        assert result.error_px == pytest.approx(50, abs=3)
        assert result.hit is False

    def test_a_matcher_that_raises_is_reported_as_a_miss_not_a_crash(self, images):
        def broken(low, high, scale):
            raise ValueError("boom")

        (result,) = evaluate_labels([_label()], images, broken)
        assert result.hit is False and result.error_px is None
        assert "boom" in result.error

    def test_a_missing_image_is_reported_as_a_miss(self, tmp_path):
        (result,) = evaluate_labels([_label()], tmp_path, baseline_matcher)
        assert result.hit is False and result.error is not None

    def test_a_label_path_escaping_the_input_root_is_refused(self, images):
        bad = LabelledPair(
            pair_key="k", sample=SAMPLE, low_mag=10, high_mag=20, low_image="../../etc/passwd",
            high_image=HIGH, x_min=0, y_min=0, source="accepted",
        )
        (result,) = evaluate_labels([bad], images, baseline_matcher)
        assert result.hit is False and "escapes" in result.error

    def test_a_partial_label_with_a_negative_origin_is_scored_by_origin(self, images):
        # Matcher predicts within the frame; a label origin off-frame is just far away.
        (result,) = evaluate_labels([_label(x=-100, y=200)], images, baseline_matcher)
        assert result.error_px == pytest.approx(400, abs=3)


class TestSummarise:
    def _result(self, source, error_px, hit):
        return LabelResult(label=_label(source=source), predicted_x=0, predicted_y=0, error_px=error_px, hit=hit, error=None)

    def test_scores_each_source_separately_and_overall(self):
        results = [
            self._result("manual_anchor", 2.0, True), self._result("manual_anchor", 400.0, False),
            self._result("accepted", 0.0, True),
        ]
        summary = summarise(results)
        assert summary["manual_anchor"]["n"] == 2 and summary["manual_anchor"]["hit_rate"] == 0.5
        assert summary["manual_anchor"]["median_error_px"] == 201.0
        assert summary["accepted"]["hit_rate"] == 1.0
        assert summary["all"]["n"] == 3

    def test_errors_without_a_prediction_count_as_misses_and_are_excluded_from_the_median(self):
        failed = LabelResult(label=_label(), predicted_x=None, predicted_y=None, error_px=None, hit=False, error="boom")
        summary = summarise([failed, self._result("manual_anchor", 4.0, True)])
        assert summary["manual_anchor"]["n"] == 2
        assert summary["manual_anchor"]["hit_rate"] == 0.5
        assert summary["manual_anchor"]["median_error_px"] == 4.0

    def test_an_empty_result_list_summarises_to_zero_labels(self):
        assert summarise([]) == {"all": {"n": 0, "hit_rate": None, "median_error_px": None}}


class TestEvaluateCli:
    def test_reports_per_source_scores_and_exports_labels(self, env, images, tmp_path, capsys):
        import json

        from magniprep.evaluate import main

        output_root, decisions = env
        record = _record(registration_method="manual_anchor", confidence=None)
        _write(output_root, record)
        _decide(decisions, record, "accept")
        labels_out = tmp_path / "labels.json"
        code = main([str(output_root), str(images), "--decisions-path", str(decisions), "--labels-out", str(labels_out)])
        assert code == 0
        report = capsys.readouterr().out
        assert "manual_anchor" in report and "hit_rate" in report
        exported = json.loads(labels_out.read_text())
        assert exported[0]["source"] == "manual_anchor" and exported[0]["x_min"] == 300

    def test_with_no_labels_says_so_and_exits_cleanly(self, env, images, capsys):
        from magniprep.evaluate import main

        output_root, decisions = env
        assert main([str(output_root), str(images), "--decisions-path", str(decisions)]) == 0
        assert "no labels" in capsys.readouterr().out.lower()
