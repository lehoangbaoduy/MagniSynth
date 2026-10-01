"""Tests for magniprep.pipeline (spec MAGNI-DOM-005, FR2/FR3/FR6/FR7/FR11).

Focuses on the genuinely new logic in this unit: multi-candidate low-mag
selection (a real problem beyond chaining's own already-scoped
intermediate-selection question — see module docstring), per-pair status
precedence (no_plausible_match > out_of_bounds > confidence gate), and
wiring discovery/chaining/registration/geometry/cropper/manifest together.
Lower-level math (registration accuracy, chain composition, crop-box
formulas) is already covered by Units B/C/D's own test suites and isn't
re-proven here — these tests use monkeypatched registration for
determinism except where a real end-to-end synthetic run is the point.
"""
from pathlib import Path

import numpy as np
import pytest

from magniprep.config import PipelineConfig
from magniprep.discovery import DiscoveredImage, MagnificationLevel, Sample
from magniprep.geometry import CropBox
from magniprep.registration import RegistrationConfig, RegistrationResult
from magniprep.chaining import ChainConfig
from magniprep.verification import OutOfFrameResult, SiftCheck, VerificationConfig


def _reg_result(x_min, y_min, confidence=5.0, peak_best=0.9, peak_second=0.2, peak_at_final=0.9):
    return RegistrationResult(
        x_min=x_min, y_min=y_min, confidence=confidence, peak_best=peak_best,
        peak_second=peak_second, peak_at_final=peak_at_final, method="pyramid_ncc",
    )


class TestSelectLowMagCandidate:
    def test_single_candidate_is_returned_without_comparison(self, monkeypatch):
        import magniprep.pipeline as pipeline_module

        result = _reg_result(10, 10, peak_best=0.3)  # low peak_best is fine, nothing to compare against
        monkeypatch.setattr(pipeline_module, "register", lambda *a, **k: result)

        selection = pipeline_module.select_low_mag_candidate(
            high_img=np.zeros((8, 8), dtype=np.uint8),
            candidates={"only.tif": np.zeros((8, 8), dtype=np.uint8)},
            scale=0.5,
            registration_config=RegistrationConfig(),
            candidate_confidence_floor=1.0,
        )
        assert selection == ("only.tif", result)

    def test_returns_the_clear_winner_among_multiple_candidates(self, monkeypatch):
        import magniprep.pipeline as pipeline_module

        results = {
            "a.tif": _reg_result(1, 1, peak_best=0.9),
            "b.tif": _reg_result(2, 2, peak_best=0.2),
        }
        candidates = {"a.tif": np.zeros((8, 8), dtype=np.uint8), "b.tif": np.zeros((8, 8), dtype=np.uint8)}

        def fake_register(low_img, high_img, scale, config=None):
            for path, cand in candidates.items():
                if cand is low_img:
                    return results[path]
            raise AssertionError("unexpected candidate")

        monkeypatch.setattr(pipeline_module, "register", fake_register)
        selection = pipeline_module.select_low_mag_candidate(
            high_img=np.zeros((8, 8), dtype=np.uint8), candidates=candidates, scale=0.5,
            registration_config=RegistrationConfig(), candidate_confidence_floor=1.0,
        )
        assert selection == ("a.tif", results["a.tif"])

    def test_returns_none_when_no_candidates_given(self, monkeypatch):
        import magniprep.pipeline as pipeline_module

        selection = pipeline_module.select_low_mag_candidate(
            high_img=np.zeros((8, 8), dtype=np.uint8), candidates={}, scale=0.5,
            registration_config=RegistrationConfig(), candidate_confidence_floor=1.0,
        )
        assert selection is None

    def test_returns_none_when_top_two_candidates_are_exactly_tied(self, monkeypatch):
        # Found necessary after Unit D's real-data honeybee test: an
        # arbitrary, unrelated candidate pairing can still produce a
        # plausible-looking but meaningless result. When there is no
        # genuine (non-tied) best candidate, this must not silently commit
        # to whichever one happened to sort first.
        import magniprep.pipeline as pipeline_module

        tied = _reg_result(1, 1, peak_best=0.5)
        candidates = {"a.tif": np.zeros((8, 8), dtype=np.uint8), "b.tif": np.zeros((8, 8), dtype=np.uint8)}
        monkeypatch.setattr(pipeline_module, "register", lambda *a, **k: tied)

        selection = pipeline_module.select_low_mag_candidate(
            high_img=np.zeros((8, 8), dtype=np.uint8), candidates=candidates, scale=0.5,
            registration_config=RegistrationConfig(), candidate_confidence_floor=1.0,
        )
        assert selection is None


class TestDetermineStatus:
    def test_no_plausible_match_takes_priority_over_everything_else(self):
        import magniprep.pipeline as pipeline_module

        config = PipelineConfig(no_plausible_match_floor=0.5, default_to_manual_review=False, confidence_threshold=1.0)
        status, reason = pipeline_module.determine_status(
            confidence=5.0, peak_at_final=0.1, box_in_bounds=True, config=config
        )
        assert status == "no_plausible_match"
        assert reason is not None

    def test_out_of_bounds_takes_priority_over_confidence(self):
        import magniprep.pipeline as pipeline_module

        config = PipelineConfig(no_plausible_match_floor=0.0, default_to_manual_review=False, confidence_threshold=1.0)
        status, reason = pipeline_module.determine_status(
            confidence=5.0, peak_at_final=0.9, box_in_bounds=False, config=config
        )
        assert status == "skipped_out_of_bounds"

    def test_defaults_to_manual_review_regardless_of_confidence(self):
        import magniprep.pipeline as pipeline_module

        config = PipelineConfig()  # default_to_manual_review=True
        status, reason = pipeline_module.determine_status(
            confidence=100.0, peak_at_final=0.99, box_in_bounds=True, config=config
        )
        assert status == "skipped_low_confidence"
        assert "manual review" in reason.lower()

    def test_matches_when_manual_review_disabled_and_confidence_above_threshold(self):
        import magniprep.pipeline as pipeline_module

        config = PipelineConfig(default_to_manual_review=False, confidence_threshold=1.5, no_plausible_match_floor=0.0)
        status, reason = pipeline_module.determine_status(
            confidence=2.0, peak_at_final=0.9, box_in_bounds=True, config=config
        )
        assert status == "matched"
        assert reason is None

    def test_skips_low_confidence_when_manual_review_disabled_and_below_threshold(self):
        import magniprep.pipeline as pipeline_module

        config = PipelineConfig(default_to_manual_review=False, confidence_threshold=1.5, no_plausible_match_floor=0.0)
        status, reason = pipeline_module.determine_status(
            confidence=1.0, peak_at_final=0.9, box_in_bounds=True, config=config
        )
        assert status == "skipped_low_confidence"
        assert "threshold" in reason.lower()


class TestDetermineStatusOutOfFrame:
    def test_out_of_frame_takes_priority_over_the_confidence_gate_and_in_bounds(self):
        import magniprep.pipeline as pipeline_module

        config = PipelineConfig(default_to_manual_review=False, confidence_threshold=1.0)
        status, reason = pipeline_module.determine_status(
            confidence=5.0, peak_at_final=0.9, box_in_bounds=True, config=config, out_of_frame=True
        )
        assert status == "out_of_frame"
        assert "frame" in reason.lower()

    def test_no_plausible_match_still_outranks_out_of_frame(self):
        import magniprep.pipeline as pipeline_module

        config = PipelineConfig(no_plausible_match_floor=0.5)
        status, _ = pipeline_module.determine_status(
            confidence=5.0, peak_at_final=0.1, box_in_bounds=True, config=config, out_of_frame=True
        )
        assert status == "no_plausible_match"

    def test_out_of_frame_outranks_skipped_out_of_bounds(self):
        import magniprep.pipeline as pipeline_module

        status, _ = pipeline_module.determine_status(
            confidence=5.0, peak_at_final=0.9, box_in_bounds=False, config=PipelineConfig(), out_of_frame=True
        )
        assert status == "out_of_frame"

    def test_defaults_to_not_out_of_frame(self):
        import magniprep.pipeline as pipeline_module

        status, _ = pipeline_module.determine_status(
            confidence=5.0, peak_at_final=0.9, box_in_bounds=True, config=PipelineConfig()
        )
        assert status == "skipped_low_confidence"


class TestResolveHighImage:
    """resolve_high_image is the per-(sample, low_mag, high_mag, one specific
    high-mag image) entry point: selects a low-mag candidate, registers
    (directly or via chaining), determines status, crops if matched."""

    def _sample_levels(self):
        img5 = np.full((100, 100), 50, dtype=np.uint8)
        img10 = np.full((100, 100), 60, dtype=np.uint8)
        img20 = np.full((100, 100), 70, dtype=np.uint8)
        return {5: {"5x.tif": img5}, 10: {"10x-1.tif": img10}, 20: {"20x-1.tif": img20}}

    def test_adjacent_pair_produces_a_matched_record_and_writes_a_crop(self, monkeypatch, tmp_path):
        import magniprep.pipeline as pipeline_module

        images_by_level = self._sample_levels()
        result = _reg_result(10, 10, confidence=3.0, peak_best=0.9)
        monkeypatch.setattr(pipeline_module, "register", lambda *a, **k: result)

        config = PipelineConfig(default_to_manual_review=False, confidence_threshold=1.0, no_plausible_match_floor=0.0)
        record = pipeline_module.resolve_high_image(
            sample_name="TestSample", low_mag=5, high_mag=10,
            high_path="10x-1.tif", high_img=images_by_level[10]["10x-1.tif"],
            images_by_level=images_by_level, output_root=tmp_path,
            config=config, registration_config=RegistrationConfig(), chain_config=ChainConfig(),
            run_id="run1",
        )
        assert record.pair_kind == "adjacent"
        assert record.status == "matched"
        assert record.crop_box == CropBox(x_min=10, y_min=10, x_max=59, y_max=59)  # 10x native size at scale 0.5
        assert record.output_crop_path is not None
        from pathlib import Path
        assert Path(record.output_crop_path).is_file()

    def test_writes_a_real_crop_even_when_routed_to_manual_review(self, monkeypatch, tmp_path):
        # A stakeholder needs to visually compare the algorithm's actual
        # cropped output against the real high-mag capture to judge
        # correctness -- that comparison is impossible if crop files only
        # exist for status="matched", since the default (and, pre-Phase-7-
        # calibration, only trustworthy) status is skipped_low_confidence.
        # A crop file existing no longer means "accepted"; only `status`
        # carries that meaning now.
        import magniprep.pipeline as pipeline_module

        images_by_level = self._sample_levels()
        result = _reg_result(10, 10, confidence=0.5, peak_best=0.6)
        monkeypatch.setattr(pipeline_module, "register", lambda *a, **k: result)

        config = PipelineConfig(default_to_manual_review=True)
        record = pipeline_module.resolve_high_image(
            sample_name="TestSample", low_mag=5, high_mag=10,
            high_path="10x-1.tif", high_img=images_by_level[10]["10x-1.tif"],
            images_by_level=images_by_level, output_root=tmp_path,
            config=config, registration_config=RegistrationConfig(), chain_config=ChainConfig(),
            run_id="run1",
        )
        assert record.status == "skipped_low_confidence"
        assert record.output_crop_path is not None
        from pathlib import Path
        assert Path(record.output_crop_path).is_file()

    def test_out_of_bounds_record_still_carries_the_computed_box_for_diagnosis(self, monkeypatch, tmp_path):
        # code-reviewer M1 / plan §5 step 6 and §6's table: an out-of-
        # bounds pair must be "logged with the invalid box for diagnostic
        # purposes" -- the one status the plan names by name as needing
        # the box, yet it was the only non-error status the code dropped
        # crop_box for.
        #
        # Unit U: an out-of-bounds box is exactly the "legitimately runs
        # past the frame edge" case the professor's background-padding
        # requirement targets -- it now gets a real, full-size, padded crop
        # (not just a diagnostic box with no file), the same change made
        # for out_of_frame below.
        import magniprep.pipeline as pipeline_module

        images_by_level = self._sample_levels()
        images_by_level[5]["5x.tif"][:, :] = 10  # distinguishable from the white (255) padding
        # x_min=90 -> crop [90:140) on a 100-wide low image -> out of bounds.
        result = _reg_result(90, 10, confidence=3.0, peak_best=0.9)
        monkeypatch.setattr(pipeline_module, "register", lambda *a, **k: result)

        config = PipelineConfig(default_to_manual_review=False, confidence_threshold=1.0)
        record = pipeline_module.resolve_high_image(
            sample_name="TestSample", low_mag=5, high_mag=10,
            high_path="10x-1.tif", high_img=images_by_level[10]["10x-1.tif"],
            images_by_level=images_by_level, output_root=tmp_path,
            config=config, registration_config=RegistrationConfig(), chain_config=ChainConfig(),
            run_id="run1",
        )
        assert record.status == "skipped_out_of_bounds"
        assert record.crop_box == CropBox(x_min=90, y_min=10, x_max=139, y_max=59)
        assert record.intended_box == record.crop_box
        assert record.output_crop_path is not None
        import cv2
        crop = cv2.imread(record.output_crop_path, cv2.IMREAD_UNCHANGED)
        assert crop.shape == (50, 50)  # full intended size, not clipped to the 10 real columns
        assert np.all(crop[:, :10] == 10)  # real pixels (x in [90,100)) at their correct relative position
        assert np.all(crop[:, 10:] == 255)  # the rest is background padding (default fill value)

    def test_skip_level_pair_chains_through_the_selected_intermediate(self, monkeypatch, tmp_path):
        import magniprep.pipeline as pipeline_module

        images_by_level = self._sample_levels()
        hop1 = _reg_result(5, 5, confidence=4.0, peak_best=0.8)   # 10x within 5x
        hop2 = _reg_result(3, 3, confidence=3.0, peak_best=0.8)   # 20x within 10x
        direct = _reg_result(4, 4, confidence=2.0, peak_best=0.7)  # 20x within 5x directly (close to composed)

        call_log = []

        def fake_register(low_img, high_img, scale, config=None):
            call_log.append(scale)
            if scale == 5 / 10:
                return hop1
            if scale == 10 / 20:
                return hop2
            if scale == 5 / 20:
                return direct
            raise AssertionError(f"unexpected scale {scale}")

        monkeypatch.setattr(pipeline_module, "register", fake_register)

        config = PipelineConfig(default_to_manual_review=True)  # status irrelevant here; testing pair_kind/hops
        record = pipeline_module.resolve_high_image(
            sample_name="TestSample", low_mag=5, high_mag=20,
            high_path="20x-1.tif", high_img=images_by_level[20]["20x-1.tif"],
            images_by_level=images_by_level, output_root=tmp_path,
            config=config, registration_config=RegistrationConfig(), chain_config=ChainConfig(),
            run_id="run1",
        )
        assert record.pair_kind == "skip_level_chained"
        assert record.chain_hops == ("5x->10x", "10x->20x")
        # Sample-prefixed, matching the low_image/high_image convention elsewhere.
        assert record.chain_intermediate_images == ("TestSample/10x-1.tif",)

    def test_falls_back_to_direct_when_intermediate_level_has_no_images(self, monkeypatch, tmp_path):
        import magniprep.pipeline as pipeline_module

        images_by_level = {5: {"5x.tif": np.full((100, 100), 50, dtype=np.uint8)},
                            20: {"20x-1.tif": np.full((100, 100), 70, dtype=np.uint8)}}
        direct = _reg_result(4, 4, confidence=2.0, peak_best=0.7)
        monkeypatch.setattr(pipeline_module, "register", lambda *a, **k: direct)

        config = PipelineConfig()
        record = pipeline_module.resolve_high_image(
            sample_name="TestSample", low_mag=5, high_mag=20,
            high_path="20x-1.tif", high_img=images_by_level[20]["20x-1.tif"],
            images_by_level=images_by_level, output_root=tmp_path,
            config=config, registration_config=RegistrationConfig(), chain_config=ChainConfig(),
            run_id="run1",
        )
        assert record.pair_kind == "skip_level_direct"
        assert record.chain_hops == ()

    def test_partial_intermediate_selection_does_not_leak_into_a_direct_fallback_record(
        self, monkeypatch, tmp_path,
    ):
        # code-reviewer M3: a 5x->40x pair with a confident 20x candidate
        # but NO confident 10x candidate should fall back to direct
        # registration (resolve_skip_level_pair's own "all intermediates
        # must be present" check) -- but _select_chain_images had already
        # found and kept the 20x selection before that fallback decision
        # was made, so a naive record still listed 20x as a used
        # intermediate despite pair_kind being skip_level_direct, falsely
        # implying it contributed to the crop.
        import magniprep.pipeline as pipeline_module

        img5 = np.full((100, 100), 50, dtype=np.uint8)
        img10 = np.full((100, 100), 55, dtype=np.uint8)
        img20 = np.full((100, 100), 60, dtype=np.uint8)
        img40 = np.full((100, 100), 70, dtype=np.uint8)
        images_by_level = {5: {"5x.tif": img5}, 10: {"10x-1.tif": img10},
                            20: {"20x-1.tif": img20}, 40: {"40x-1.tif": img40}}

        # A single 20x candidate always "wins" its own selection trivially
        # (select_low_mag_candidate returns a lone candidate unconditionally);
        # the 10x level below has none for the 20x image to further chain
        # through -- register() is only ever invoked for the final direct
        # 5x->40x fallback registration in this scenario.
        direct = _reg_result(6, 6, confidence=2.0, peak_best=0.7)
        monkeypatch.setattr(pipeline_module, "register", lambda *a, **k: direct)

        config = PipelineConfig()
        record = pipeline_module.resolve_high_image(
            sample_name="TestSample", low_mag=5, high_mag=40,
            high_path="40x-1.tif", high_img=img40,
            images_by_level={5: {"5x.tif": img5}, 20: {"20x-1.tif": img20}, 40: {"40x-1.tif": img40}},
            output_root=tmp_path, config=config, registration_config=RegistrationConfig(),
            chain_config=ChainConfig(), run_id="run1",
        )
        assert record.pair_kind == "skip_level_direct"
        assert record.chain_intermediate_images == ()

    def test_no_low_mag_candidate_available_produces_error_status(self, monkeypatch, tmp_path):
        import magniprep.pipeline as pipeline_module

        images_by_level = {10: {"10x-1.tif": np.full((100, 100), 60, dtype=np.uint8)}}  # no 5x at all
        config = PipelineConfig()
        record = pipeline_module.resolve_high_image(
            sample_name="TestSample", low_mag=5, high_mag=10,
            high_path="10x-1.tif", high_img=images_by_level[10]["10x-1.tif"],
            images_by_level=images_by_level, output_root=tmp_path,
            config=config, registration_config=RegistrationConfig(), chain_config=ChainConfig(),
            run_id="run1",
        )
        assert record.status == "error"
        assert record.crop_box is None


class TestResolveHighImageVerification:
    """Unit K wiring: out-of-frame detection and the SIFT cross-check run
    inside resolve_high_image and land in the manifest record."""

    def _levels(self):
        return TestResolveHighImage()._sample_levels()

    def _resolve(self, pipeline_module, tmp_path, low_mag=5, high_mag=10, high_path="10x-1.tif", config=None):
        images_by_level = self._levels()
        return pipeline_module.resolve_high_image(
            sample_name="TestSample", low_mag=low_mag, high_mag=high_mag,
            high_path=high_path, high_img=images_by_level[high_mag][high_path],
            images_by_level=images_by_level, output_root=tmp_path,
            config=config or PipelineConfig(), registration_config=RegistrationConfig(),
            chain_config=ChainConfig(), run_id="run1",
        )

    def _patch(self, monkeypatch, pipeline_module, reg, oof=None, sift=None, spy=None):
        monkeypatch.setattr(pipeline_module, "register", lambda *a, **k: reg)

        def fake_oof(*args, **kwargs):
            if spy is not None:
                spy.append(("oof", args, kwargs))
            return oof or OutOfFrameResult(False, 0, 0)

        def fake_sift(*args, **kwargs):
            if spy is not None:
                spy.append(("sift", args, kwargs))
            return sift or SiftCheck("unavailable", None, None, None, None)

        monkeypatch.setattr(pipeline_module, "detect_out_of_frame", fake_oof)
        monkeypatch.setattr(pipeline_module, "sift_cross_check", fake_sift)

    def test_out_of_frame_tile_now_gets_a_padded_crop_shifted_by_the_overhang(self, monkeypatch, tmp_path):
        # Unit U (professor's requirement, via the stakeholder): a tile that
        # genuinely runs past the low-mag frame should still produce a crop
        # the reviewer can compare against the real high-mag capture -- full
        # intended size, with background padding standing in for the part
        # that doesn't exist -- rather than no crop at all.
        import magniprep.pipeline as pipeline_module

        # 100x100 low (filled 50 by _sample_levels -- distinguishable from
        # the white/255 padding), template 50x50 -> valid x range [0, 50];
        # x_min=50 is clamped (in bounds).
        self._patch(monkeypatch, pipeline_module, _reg_result(50, 10, peak_at_final=0.7),
                    oof=OutOfFrameResult(True, 30, 0))
        record = self._resolve(pipeline_module, tmp_path)
        assert record.status == "out_of_frame"
        # The clamped box (x_min=50) shifted right by the estimated overhang (30px).
        assert record.crop_box == CropBox(x_min=80, y_min=10, x_max=129, y_max=59)
        assert record.intended_box == record.crop_box
        assert (record.out_of_frame_overhang_x, record.out_of_frame_overhang_y) == (30, 0)
        assert "extends past" in record.reason
        assert record.output_crop_path is not None
        import cv2
        crop = cv2.imread(record.output_crop_path, cv2.IMREAD_UNCHANGED)
        assert crop.shape == (50, 50)
        assert np.all(crop[:, :20] == 50)  # real pixels (x in [80,100)) at their correct relative position
        assert np.all(crop[:, 20:] == 255)  # the rest is background padding

    def test_out_of_frame_reconstruction_uses_the_exact_clamp_boundary_not_the_noisy_matched_position(
        self, monkeypatch, tmp_path
    ):
        # Code review finding: the matched box's x_min is only guaranteed to
        # be WITHIN clamp_tolerance_px (default 3) of the true boundary
        # (verification._clamp_side), not exactly equal to it. Using the
        # matched position as the shift origin (box.x_min + overhang) can
        # land up to clamp_tolerance_px short of the true intended origin.
        # Here the match is clamped to 48 (within 3px of the true boundary,
        # 50 = low_w(100) - template_w(50)) instead of landing exactly on
        # it -- the reconstruction must still use the exact boundary (50),
        # giving intended_x_min = 50 + 30 = 80, not 48 + 30 = 78.
        import magniprep.pipeline as pipeline_module

        self._patch(monkeypatch, pipeline_module, _reg_result(48, 10, peak_at_final=0.7),
                    oof=OutOfFrameResult(True, 30, 0))
        record = self._resolve(pipeline_module, tmp_path)
        assert record.status == "out_of_frame"
        assert record.intended_box.x_min == 80
        assert record.crop_box == record.intended_box

    def test_a_stale_crop_from_an_earlier_run_is_overwritten_when_the_pair_becomes_out_of_frame(
        self, monkeypatch, tmp_path
    ):
        # A reprocess can turn a previously-cropped pair into out_of_frame;
        # the old (wrong-region) crop must not linger as stale content --
        # it's now overwritten with the correct (padded) crop at the same
        # path, rather than deleted outright.
        import magniprep.pipeline as pipeline_module
        from magniprep.cropper import crop_filename
        from magniprep.manifest import pair_output_dir

        stale = pair_output_dir(tmp_path, "TestSample", 5, 10) / "crops" / crop_filename("10x-1", "5x", ".tif")
        stale.parent.mkdir(parents=True)
        stale.write_bytes(b"old wrong crop")
        self._patch(monkeypatch, pipeline_module, _reg_result(50, 10, peak_at_final=0.7),
                    oof=OutOfFrameResult(True, 30, 0))
        record = self._resolve(pipeline_module, tmp_path)
        assert record.status == "out_of_frame"
        assert stale.exists()
        assert stale.read_bytes() != b"old wrong crop"

    def test_out_of_frame_removes_a_stale_crop_before_attempting_the_write_even_if_the_write_then_fails(
        self, monkeypatch, tmp_path
    ):
        # Security review finding: before Unit U, out_of_frame unconditionally
        # unlinked any stale crop (no write was ever attempted for that
        # status). Now that out_of_frame writes a real padded crop, the same
        # removal must still happen BEFORE the write is attempted -- a write
        # failure (disk full, permission denied) must not leave an earlier
        # run's wrong-region crop sitting at this path looking current, even
        # though the manifest record correctly becomes status="error".
        import magniprep.cropper as cropper_module
        import magniprep.pipeline as pipeline_module
        from magniprep.cropper import crop_filename
        from magniprep.manifest import pair_output_dir

        stale = pair_output_dir(tmp_path, "TestSample", 5, 10) / "crops" / crop_filename("10x-1", "5x", ".tif")
        stale.parent.mkdir(parents=True)
        stale.write_bytes(b"old wrong crop")
        monkeypatch.setattr(cropper_module.cv2, "imwrite", lambda *a, **k: False)
        self._patch(monkeypatch, pipeline_module, _reg_result(50, 10, peak_at_final=0.7),
                    oof=OutOfFrameResult(True, 30, 0))
        with pytest.raises(OSError):
            self._resolve(pipeline_module, tmp_path)
        assert not stale.exists()

    def test_an_in_frame_tile_keeps_its_crop_and_records_no_overhang(self, monkeypatch, tmp_path):
        import magniprep.pipeline as pipeline_module

        self._patch(monkeypatch, pipeline_module, _reg_result(10, 10))
        record = self._resolve(pipeline_module, tmp_path)
        assert record.status == "skipped_low_confidence"
        assert record.output_crop_path is not None
        assert record.out_of_frame_overhang_x is None and record.out_of_frame_overhang_y is None

    def test_the_sift_result_is_recorded_without_changing_status_or_the_crop(self, monkeypatch, tmp_path):
        import magniprep.pipeline as pipeline_module

        sift = SiftCheck("disagree", dx=-40.0, dy=3.0, inliers=12, scale_ratio=0.99)
        self._patch(monkeypatch, pipeline_module, _reg_result(10, 10), sift=sift)
        record = self._resolve(pipeline_module, tmp_path)
        assert record.status == "skipped_low_confidence"
        assert record.output_crop_path is not None
        assert record.sift_agreement == "disagree"
        assert (record.sift_dx, record.sift_dy, record.sift_inliers, record.sift_scale_ratio) == (-40.0, 3.0, 12, 0.99)

    def test_an_unavailable_sift_check_is_recorded_as_unavailable_with_no_numbers(self, monkeypatch, tmp_path):
        import magniprep.pipeline as pipeline_module

        self._patch(monkeypatch, pipeline_module, _reg_result(10, 10))
        record = self._resolve(pipeline_module, tmp_path)
        assert record.sift_agreement == "unavailable"
        assert record.sift_dx is None and record.sift_inliers is None

    def test_out_of_frame_detection_is_skipped_when_the_box_is_already_out_of_bounds(self, monkeypatch, tmp_path):
        import magniprep.pipeline as pipeline_module

        spy = []
        self._patch(monkeypatch, pipeline_module, _reg_result(90, 10), spy=spy)
        record = self._resolve(pipeline_module, tmp_path)
        assert record.status == "skipped_out_of_bounds"
        assert [name for name, *_ in spy if name == "oof"] == []

    def test_no_plausible_match_is_not_relabelled_out_of_frame(self, monkeypatch, tmp_path):
        import magniprep.pipeline as pipeline_module

        self._patch(monkeypatch, pipeline_module, _reg_result(50, 10, peak_at_final=0.1),
                    oof=OutOfFrameResult(True, 30, 0))
        record = self._resolve(pipeline_module, tmp_path, config=PipelineConfig(no_plausible_match_floor=0.5))
        assert record.status == "no_plausible_match"
        assert record.out_of_frame_overhang_x is None

    def test_no_plausible_match_with_an_out_of_bounds_box_keeps_the_old_no_crop_behaviour(
        self, monkeypatch, tmp_path,
    ):
        # Unit U's padding is scoped to out_of_frame/skipped_out_of_bounds
        # only: no_plausible_match means the match itself isn't trustworthy,
        # independent of geometry, so an out-of-bounds no_plausible_match
        # box keeps getting no crop at all (unchanged), not a padded one --
        # padding a known-garbage match would mask it behind a plausible-
        # looking image instead of surfacing it for review.
        import magniprep.pipeline as pipeline_module

        self._patch(monkeypatch, pipeline_module, _reg_result(200, 10, peak_at_final=0.1))
        record = self._resolve(pipeline_module, tmp_path, config=PipelineConfig(no_plausible_match_floor=0.5))
        assert record.status == "no_plausible_match"
        assert record.crop_box == CropBox(x_min=200, y_min=10, x_max=249, y_max=59)  # kept for diagnosis, as before
        assert record.intended_box is None
        assert record.output_crop_path is None

    def test_the_background_fill_value_is_configurable(self, monkeypatch, tmp_path):
        import magniprep.pipeline as pipeline_module

        self._patch(monkeypatch, pipeline_module, _reg_result(50, 10, peak_at_final=0.7),
                    oof=OutOfFrameResult(True, 30, 0))
        record = self._resolve(pipeline_module, tmp_path, config=PipelineConfig(background_fill_value=0))
        import cv2
        crop = cv2.imread(record.output_crop_path, cv2.IMREAD_UNCHANGED)
        assert np.all(crop[:, 20:] == 0)

    def test_the_verification_config_is_passed_through_to_both_checks(self, monkeypatch, tmp_path):
        import magniprep.pipeline as pipeline_module

        spy = []
        custom = VerificationConfig(min_overhang_px=77, sift_agreement_px=9.0)
        self._patch(monkeypatch, pipeline_module, _reg_result(50, 10), spy=spy)
        self._resolve(pipeline_module, tmp_path, config=PipelineConfig(verification=custom))
        for name, args, kwargs in spy:
            assert any(a is custom for a in args) or any(v is custom for v in kwargs.values()), name

    def test_chained_pairs_are_checked_at_the_final_composed_position(self, monkeypatch, tmp_path):
        import magniprep.pipeline as pipeline_module

        hop1 = _reg_result(5, 5, confidence=4.0)
        hop2 = _reg_result(3, 3, confidence=3.0)
        direct = _reg_result(4, 4, confidence=2.0)

        def fake_register(low_img, high_img, scale, config=None):
            return {5 / 10: hop1, 10 / 20: hop2, 5 / 20: direct}[scale]

        monkeypatch.setattr(pipeline_module, "register", fake_register)
        spy = []
        monkeypatch.setattr(
            pipeline_module, "sift_cross_check",
            lambda *a, **k: spy.append(a) or SiftCheck("unavailable", None, None, None, None),
        )
        monkeypatch.setattr(
            pipeline_module, "detect_out_of_frame", lambda *a, **k: OutOfFrameResult(False, 0, 0),
        )
        record = self._resolve(pipeline_module, tmp_path, low_mag=5, high_mag=20, high_path="20x-1.tif")
        assert record.pair_kind == "skip_level_chained"
        assert len(spy) == 1
        _, _, scale, x_min, y_min = spy[0][:5]
        assert scale == 5 / 20
        assert (x_min, y_min) == (record.crop_box.x_min, record.crop_box.y_min)


class TestRunSampleEndToEnd:
    def test_produces_expected_manifest_and_output_structure_on_synthetic_sample(self, tmp_path, monkeypatch):
        import cv2

        import magniprep.pipeline as pipeline_module
        from magniprep.synthetic_ground_truth import make_synthetic_pair

        input_root = tmp_path / "input"
        sample_dir = input_root / "Synth Sample"
        sample_dir.mkdir(parents=True)

        rng = np.random.default_rng(3)
        five_x = np.random.default_rng(1).integers(0, 255, size=(480, 640), dtype=np.uint8)
        pair_10 = make_synthetic_pair(five_x, scale=0.5, rng=rng, crop_xy=(100, 80))
        ten_x = pair_10.high_img

        cv2.imwrite(str(sample_dir / "5x.tif"), five_x)
        (sample_dir / "10x").mkdir()
        cv2.imwrite(str(sample_dir / "10x" / "10x-1.tif"), ten_x)

        from magniprep.discovery import discover_samples

        samples = discover_samples(input_root)
        assert len(samples) == 1
        sample = samples[0]

        output_root = tmp_path / "output"
        config = PipelineConfig(default_to_manual_review=False, confidence_threshold=0.5, no_plausible_match_floor=0.0)
        records = pipeline_module.run_sample(
            sample, input_root=input_root, output_root=output_root, config=config,
            registration_config=RegistrationConfig(), chain_config=ChainConfig(), run_id="run1",
        )

        assert len(records) == 1
        record = records[0]
        assert record.status == "matched"
        assert record.low_image == "Synth Sample/5x.tif"
        assert record.high_image == "Synth Sample/10x/10x-1.tif"

        from pathlib import Path
        assert Path(record.output_crop_path).is_file()
        manifest_dir = output_root / "Synth Sample" / "5x_to_10x"
        assert (manifest_dir / "manifest.json").is_file()
        assert (manifest_dir / "manifest_summary.csv").is_file()

    def test_excluded_and_unreadable_images_are_recorded_and_persisted_to_the_pair_manifest(
        self, tmp_path,
    ):
        # Plan FR9/§6: "!"-marked files are recorded as excluded_input in
        # the manifest. Plan FR7/§7: EVERY attempted result -- matched,
        # skipped, or failed -- is written to the machine-readable
        # manifest, not just returned in memory; a record that only
        # exists in the in-memory return value and never reaches disk
        # violates "the manifest is the audit trail" (§7 line 264).
        import cv2

        input_root = tmp_path / "input"
        sample_dir = input_root / "Synth Sample"
        sample_dir.mkdir(parents=True)

        rng = np.random.default_rng(3)
        five_x = np.random.default_rng(1).integers(0, 255, size=(480, 640), dtype=np.uint8)
        from magniprep.synthetic_ground_truth import make_synthetic_pair
        pair_10 = make_synthetic_pair(five_x, scale=0.5, rng=rng, crop_xy=(100, 80))

        cv2.imwrite(str(sample_dir / "5x.tif"), five_x)
        (sample_dir / "10x").mkdir()
        cv2.imwrite(str(sample_dir / "10x" / "10x-1.tif"), pair_10.high_img)
        cv2.imwrite(str(sample_dir / "10x" / "10x-2!bad.tif"), pair_10.high_img)
        # A file discovery will find but that isn't valid image data --
        # simulates a corrupt/unreadable capture (not an exclusion marker).
        (sample_dir / "10x" / "10x-3.tif").write_bytes(b"not a real image")

        from magniprep.discovery import discover_samples
        samples = discover_samples(input_root)
        sample = samples[0]

        output_root = tmp_path / "output"
        config = PipelineConfig(default_to_manual_review=False, confidence_threshold=0.5)
        import magniprep.pipeline as pipeline_module
        records = pipeline_module.run_sample(
            sample, input_root=input_root, output_root=output_root, config=config,
            registration_config=RegistrationConfig(), chain_config=ChainConfig(), run_id="run1",
        )

        statuses = {r.status for r in records}
        assert "excluded_input" in statuses
        assert "error" in statuses

        excluded_record = next(r for r in records if r.status == "excluded_input")
        assert excluded_record.low_mag == excluded_record.high_mag == 10
        assert "10x-2!bad.tif" in excluded_record.low_image

        error_record = next(r for r in records if r.status == "error")
        assert error_record.low_mag == error_record.high_mag == 10
        assert "10x-3.tif" in error_record.low_image

        import json
        manifest_dir = output_root / "Synth Sample" / "5x_to_10x"
        persisted = json.loads((manifest_dir / "manifest.json").read_text())
        persisted_statuses = {r["status"] for r in persisted}
        assert "excluded_input" in persisted_statuses
        assert "error" in persisted_statuses


class TestRunSamplePairLevelErrorIsolation:
    def test_a_registration_exception_on_one_pair_does_not_discard_other_pairs_in_the_sample(
        self, tmp_path, monkeypatch,
    ):
        # code-reviewer H1: select_low_mag_candidate/register() can raise
        # (e.g. ValueError when a template exceeds its search image) from
        # deep inside resolve_high_image. Before this fix, run_sample had
        # no try/except around that call, so the exception would propagate
        # all the way to run_batch's blanket except -- discarding every
        # already-computed record for the WHOLE sample, not just the one
        # bad pair, with nothing but the sample name recorded anywhere.
        import cv2

        import magniprep.pipeline as pipeline_module
        from magniprep.discovery import discover_samples
        from magniprep.synthetic_ground_truth import make_synthetic_pair

        input_root = tmp_path / "input"
        sample_dir = input_root / "Synth Sample"
        sample_dir.mkdir(parents=True)

        rng = np.random.default_rng(3)
        five_x = np.random.default_rng(1).integers(0, 255, size=(480, 640), dtype=np.uint8)
        pair_10 = make_synthetic_pair(five_x, scale=0.5, rng=rng, crop_xy=(100, 80))
        pair_20 = make_synthetic_pair(five_x, scale=0.25, rng=rng, crop_xy=(50, 40))

        cv2.imwrite(str(sample_dir / "5x.tif"), five_x)
        (sample_dir / "10x").mkdir()
        cv2.imwrite(str(sample_dir / "10x" / "10x-1.tif"), pair_10.high_img)
        (sample_dir / "20x").mkdir()
        cv2.imwrite(str(sample_dir / "20x" / "20x-1.tif"), pair_20.high_img)

        samples = discover_samples(input_root)
        sample = samples[0]

        real_resolve = pipeline_module.resolve_high_image

        def flaky_resolve_high_image(sample_name, low_mag, high_mag, *args, **kwargs):
            if (low_mag, high_mag) == (10, 20):
                raise ValueError("simulated registration failure for this one pair")
            return real_resolve(sample_name, low_mag, high_mag, *args, **kwargs)

        monkeypatch.setattr(pipeline_module, "resolve_high_image", flaky_resolve_high_image)

        output_root = tmp_path / "output"
        config = PipelineConfig(default_to_manual_review=False, confidence_threshold=0.5)
        records = pipeline_module.run_sample(
            sample, input_root=input_root, output_root=output_root, config=config,
            registration_config=RegistrationConfig(), chain_config=ChainConfig(), run_id="run1",
        )

        by_pair = {(r.low_mag, r.high_mag): r for r in records}
        # The two pairs NOT involving the simulated failure still resolved
        # normally (not silently dropped/discarded) -- the whole sample's
        # worth of work wasn't lost to the one bad pair.
        assert by_pair[(5, 10)].status == "matched"
        assert by_pair[(5, 20)].status in ("matched", "skipped_low_confidence")
        # The failing pair itself becomes a pair-level error record...
        assert by_pair[(10, 20)].status == "error"
        assert "simulated registration failure" in by_pair[(10, 20)].reason
        # ...and it's actually persisted to disk, not just returned in memory.
        import json
        manifest = json.loads((output_root / "Synth Sample" / "10x_to_20x" / "manifest.json").read_text())
        assert any(r["status"] == "error" for r in manifest)


class TestRunBatch:
    def test_isolates_a_sample_level_error_from_the_rest_of_the_batch(self, tmp_path, monkeypatch):
        import magniprep.pipeline as pipeline_module
        from magniprep.discovery import Sample, MagnificationLevel, DiscoveredImage

        good_sample = Sample(
            name="Good",
            root_path="Good",
            levels=(
                MagnificationLevel(sample="Good", magnification=5, source_kind="root_file",
                                    images=(DiscoveredImage(sample="Good", magnification=5,
                                                             relative_path="Good/5x.tif", order_hint=None),)),
            ),
            excluded=(),
        )
        bad_sample = Sample(
            name="Bad",
            root_path="Bad",
            levels=(
                MagnificationLevel(sample="Bad", magnification=5, source_kind="root_file",
                                    images=(DiscoveredImage(sample="Bad", magnification=5,
                                                             relative_path="Bad/5x.tif", order_hint=None),)),
            ),
            excluded=(),
        )

        def fake_run_sample(sample, **kwargs):
            if sample.name == "Bad":
                raise RuntimeError("simulated catastrophic sample failure")
            return []

        monkeypatch.setattr(pipeline_module, "run_sample", fake_run_sample)

        summary = pipeline_module.run_batch(
            [good_sample, bad_sample], input_root=tmp_path, output_root=tmp_path / "output",
            config=PipelineConfig(), registration_config=RegistrationConfig(), chain_config=ChainConfig(),
        )
        assert "Bad" in summary.failed_samples
        assert "Good" not in summary.failed_samples

    def test_writes_a_run_level_jsonl_debug_log_alongside_the_per_pair_manifests(self, tmp_path):
        # Plan §7 line 263: "structured (JSON-lines) debug log per run for
        # full traceability, plus a human-readable end-of-run summary" --
        # a run-spanning artifact, separate from the per-pair manifest
        # files each pair-dir already gets.
        import cv2

        import magniprep.pipeline as pipeline_module
        from magniprep.discovery import discover_samples
        from magniprep.synthetic_ground_truth import make_synthetic_pair

        input_root = tmp_path / "input"
        sample_dir = input_root / "Synth Sample"
        sample_dir.mkdir(parents=True)
        rng = np.random.default_rng(3)
        five_x = np.random.default_rng(1).integers(0, 255, size=(480, 640), dtype=np.uint8)
        pair_10 = make_synthetic_pair(five_x, scale=0.5, rng=rng, crop_xy=(100, 80))
        cv2.imwrite(str(sample_dir / "5x.tif"), five_x)
        (sample_dir / "10x").mkdir()
        cv2.imwrite(str(sample_dir / "10x" / "10x-1.tif"), pair_10.high_img)

        samples = discover_samples(input_root)
        output_root = tmp_path / "output"
        result = pipeline_module.run_batch(
            list(samples), input_root=input_root, output_root=output_root,
            config=PipelineConfig(), registration_config=RegistrationConfig(), chain_config=ChainConfig(),
            run_id="run42",
        )

        debug_log_path = output_root / "debug_log_run42.jsonl"
        assert debug_log_path.is_file()
        import json
        lines = debug_log_path.read_text().strip().split("\n")
        assert len(lines) == len(result.records)
        assert json.loads(lines[0])["sample"] == "Synth Sample"
