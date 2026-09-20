"""Tests for magniprep.verification (Unit K): out-of-frame detection and the
SIFT cross-check.

Scenes are synthetic with known ground truth. A "world" texture is cut into
a low-mag frame and a high-mag tile whose true position may overhang the
frame -- the situation real data showed (Honeybee 5->10 `10x_4`: the left
half of the tile matched 276 px beyond the furthest position a full tile can
take). Scales below are 0.5 (low_mag/high_mag), like the real 5x/10x pairs.
"""
import cv2
import numpy as np
import pytest

from magniprep import verification
from magniprep.synthetic_ground_truth import make_synthetic_pair
from magniprep.verification import (
    OutOfFrameResult,
    SiftCheck,
    VerificationConfig,
    detect_out_of_frame,
    sift_cross_check,
)

SCALE = 0.5
TILE_W, TILE_H = 400, 300  # tile size in low-mag pixels (high image is 800x600)
SMALL = VerificationConfig(min_overhang_px=50)  # synthetic frames are ~10x smaller than real ones


def _texture(h, w, seed):
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), np.float32)
    for sigma, amp in ((2, 0.5), (6, 1.0), (16, 1.5), (40, 2.0)):
        n = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigma)
        acc += amp * n / (n.std() + 1e-6)
    acc = (acc - acc.min()) / (acc.max() - acc.min())
    return (acc * 255).astype(np.uint8)


def _tile_from_world(world, x, y):
    """High-mag capture of world[y:y+TILE_H, x:x+TILE_W], upsampled 2x."""
    crop = world[y : y + TILE_H, x : x + TILE_W]
    return cv2.resize(crop, (TILE_W * 2, TILE_H * 2), interpolation=cv2.INTER_LANCZOS4)


class TestDetectOutOfFrame:
    def test_tile_overhanging_the_right_edge_is_detected_with_its_overhang(self):
        world = _texture(600, 1400, seed=1)
        low = world[:, :800]                       # frame is 800 wide; valid tile origin x <= 400
        high = _tile_from_world(world, 550, 150)   # true origin x=550 -> overhangs by 150
        result = detect_out_of_frame(low, high, SCALE, x_min=400, y_min=150, full_peak=0.6, config=SMALL)
        assert result.is_out_of_frame is True
        assert result.overhang_x == pytest.approx(150, abs=8)
        assert result.overhang_y == 0

    def test_tile_overhanging_the_left_edge_reports_a_negative_overhang(self):
        world = _texture(600, 1400, seed=2)
        low = world[:, 300:1100]
        high = _tile_from_world(world, 150, 150)   # low-frame origin x=-150
        result = detect_out_of_frame(low, high, SCALE, x_min=0, y_min=150, full_peak=0.6, config=SMALL)
        assert result.is_out_of_frame is True
        assert result.overhang_x == pytest.approx(-150, abs=8)
        assert result.overhang_y == 0

    def test_tile_overhanging_the_top_edge_reports_a_negative_y_overhang(self):
        world = _texture(900, 800, seed=3)
        low = world[300:900, :]
        high = _tile_from_world(world, 200, 200)   # low-frame origin y=-100; bottom half is in frame
        result = detect_out_of_frame(low, high, SCALE, x_min=200, y_min=0, full_peak=0.6, config=SMALL)
        assert result.is_out_of_frame is True
        assert result.overhang_y == pytest.approx(-100, abs=8)
        assert result.overhang_x == 0

    def test_tile_overhanging_the_bottom_edge_reports_a_positive_y_overhang(self):
        world = _texture(900, 800, seed=4)
        low = world[:600, :]
        high = _tile_from_world(world, 200, 400)   # low-frame origin y=400; valid max is 300
        result = detect_out_of_frame(low, high, SCALE, x_min=200, y_min=300, full_peak=0.6, config=SMALL)
        assert result.is_out_of_frame is True
        assert result.overhang_y == pytest.approx(100, abs=8)

    def test_a_tile_genuinely_sitting_flush_against_the_edge_is_not_flagged(self):
        world = _texture(600, 1400, seed=5)
        low = world[:, :800]
        high = _tile_from_world(world, 400, 150)   # exactly the largest valid origin
        result = detect_out_of_frame(low, high, SCALE, x_min=400, y_min=150, full_peak=0.9, config=SMALL)
        assert result == OutOfFrameResult(is_out_of_frame=False, overhang_x=0, overhang_y=0)

    def test_overhang_below_the_threshold_is_not_flagged(self):
        world = _texture(600, 1400, seed=6)
        low = world[:, :800]
        high = _tile_from_world(world, 500, 150)   # overhangs by only 100
        result = detect_out_of_frame(
            low, high, SCALE, x_min=400, y_min=150, full_peak=0.6,
            config=VerificationConfig(min_overhang_px=150),
        )
        assert result.is_out_of_frame is False

    def test_an_unclamped_match_never_runs_the_half_tile_search(self, monkeypatch):
        world = _texture(600, 800, seed=7)
        low = world
        high = _tile_from_world(world, 200, 150)

        def boom(*a, **k):
            raise AssertionError("half-tile matching must only run for clamped matches")

        monkeypatch.setattr(verification.cv2, "matchTemplate", boom)
        result = detect_out_of_frame(low, high, SCALE, x_min=200, y_min=150, full_peak=0.9, config=SMALL)
        assert result.is_out_of_frame is False

    def test_an_unrelated_in_frame_half_is_not_enough_evidence(self):
        low = _texture(600, 800, seed=8)
        high = cv2.resize(_texture(300, 400, seed=99), (800, 600))  # unrelated content
        result = detect_out_of_frame(low, high, SCALE, x_min=400, y_min=150, full_peak=0.6, config=SMALL)
        assert result.is_out_of_frame is False

    def test_the_half_tile_peak_must_be_competitive_with_the_full_tile_peak(self):
        world = _texture(600, 1400, seed=9)
        low = world[:, :800]
        high = _tile_from_world(world, 550, 150)
        strict = VerificationConfig(min_overhang_px=50, half_peak_margin=-0.5)  # demands half >= full + 0.5
        result = detect_out_of_frame(low, high, SCALE, x_min=400, y_min=150, full_peak=0.6, config=strict)
        assert result.is_out_of_frame is False


class TestCornerOverhang:
    """A tile overhanging a corner has BOTH axes clamped; each half still
    spans the full tile in the other axis (so it is itself partly out of
    frame and scores poorly). The in-frame QUADRANT is matched instead."""

    def test_bottom_right_corner_overhang_is_detected_on_both_axes(self):
        world = _texture(900, 1400, seed=41)
        low = world[:600, :800]                        # valid origin x <= 400, y <= 300
        high = _tile_from_world(world, 550, 400)       # origin (550, 400): overhangs (150, 100)
        result = detect_out_of_frame(low, high, SCALE, x_min=400, y_min=300, full_peak=0.6, config=SMALL)
        assert result.is_out_of_frame is True
        assert result.overhang_x == pytest.approx(150, abs=8)
        assert result.overhang_y == pytest.approx(100, abs=8)

    def test_top_left_corner_overhang_reports_negative_overhangs(self):
        world = _texture(900, 1400, seed=42)
        low = world[300:900, 300:1100]
        high = _tile_from_world(world, 150, 200)       # low-frame origin (-150, -100)
        result = detect_out_of_frame(low, high, SCALE, x_min=0, y_min=0, full_peak=0.6, config=SMALL)
        assert result.is_out_of_frame is True
        assert result.overhang_x == pytest.approx(-150, abs=8)
        assert result.overhang_y == pytest.approx(-100, abs=8)

    def test_a_tile_flush_in_the_corner_is_not_flagged(self):
        world = _texture(900, 1400, seed=43)
        low = world[:600, :800]
        high = _tile_from_world(world, 400, 300)
        result = detect_out_of_frame(low, high, SCALE, x_min=400, y_min=300, full_peak=0.9, config=SMALL)
        assert result.is_out_of_frame is False


class TestPinnedHalfTileMatchIsNotEvidence:
    """Real-data acceptance found Honeybee 5->10 `10x_6`/`10x_7` flagged with
    an overhang of exactly -1280 (half the tile width): the half-tile match
    sat at the very boundary of ITS OWN search range (a corner, in fact), so
    the true overhang is unknown and the match is likely a spurious edge
    effect. Ambiguity must degrade to "not flagged"."""

    @pytest.mark.parametrize("side,x_min,y_min,half_xy", [
        ("right-clamped, half pinned at the far right", 400, 150, (600, 100)),   # half range x max = 800-200
        ("left-clamped, half pinned at x=0", 0, 150, (0, 100)),
        ("bottom-clamped, half pinned at the far bottom", 200, 300, (100, 450)),  # half range y max = 600-150
        ("top-clamped, half pinned at y=0", 200, 0, (100, 0)),
    ])
    def test_a_half_match_at_the_edge_of_its_search_range_is_not_flagged(
        self, monkeypatch, side, x_min, y_min, half_xy
    ):
        world = _texture(600, 800, seed=31)
        high = cv2.resize(world[150:450, 200:600], (800, 600))
        monkeypatch.setattr(
            verification, "_best_position", lambda low, template: (half_xy[0], half_xy[1], 0.95),
        )
        result = detect_out_of_frame(world, high, SCALE, x_min=x_min, y_min=y_min, full_peak=0.6, config=SMALL)
        assert result.is_out_of_frame is False, side


class TestSiftCrossCheck:
    def _pair(self, seed=11, x=200, y=150):
        low = _texture(600, 800, seed=seed)
        pair = make_synthetic_pair(low, SCALE, np.random.default_rng(seed), crop_xy=(x, y))
        return low, pair.high_img

    def test_agrees_when_the_ncc_position_is_the_true_position(self):
        low, high = self._pair()
        check = sift_cross_check(low, high, SCALE, x_min=200, y_min=150)
        assert check.agreement == "agree"
        assert abs(check.dx) <= 25 and abs(check.dy) <= 25
        assert check.inliers >= 8
        assert check.scale_ratio == pytest.approx(1.0, abs=0.05)

    def test_disagrees_when_the_ncc_position_is_far_from_the_sift_fit(self):
        low, high = self._pair()
        check = sift_cross_check(low, high, SCALE, x_min=200 + 120, y_min=150)
        assert check.agreement == "disagree"
        assert check.dx == pytest.approx(-120, abs=25)

    def test_unavailable_when_the_images_are_unrelated(self):
        low = _texture(600, 800, seed=21)
        high = cv2.resize(_texture(300, 400, seed=22), (800, 600))
        check = sift_cross_check(low, high, SCALE, x_min=200, y_min=150)
        assert check == SiftCheck(agreement="unavailable", dx=None, dy=None, inliers=None, scale_ratio=None)

    def test_unavailable_not_a_crash_on_featureless_images(self):
        flat = np.full((600, 800), 120, dtype=np.uint8)
        check = sift_cross_check(flat, flat, SCALE, x_min=0, y_min=0)
        assert check.agreement == "unavailable"

    def test_result_is_deterministic(self):
        low, high = self._pair(seed=13)
        first = sift_cross_check(low, high, SCALE, x_min=200, y_min=150)
        second = sift_cross_check(low, high, SCALE, x_min=200, y_min=150)
        assert first == second

    @pytest.mark.parametrize("matrix", [
        np.array([[3.0, 0.0, 10.0], [0.0, 3.0, 10.0]]),                 # scale 3x
        np.array([[0.0, 0.0, 10.0], [0.0, 0.0, 10.0]]),                 # degenerate, everything collapses
        np.array([[0.94, -0.34, 10.0], [0.34, 0.94, 10.0]]),            # ~20 degree rotation
    ])
    def test_geometrically_insane_fits_are_rejected_even_with_many_inliers(self, monkeypatch, matrix):
        low, high = self._pair(seed=14)
        real = cv2.estimateAffinePartial2D

        def fake(src, dst, **kwargs):
            _, inliers = real(src, dst, **kwargs)
            return matrix, np.ones_like(inliers)

        monkeypatch.setattr(verification.cv2, "estimateAffinePartial2D", fake)
        check = sift_cross_check(low, high, SCALE, x_min=200, y_min=150)
        assert check.agreement == "unavailable"

    def test_too_few_inliers_is_unavailable(self):
        low, high = self._pair(seed=15)
        check = sift_cross_check(
            low, high, SCALE, x_min=200, y_min=150, config=VerificationConfig(sift_min_inliers=10_000),
        )
        assert check.agreement == "unavailable"
