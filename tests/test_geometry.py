"""Tests for magniprep.geometry — MATLAB-parity coordinate math (spec MAGNI-DOM-001).

Coordinate convention under test: all inputs/outputs of this module are
0-based (the anchors registration will produce are numpy/array indices, not
MATLAB's 1-based pixel coordinates). CropBox.x_max/y_max are the last
INCLUDED pixel, matching MATLAB's inclusive `x_min:x_max` range semantics —
translating that to a numpy slice (`img[y_min:y_max+1, x_min:x_max+1]`) is
the cropper's job (Unit E), not this module's.
"""
import pytest

from magniprep.geometry import (
    BoundaryCheckResult,
    CropBox,
    check_bounds,
    compute_crop_box,
    matlab_round,
)


class TestMatlabRound:
    def test_rounds_ordinary_values_like_python(self):
        assert matlab_round(2.3) == 2
        assert matlab_round(2.7) == 3
        assert matlab_round(-2.3) == -2
        assert matlab_round(-2.7) == -3

    def test_half_away_from_zero_diverges_from_python_builtin(self):
        # Python's builtin round() is banker's rounding: round(2.5) == 2.
        # MATLAB's round() is half-away-from-zero: round(2.5) == 3.
        assert round(2.5) == 2  # sanity-check the divergence this guards against
        assert matlab_round(2.5) == 3

    def test_half_away_from_zero_on_negative_values(self):
        assert round(-0.5) == 0  # Python builtin sanity check
        assert matlab_round(-0.5) == -1
        assert matlab_round(-2.5) == -3

    def test_zero_and_exact_integers(self):
        assert matlab_round(0.0) == 0
        assert matlab_round(5.0) == 5
        assert matlab_round(-5.0) == -5

    def test_returns_int_type(self):
        assert isinstance(matlab_round(1.5), int)

    def test_float_precision_boundary_just_below_half_is_not_a_tie(self):
        # 0.49999999999999994 is the double strictly below 0.5 (not a tie) —
        # naive floor(x+0.5) mis-adds this to exactly 1.0 in IEEE double
        # arithmetic and wrongly rounds it up. Correct answer is 0.
        just_below_half = 0.49999999999999994
        assert just_below_half < 0.5  # sanity-check this is genuinely not a tie
        assert matlab_round(just_below_half) == 0
        assert matlab_round(-just_below_half) == 0


class TestComputeCropBox:
    def test_matches_reference_matlab_formula_at_half_scale(self):
        # Hand-computed from crop_images_from_point_v3's formula at scale=0.5,
        # with anchor/dimension values chosen to avoid any rounding ambiguity.
        box = compute_crop_box(
            scale=0.5,
            anchor_x_low=25,
            anchor_y_low=20,
            anchor_x_high=40,
            anchor_y_high=30,
            high_w=100,
            high_h=80,
        )
        assert box.x_min == 5
        assert box.y_min == 5
        assert box.x_max == 54
        assert box.y_max == 44
        assert box.width == 50
        assert box.height == 40

    def test_quarter_scale_against_independently_hand_computed_values(self):
        # anchor_x_low=150, anchor_x_high=400, scale=0.25 -> x_min = round(150 - 100) = 50
        # anchor_y_low=120, anchor_y_high=360, scale=0.25 -> y_min = round(120 - 90) = 30
        # crop_w = round(800*0.25) = 200 -> x_max = 50+200-1 = 249
        # crop_h = round(600*0.25) = 150 -> y_max = 30+150-1 = 179
        # Anchors are deliberately non-zero-offset (anchor_low != anchor_high*scale)
        # so a sign-flip bug (+ instead of -) would be caught, unlike asserting
        # only width/height (which re-executes the same expression under test).
        box = compute_crop_box(
            scale=0.25,
            anchor_x_low=150,
            anchor_y_low=120,
            anchor_x_high=400,
            anchor_y_high=360,
            high_w=800,
            high_h=600,
        )
        assert box.x_min == 50
        assert box.y_min == 30
        assert box.x_max == 249
        assert box.y_max == 179
        assert box.width == 200
        assert box.height == 150

    def test_skip_level_scale_against_independently_hand_computed_values(self):
        # 5x->40x, ratio 0.125 — never exercised by the original MATLAB
        # script (which hardcodes 20/40), but the formula must generalize.
        # anchor_x_low=100, anchor_x_high=400, scale=0.125 -> x_min = round(100-50) = 50
        # anchor_y_low=80, anchor_y_high=320, scale=0.125 -> y_min = round(80-40) = 40
        # crop_w = round(5120*0.125) = 640 -> x_max = 50+640-1 = 689
        # crop_h = round(3840*0.125) = 480 -> y_max = 40+480-1 = 519
        box = compute_crop_box(
            scale=0.125,
            anchor_x_low=100,
            anchor_y_low=80,
            anchor_x_high=400,
            anchor_y_high=320,
            high_w=5120,
            high_h=3840,
        )
        assert box.x_min == 50
        assert box.y_min == 40
        assert box.x_max == 689
        assert box.y_max == 519
        assert box.width == 640
        assert box.height == 480

    def test_applies_half_away_from_zero_rounding_not_bankers(self):
        # anchor_x_low - anchor_x_high*scale == 22.5 - 20 == 2.5 exactly.
        # Python's builtin round(2.5) == 2; matlab_round(2.5) == 3.
        box = compute_crop_box(
            scale=0.5,
            anchor_x_low=22.5,
            anchor_y_low=20,
            anchor_x_high=40,
            anchor_y_high=30,
            high_w=100,
            high_h=80,
        )
        assert box.x_min == 3

    def test_x_max_y_max_are_inclusive_last_pixel(self):
        box = compute_crop_box(
            scale=0.5, anchor_x_low=0, anchor_y_low=0,
            anchor_x_high=0, anchor_y_high=0, high_w=10, high_h=10,
        )
        # width 5 starting at x_min=0 means the box covers indices 0..4 inclusive.
        assert box.x_min == 0
        assert box.x_max == 4
        assert box.width == 5

    def test_returns_frozen_cropbox(self):
        box = compute_crop_box(
            scale=0.5, anchor_x_low=0, anchor_y_low=0,
            anchor_x_high=0, anchor_y_high=0, high_w=10, high_h=10,
        )
        assert isinstance(box, CropBox)
        with pytest.raises(Exception):
            box.x_min = 999  # frozen dataclass must reject mutation


class TestCheckBounds:
    def test_fully_inside_image_is_in_bounds(self):
        box = CropBox(x_min=5, y_min=5, x_max=54, y_max=44)
        result = check_bounds(box, image_width=100, image_height=100)
        assert isinstance(result, BoundaryCheckResult)
        assert result.in_bounds is True
        assert result.image_width == 100
        assert result.image_height == 100

    def test_negative_x_min_is_out_of_bounds(self):
        box = CropBox(x_min=-1, y_min=0, x_max=10, y_max=10)
        assert check_bounds(box, image_width=100, image_height=100).in_bounds is False

    def test_negative_y_min_is_out_of_bounds(self):
        box = CropBox(x_min=0, y_min=-1, x_max=10, y_max=10)
        assert check_bounds(box, image_width=100, image_height=100).in_bounds is False

    def test_x_max_at_or_beyond_width_is_out_of_bounds(self):
        # image_width=100 means valid 0-based indices are 0..99.
        box = CropBox(x_min=50, y_min=0, x_max=99, y_max=10)
        assert check_bounds(box, image_width=100, image_height=100).in_bounds is True
        box_over = CropBox(x_min=50, y_min=0, x_max=100, y_max=10)
        assert check_bounds(box_over, image_width=100, image_height=100).in_bounds is False

    def test_y_max_at_or_beyond_height_is_out_of_bounds(self):
        box_over = CropBox(x_min=0, y_min=50, x_max=10, y_max=100)
        assert check_bounds(box_over, image_width=100, image_height=100).in_bounds is False

    def test_exact_edge_touching_full_image_is_in_bounds(self):
        box = CropBox(x_min=0, y_min=0, x_max=99, y_max=99)
        assert check_bounds(box, image_width=100, image_height=100).in_bounds is True

    def test_degenerate_zero_or_negative_size_box_is_out_of_bounds(self):
        # x_max < x_min can arise from a zero/negative scale*dimension product.
        box = CropBox(x_min=10, y_min=10, x_max=9, y_max=20)
        assert check_bounds(box, image_width=100, image_height=100).in_bounds is False

    def test_compute_crop_box_feeding_check_bounds_end_to_end_out_of_bounds(self):
        # A high-mag anchor far from the low-mag anchor drives x_min negative
        # through the real formula, not a hand-built CropBox — exercises the
        # two functions together the way the pipeline will actually call them.
        box = compute_crop_box(
            scale=0.5, anchor_x_low=5, anchor_y_low=5,
            anchor_x_high=100, anchor_y_high=100, high_w=20, high_h=20,
        )
        assert box.x_min < 0  # sanity-check this really is the out-of-bounds case
        assert check_bounds(box, image_width=100, image_height=100).in_bounds is False
