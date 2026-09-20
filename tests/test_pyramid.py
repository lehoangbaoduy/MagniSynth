"""Tests for magniprep.pyramid (spec MAGNI-DOM-003)."""
import numpy as np
import pytest

from magniprep.pyramid import build_pyramid


class TestBuildPyramid:
    def test_default_single_level_returns_original_only(self):
        img = np.zeros((64, 96), dtype=np.uint8)
        levels = build_pyramid(img, num_levels=1)
        assert len(levels) == 1
        assert levels[0].shape == (64, 96)

    def test_level_zero_matches_input_exactly(self):
        rng = np.random.default_rng(0)
        img = rng.integers(0, 255, size=(64, 96), dtype=np.uint8)
        levels = build_pyramid(img, num_levels=3)
        assert np.array_equal(levels[0], img)

    def test_level_zero_does_not_alias_the_input_array(self):
        # Found by code review: level 0 was the literal same object as the
        # caller's array (levels = [image]), inconsistent with every other
        # level (a fresh cv2.resize output) and with this project's
        # immutability convention — in-place mutation of a returned level 0
        # would silently corrupt the caller's original image.
        img = np.zeros((64, 96), dtype=np.uint8)
        levels = build_pyramid(img, num_levels=2)
        assert levels[0] is not img

    def test_shapes_halve_at_each_level_with_default_factor(self):
        img = np.zeros((256, 256), dtype=np.uint8)
        levels = build_pyramid(img, num_levels=4)
        assert [lvl.shape for lvl in levels] == [(256, 256), (128, 128), (64, 64), (32, 32)]

    def test_custom_downscale_factor(self):
        img = np.zeros((256, 256), dtype=np.uint8)
        levels = build_pyramid(img, num_levels=3, downscale_factor=4)
        assert [lvl.shape for lvl in levels] == [(256, 256), (64, 64), (16, 16)]

    def test_non_square_and_non_power_of_two_dimensions(self):
        img = np.zeros((150, 201), dtype=np.uint8)
        levels = build_pyramid(img, num_levels=2)
        assert levels[0].shape == (150, 201)
        # rounds toward the nearest integer size, not silently zero
        assert levels[1].shape[0] > 0 and levels[1].shape[1] > 0

    def test_dtype_is_preserved(self):
        img = np.zeros((64, 64), dtype=np.uint8)
        levels = build_pyramid(img, num_levels=3)
        assert all(lvl.dtype == np.uint8 for lvl in levels)

    def test_raises_when_a_level_would_be_smaller_than_one_pixel(self):
        img = np.zeros((8, 8), dtype=np.uint8)
        with pytest.raises(ValueError):
            build_pyramid(img, num_levels=10, downscale_factor=2)

    def test_raises_for_non_positive_num_levels(self):
        img = np.zeros((8, 8), dtype=np.uint8)
        with pytest.raises(ValueError):
            build_pyramid(img, num_levels=0)
