"""Tests for magniprep.synthetic_ground_truth (spec MAGNI-DOM-003).

This module exists specifically to make registration accuracy measurable
without any MATLAB output or manual clicks to compare against (plan §9/§10):
crop a known rectangle from a real image, resample it up to simulate a
higher-magnification capture of that exact region, and check what the
matcher recovers against the known-correct answer.

Critical property under test: the synthesis interpolation (Lanczos) must
differ from the matcher's own downsampling interpolation (area-average, see
pyramid.py) — otherwise a near-inverse resample round-trip would make the
matcher look artificially perfect. See plan §12 / progress doc.
"""
import numpy as np
import pytest

from magniprep.synthetic_ground_truth import SyntheticPair, make_synthetic_pair


class TestMakeSyntheticPair:
    @pytest.fixture
    def low_img(self):
        rng = np.random.default_rng(1)
        return rng.integers(0, 255, size=(480, 640), dtype=np.uint8)

    def test_returns_synthetic_pair_with_expected_shape_and_dtype(self, low_img):
        rng = np.random.default_rng(2)
        pair = make_synthetic_pair(low_img, scale=0.5, rng=rng)
        assert isinstance(pair, SyntheticPair)
        assert pair.high_img.shape == low_img.shape  # matches the real fixed-sensor-resolution convention
        assert pair.high_img.dtype == low_img.dtype

    def test_true_position_is_within_bounds_for_the_chosen_scale(self, low_img):
        # Found by code review: the original bound (0 <= true_x <= low_w) is
        # far looser than the real invariant and wouldn't catch an off-by-
        # one in the rng.integers(0, low_w - crop_w + 1) call it's meant to
        # guard — the crop itself must still fit entirely within the image.
        from magniprep.geometry import matlab_round

        rng = np.random.default_rng(3)
        pair = make_synthetic_pair(low_img, scale=0.25, rng=rng)
        low_h, low_w = low_img.shape
        crop_w, crop_h = matlab_round(low_w * 0.25), matlab_round(low_h * 0.25)
        assert 0 <= pair.true_x <= low_w - crop_w
        assert 0 <= pair.true_y <= low_h - crop_h

    def test_explicit_crop_xy_is_honored(self, low_img):
        # Found by code review: asserting only true_x/true_y is tautological
        # (make_synthetic_pair does a direct x, y = crop_xy pass-through), so
        # it can't catch a bug in WHERE the crop is actually taken from. Also
        # check the crop's content against the real source region (allowing
        # slack for the deliberate blur+noise perturbation, see module
        # docstring) so a position bug in the slicing itself would fail this.
        import cv2

        from magniprep.geometry import matlab_round

        # Smooth (low-frequency) content, not i.i.d. random noise: noise is
        # adversarial for resampling fidelity (Lanczos-up/Area-down doesn't
        # round-trip cleanly on content with no spatial correlation), which
        # would make this test's tolerance meaningless either way. A smooth
        # gradient still fully exercises "is the crop taken from the right
        # position" without that confound.
        yy, xx = np.mgrid[0:480, 0:640]
        smooth_img = np.clip(128 + 80 * np.sin(xx / 60) + 40 * np.cos(yy / 80), 0, 255).astype(np.uint8)

        rng = np.random.default_rng(4)
        pair = make_synthetic_pair(smooth_img, scale=0.5, rng=rng, crop_xy=(50, 40), noise_std=0.0, blur_sigma=0.0)
        assert pair.true_x == 50
        assert pair.true_y == 40
        low_h, low_w = smooth_img.shape
        crop_w, crop_h = matlab_round(low_w * 0.5), matlab_round(low_h * 0.5)
        expected_crop = smooth_img[40 : 40 + crop_h, 50 : 50 + crop_w]
        rebuilt = cv2.resize(pair.high_img, (crop_w, crop_h), interpolation=cv2.INTER_AREA)
        # Compare interiors only, excluding a small border margin — Lanczos
        # upsampling extrapolates beyond the crop's own edge pixels, which
        # can introduce boundary-only artifacts unrelated to whether the
        # crop was taken from the right position (the thing under test).
        margin = 5
        interior_rebuilt = rebuilt[margin:-margin, margin:-margin]
        interior_expected = expected_crop[margin:-margin, margin:-margin]
        assert np.max(np.abs(interior_rebuilt.astype(np.int16) - interior_expected.astype(np.int16))) < 5

    def test_noise_actually_changes_pixel_values(self, low_img):
        rng = np.random.default_rng(5)
        pair_no_noise = make_synthetic_pair(low_img, scale=0.5, rng=np.random.default_rng(5), noise_std=0.0, crop_xy=(10, 10))
        pair_with_noise = make_synthetic_pair(low_img, scale=0.5, rng=rng, noise_std=10.0, crop_xy=(10, 10))
        assert not np.array_equal(pair_no_noise.high_img, pair_with_noise.high_img)

    def test_raises_for_scale_that_produces_degenerate_crop(self, low_img):
        with pytest.raises(ValueError):
            make_synthetic_pair(low_img, scale=0.0, rng=np.random.default_rng(6))

    def test_raises_for_out_of_bounds_crop_xy(self, low_img):
        # Found by code review: an out-of-range explicit crop_xy previously
        # wasn't validated at all, so numpy silently clipped the slice to a
        # smaller-than-expected region at the image edge, which was then
        # upsampled and returned as if it were a correctly-sized, correctly
        # -positioned crop — with true_x/true_y reported as the requested
        # (wrong) position. This module is the project's primary accuracy
        # gate (no MATLAB reference to compare against, plan §9/§10), and
        # the plan explicitly calls for exercising near-edge/near-corner
        # crop positions — exactly the values most likely to trip this.
        low_h, low_w = low_img.shape
        with pytest.raises(ValueError, match="crop_xy"):
            make_synthetic_pair(low_img, scale=0.5, rng=np.random.default_rng(7), crop_xy=(low_w, 0))
        with pytest.raises(ValueError, match="crop_xy"):
            make_synthetic_pair(low_img, scale=0.5, rng=np.random.default_rng(7), crop_xy=(-1, 0))

    def test_perturbation_survives_the_matchers_own_downsampling(self, low_img):
        # The specific failure this guards against: if the perturbation is
        # applied AFTER upsampling (to the full native-resolution high_img)
        # using the same kind of high-frequency noise the matcher's own
        # area-average downsampling would wash back out, the accuracy suite
        # ends up validating a near-identity resample round-trip instead of
        # real registration robustness (progress doc / plan §12). Applying
        # noise+blur to the CROP before upsampling must leave a measurable
        # difference between the template register() would rebuild from
        # high_img and the actual raw source crop, even after that same
        # area-average downsampling.
        import cv2

        from magniprep.geometry import matlab_round

        scale = 0.125  # the hardest ratio: 8x upsample, most averaging pressure
        rng = np.random.default_rng(8)
        pair = make_synthetic_pair(low_img, scale=scale, rng=rng, noise_std=8.0)
        low_h, low_w = low_img.shape
        crop_w, crop_h = matlab_round(low_w * scale), matlab_round(low_h * scale)
        raw_crop = low_img[pair.true_y : pair.true_y + crop_h, pair.true_x : pair.true_x + crop_w]
        rebuilt_template = cv2.resize(pair.high_img, (crop_w, crop_h), interpolation=cv2.INTER_AREA)
        diff_std = np.std(rebuilt_template.astype(np.float32) - raw_crop.astype(np.float32))
        assert diff_std > 0.5, (
            "perturbation was fully averaged away by the matcher's own downsampling "
            f"(residual std={diff_std:.3f}) — the synthetic suite would be validating "
            "a resample round-trip, not real registration robustness"
        )

    def test_different_interpolation_than_area_downsampling_is_actually_used(self, low_img, monkeypatch):
        # Guards against silently switching synthesis to the same
        # interpolation the matcher uses for its own downsampling — which
        # would make the synthetic accuracy suite validate a resampling
        # round-trip instead of real registration (plan §12 decision).
        import cv2

        calls = []
        original_resize = cv2.resize

        def spy_resize(*args, **kwargs):
            calls.append(kwargs.get("interpolation"))
            return original_resize(*args, **kwargs)

        monkeypatch.setattr(cv2, "resize", spy_resize)
        make_synthetic_pair(low_img, scale=0.5, rng=np.random.default_rng(7))
        assert cv2.INTER_AREA not in calls
        assert cv2.INTER_LANCZOS4 in calls
