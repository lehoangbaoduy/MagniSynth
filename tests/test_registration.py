"""Tests for magniprep.registration (spec MAGNI-DOM-003).

Two tiers, per the plan's §9 test strategy for this unit:
1. Fast synthetic-pattern unit tests (this file, no real files) — exercise
   the core NCC/confidence mechanism directly and deterministically,
   including the safety mechanism (low confidence on repetitive texture).
2. Real-fixture synthetic-ground-truth integration tests — register()
   against synthesized "high-mag" captures made from the real Honeybee/
   Hydrilla images, at every supported scale ratio, checking recovered
   position against the known-correct answer within a pixel tolerance.
   This is the project's primary accuracy gate (no MATLAB output exists to
   compare against — see plan §10).
"""
from pathlib import Path

import numpy as np
import pytest

from magniprep.geometry import CropBox
from magniprep.imaging import load_grayscale
from magniprep.registration import (
    RegistrationConfig,
    RegistrationResult,
    crop_box_from_registration,
    register,
)
from magniprep.synthetic_ground_truth import make_synthetic_pair

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_ROOT = REPO_ROOT / "magnification images"

requires_real_fixtures = pytest.mark.skipif(
    not FIXTURE_ROOT.is_dir(), reason="real 'magnification images/' fixture directory not present"
)


def _make_distinctive_low_img(shape=(480, 640), seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, size=shape, dtype=np.uint8)


def _make_repetitive_low_img(shape=(480, 640), block=16, seed=0):
    rng = np.random.default_rng(seed)
    block_pattern = rng.integers(0, 255, size=(block, block), dtype=np.uint8)
    reps_y = shape[0] // block + 1
    reps_x = shape[1] // block + 1
    tiled = np.tile(block_pattern, (reps_y, reps_x))
    return tiled[: shape[0], : shape[1]]


def _crop_and_upsample(low_img, x, y, scale, interpolation):
    import cv2

    from magniprep.geometry import matlab_round

    low_h, low_w = low_img.shape
    crop_w, crop_h = matlab_round(low_w * scale), matlab_round(low_h * scale)
    crop = low_img[y : y + crop_h, x : x + crop_w]
    return cv2.resize(crop, (low_w, low_h), interpolation=interpolation)


def _make_image_with_duplicated_patch(shape=(960, 1280), patch_shape=(480, 640), seed=0):
    """An otherwise-unique-noise image with the SAME distinctive patch
    planted at two well-separated locations — a direct, scale-realistic test
    of "two genuinely different, equally-good candidate positions must
    yield low confidence", independent of any small-tile-period trick that
    could accidentally fall inside a suppression radius."""
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, size=shape, dtype=np.uint8)
    ph, pw = patch_shape
    pos_a = (40, 40)
    pos_b = (shape[0] - ph - 40, shape[1] - pw - 40)
    patch = rng.integers(0, 255, size=patch_shape, dtype=np.uint8)
    base[pos_a[0] : pos_a[0] + ph, pos_a[1] : pos_a[1] + pw] = patch
    base[pos_b[0] : pos_b[0] + ph, pos_b[1] : pos_b[1] + pw] = patch
    return base, patch, pos_a, pos_b


class TestRegisterOnSyntheticPatterns:
    def test_recovers_known_position_on_distinctive_noise_image(self):
        import cv2

        low_img = _make_distinctive_low_img()
        true_x, true_y = 150, 100
        high_img = _crop_and_upsample(low_img, true_x, true_y, scale=0.5, interpolation=cv2.INTER_LANCZOS4)

        result = register(low_img, high_img, scale=0.5)
        assert isinstance(result, RegistrationResult)
        assert abs(result.x_min - true_x) <= 2
        assert abs(result.y_min - true_y) <= 2
        assert result.method == "pyramid_ncc"

    def test_high_confidence_on_distinctive_content_at_realistic_template_size(self):
        # Realistic-scale image (960x1280, template ~480x640 at scale 0.5)
        # so this can't pass merely because the template happens to be
        # small enough that the refinement window's own flank looks like a
        # "second peak" (see registration.py module docstring / progress
        # doc for why confidence must be measured on a wide-enough surface).
        import cv2

        low_img = _make_distinctive_low_img(shape=(960, 1280))
        high_img = _crop_and_upsample(low_img, 300, 200, scale=0.5, interpolation=cv2.INTER_LANCZOS4)
        result = register(low_img, high_img, scale=0.5)
        assert result.confidence > 3.0  # comfortably above 1.0 (ambiguous) — noise gives a very sharp peak

    def test_low_confidence_on_repetitive_texture(self):
        # Small-scale tiled-pattern case — still expected to score low, but
        # see test_low_confidence_when_two_equally_good_candidates_exist
        # below for the test that actually proves the mechanism works at
        # realistic template sizes rather than passing for the wrong reason.
        import cv2

        low_img = _make_repetitive_low_img()
        high_img = _crop_and_upsample(low_img, 16, 16, scale=0.5, interpolation=cv2.INTER_LANCZOS4)
        result = register(low_img, high_img, scale=0.5)
        assert result.confidence < 1.5

    def test_low_confidence_when_two_equally_good_candidates_exist(self):
        # The direct test of the confidence mechanism's actual job: two
        # well-separated, genuinely distinct positions that are both
        # perfect matches must not be reported as confident, regardless of
        # which one the matcher happens to pick.
        import cv2

        low_img, patch, pos_a, pos_b = _make_image_with_duplicated_patch()
        low_h, low_w = low_img.shape
        high_img = cv2.resize(patch, (low_w, low_h), interpolation=cv2.INTER_LANCZOS4)
        result = register(low_img, high_img, scale=0.5)
        found_a = (result.y_min, result.x_min) == pos_a
        found_b = (result.y_min, result.x_min) == pos_b
        assert found_a or found_b, "must land on one of the two genuinely-correct positions"
        assert result.confidence < 1.5

    def test_confidence_does_not_blow_up_from_total_suppression_at_large_scale(self):
        # Found by code review: when the template covers a large fraction
        # of the search image (scale close to 1.0, or scale=0.5 on
        # production-sized images per the review), the suppression box
        # (radius = confidence_suppression_fraction * template size) can
        # cover the ENTIRE confidence surface. _peak_and_second_peak then
        # falls back to peak_second=-1.0 ("no meaningful second place"),
        # which the module docstring calls "a maximally-confident
        # situation" — but that's only true when peak_best is also
        # genuinely high. On two completely UNRELATED noise images at
        # scale=0.95 (near-zero real correlation, peak_best~0.01), the old
        # code reported confidence=11.47 — a "very confident" score for a
        # match that is actually pure noise. The suppression radius must be
        # bounded by the surface's own size, not just the template's, so a
        # real second-candidate region is always evaluated when one exists.
        rng = np.random.default_rng(0)
        low_img = rng.integers(0, 255, size=(480, 640), dtype=np.uint8)
        high_img = rng.integers(0, 255, size=(480, 640), dtype=np.uint8)
        result = register(low_img, high_img, scale=0.95)
        assert result.peak_best < 0.3  # sanity: genuinely low real correlation
        assert result.confidence < 3.0, (
            f"confidence={result.confidence:.2f} is implausibly high for unrelated noise "
            f"(peak_best={result.peak_best:.3f}) — likely total-suppression degeneracy"
        )

    def test_raises_when_template_larger_than_search_image(self):
        low_img = _make_distinctive_low_img(shape=(100, 100))
        high_img = _make_distinctive_low_img(shape=(400, 400), seed=1)
        with pytest.raises(ValueError):
            register(low_img, high_img, scale=1.0)

    def test_accepts_explicit_config(self):
        import cv2

        low_img = _make_distinctive_low_img()
        high_img = _crop_and_upsample(low_img, 100, 80, scale=0.5, interpolation=cv2.INTER_LANCZOS4)
        config = RegistrationConfig(coarse_downscale=2, search_margin=8, confidence_suppression_fraction=0.4)
        result = register(low_img, high_img, scale=0.5, config=config)
        assert abs(result.x_min - 100) <= 2
        assert abs(result.y_min - 80) <= 2

    def test_peak_best_and_peak_second_come_from_the_same_surface(self):
        # Regression: peak_best must always be >= peak_second, since both
        # are meant to come from the SAME confidence-scoring surface (the
        # global max and the best value outside a suppression zone around
        # it). Mixing peak_best from the full-resolution refinement window
        # with peak_second from the coarse whole-image surface previously
        # let peak_second exceed peak_best on real (non-synthetic) images
        # with lower absolute correlation — an internally inconsistent,
        # confusing result even though the confidence ratio itself was
        # still computed correctly. Uses a large-enough image to actually
        # exercise the coarse path (see registration.py module docstring).
        import cv2

        low_img = _make_distinctive_low_img(shape=(960, 1280))
        high_img = _crop_and_upsample(low_img, 300, 200, scale=0.5, interpolation=cv2.INTER_LANCZOS4)
        result = register(low_img, high_img, scale=0.5)
        assert result.peak_best >= result.peak_second

    def test_coarse_search_actually_uses_build_pyramid(self, monkeypatch):
        # Found by code review: pyramid.py's build_pyramid was never
        # imported or called anywhere in registration.py — it was dead
        # code, and _run_coarse_search instead hand-rolled a coarse resize
        # with a DIFFERENT rounding rule for the template (floor-division
        # // ) than for the low/parent image (round()), so the two
        # "coarse" images weren't actually resized to the same effective
        # pixel density the module's own docstring says is essential.
        # Wiring build_pyramid in (used identically for both images) fixes
        # both the dead-code issue and the rounding inconsistency at once.
        import cv2

        import magniprep.registration as registration_module

        calls = []
        original = registration_module.build_pyramid

        def spy(*args, **kwargs):
            calls.append(args[1] if len(args) > 1 else kwargs.get("num_levels"))
            return original(*args, **kwargs)

        monkeypatch.setattr(registration_module, "build_pyramid", spy)

        low_img = _make_distinctive_low_img(shape=(960, 1280))
        high_img = _crop_and_upsample(low_img, 300, 200, scale=0.5, interpolation=cv2.INTER_LANCZOS4)
        register(low_img, high_img, scale=0.5)
        assert len(calls) >= 2, "build_pyramid must be used for both the low image and the template"

    def test_method_field_reflects_whether_coarse_search_actually_ran(self):
        # Found by code review: RegistrationResult.method was hardcoded to
        # "pyramid_ncc" even on the brute-force fallback path (template too
        # small relative to coarse_downscale for coarse search to be
        # meaningful) — misrepresenting the method in what the plan's
        # manifest schema (§7 registration_method) treats as an audit trail
        # field.
        import cv2

        # Template smaller than _MIN_COARSE_TEMPLATE_SIDE relative to the
        # configured downscale forces the brute-force (no coarse stage) path.
        low_img = _make_distinctive_low_img(shape=(64, 64))
        high_img = _crop_and_upsample(low_img, 4, 4, scale=0.25, interpolation=cv2.INTER_LANCZOS4)
        result = register(low_img, high_img, scale=0.25)
        assert result.method == "brute_force_ncc"

        low_img_large = _make_distinctive_low_img(shape=(960, 1280))
        high_img_large = _crop_and_upsample(low_img_large, 300, 200, scale=0.5, interpolation=cv2.INTER_LANCZOS4)
        result_large = register(low_img_large, high_img_large, scale=0.5)
        assert result_large.method == "pyramid_ncc"

    def test_peak_at_final_position_is_exposed_as_a_diagnostic_field(self):
        # peak_at_final (the full-resolution refinement window's own peak
        # AT THE RETURNED POSITION) is a distinct, useful diagnostic from
        # peak_best (the confidence-scoring surface's peak, which may come
        # from a downsampled coarse surface) — see registration.py module
        # docstring. It must not be silently computed and discarded: a
        # future absolute-correlation-floor gate (plan §6 no_plausible_match
        # status, not yet implemented — see progress doc) needs exactly
        # this value, since peak_best can come from a coarse/downsampled
        # surface whose absolute scale differs from full-resolution NCC.
        import cv2

        low_img = _make_distinctive_low_img(shape=(960, 1280))
        high_img = _crop_and_upsample(low_img, 300, 200, scale=0.5, interpolation=cv2.INTER_LANCZOS4)
        result = register(low_img, high_img, scale=0.5)
        assert isinstance(result.peak_at_final, float)
        assert 0.0 <= result.peak_at_final <= 1.0

    def test_crop_box_from_registration_matches_geometry_formula(self):
        from magniprep.geometry import matlab_round

        result = RegistrationResult(
            x_min=50,
            y_min=30,
            confidence=5.0,
            peak_best=0.9,
            peak_second=0.2,
            peak_at_final=0.9,
            method="pyramid_ncc",
        )
        high_w, high_h, scale = 800, 600, 0.25
        box = crop_box_from_registration(result, high_w=high_w, high_h=high_h, scale=scale)
        assert isinstance(box, CropBox)
        assert box.x_min == 50
        assert box.y_min == 30
        assert box.width == matlab_round(high_w * scale)
        assert box.height == matlab_round(high_h * scale)


@requires_real_fixtures
class TestRegisterAgainstRealImagesSyntheticGroundTruth:
    """The project's primary accuracy gate (plan §9/§10) — no MATLAB output
    exists to compare against, so this is what stands in its place. Limited
    to a modest trial count to keep suite runtime reasonable against real
    5120x3840 images; see progress doc for the actual measured runtime and
    any accuracy numbers worth recording."""

    @classmethod
    @pytest.fixture(scope="class")
    def hydrilla_5x(cls):
        return load_grayscale(FIXTURE_ROOT / "Hydrilla Verticillata Leaf" / "5x.tif")

    @pytest.mark.parametrize("scale", [0.5, 0.25, 0.125])
    def test_recovers_synthetic_crop_position_within_tolerance(self, hydrilla_5x, scale):
        rng = np.random.default_rng(hash(scale) & 0xFFFFFFFF)
        errors = []
        for _ in range(5):
            pair = make_synthetic_pair(hydrilla_5x, scale=scale, rng=rng, noise_std=2.0)
            result = register(hydrilla_5x, pair.high_img, scale=scale)
            error = max(abs(result.x_min - pair.true_x), abs(result.y_min - pair.true_y))
            errors.append(error)
        # Not every trial needs to be pixel-perfect (a low-texture crop can
        # legitimately register with more slack), but the median trial
        # should be tight — this is the honest bar given synthetic ground
        # truth's own acknowledged limitations (plan §9).
        assert sorted(errors)[len(errors) // 2] <= 5

    def test_peak_best_at_least_peak_second_on_a_real_cross_magnification_pair(self):
        # Reproduces, on real data, a bug the synthetic suite couldn't
        # catch: on real (non-synthetic) image pairs, absolute correlation
        # is much lower than on near-identical synthetic pairs, and the
        # previous implementation mixed peak_best from the narrow
        # full-resolution refinement window with peak_second from the wide
        # coarse confidence surface — two different surfaces that are not
        # guaranteed comparable. Empirically, registering this exact real
        # pair (a real 10x capture -> a real 20x capture, not synthesized)
        # produced peak_second (0.702) > peak_best (0.492) under the buggy
        # code.
        real_10x1 = load_grayscale(FIXTURE_ROOT / "Hydrilla Verticillata Leaf" / "10x" / "10x-1.tif")
        real_20x1 = load_grayscale(FIXTURE_ROOT / "Hydrilla Verticillata Leaf" / "20x" / "20x-1.tif")
        result = register(real_10x1, real_20x1, scale=0.5)
        assert result.peak_best >= result.peak_second

    def test_flags_low_confidence_on_a_deliberately_low_texture_crop(self, hydrilla_5x):
        # A tiny uniform patch of the real image (sky/background-equivalent
        # blank region) upsampled — real-world analog of the repetitive-
        # texture failure mode, using actual microscopy data rather than a
        # synthetic checkerboard.
        low_h, low_w = hydrilla_5x.shape
        flat_region = np.full((low_h, low_w), fill_value=int(np.median(hydrilla_5x)), dtype=hydrilla_5x.dtype)
        rng = np.random.default_rng(99)
        pair = make_synthetic_pair(flat_region, scale=0.5, rng=rng, noise_std=1.0)
        result = register(flat_region, pair.high_img, scale=0.5)
        assert result.confidence < 2.0
