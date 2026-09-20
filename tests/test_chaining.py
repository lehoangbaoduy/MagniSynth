"""Tests for magniprep.chaining (spec MAGNI-DOM-004).

Two tiers, matching the pattern established in test_registration.py:
1. Deterministic unit tests of the pure composition/cross-check math, plus
   control-flow tests of resolve_skip_level_pair with registration.register
   monkeypatched to known, hand-picked results — proves the ORCHESTRATION
   logic (which path is taken, how confidence gets combined/overridden)
   independent of real image content.
2. Real-registration integration tests (synthetic multi-level image stacks,
   built by chaining synthetic_ground_truth.make_synthetic_pair calls so the
   true composed position is known independently of chaining.py itself —
   not tautological) plus a real-fixture end-to-end check against the
   Hydrilla sample (5x -> 10x-1 -> 20x-1), per plan §9's boundary-case list
   ("skip-level pairs with and without the intermediate level's data
   present").
"""
from pathlib import Path

import numpy as np
import pytest

from magniprep.chaining import (
    ChainConfig,
    ChainHop,
    ChainResult,
    CrossCheckResult,
    PairResolution,
    chain_crop_box,
    compose_chain,
    cross_check,
    intermediate_levels,
    resolve_skip_level_pair,
)
from magniprep.geometry import CropBox, matlab_round
from magniprep.imaging import load_grayscale
from magniprep.registration import RegistrationResult

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_ROOT = REPO_ROOT / "magnification images"

requires_real_fixtures = pytest.mark.skipif(
    not FIXTURE_ROOT.is_dir(), reason="real 'magnification images/' fixture directory not present"
)


def _reg_result(x_min, y_min, confidence=5.0, peak_best=0.9, peak_second=0.2, peak_at_final=0.9):
    return RegistrationResult(
        x_min=x_min,
        y_min=y_min,
        confidence=confidence,
        peak_best=peak_best,
        peak_second=peak_second,
        peak_at_final=peak_at_final,
        method="pyramid_ncc",
    )


class TestIntermediateLevels:
    def test_adjacent_pairs_have_no_intermediate_levels(self):
        assert intermediate_levels(5, 10) == ()
        assert intermediate_levels(10, 20) == ()
        assert intermediate_levels(20, 40) == ()

    def test_single_skip_returns_the_one_level_between(self):
        assert intermediate_levels(5, 20) == (10,)
        assert intermediate_levels(10, 40) == (20,)

    def test_double_skip_returns_both_levels_between_in_ascending_order(self):
        assert intermediate_levels(5, 40) == (10, 20)

    def test_raises_for_unordered_or_equal_magnifications(self):
        with pytest.raises(ValueError):
            intermediate_levels(20, 5)
        with pytest.raises(ValueError):
            intermediate_levels(10, 10)

    def test_raises_for_magnification_not_in_the_supported_set(self):
        with pytest.raises(ValueError):
            intermediate_levels(5, 15)
        with pytest.raises(ValueError):
            intermediate_levels(7, 20)


class TestComposeChain:
    def test_raises_for_empty_hops(self):
        with pytest.raises(ValueError):
            compose_chain(())

    def test_raises_for_non_contiguous_hops(self):
        hops = (
            ChainHop(low_mag=5, high_mag=10, result=_reg_result(100, 50)),
            ChainHop(low_mag=20, high_mag=40, result=_reg_result(10, 10)),  # doesn't start at 10
        )
        with pytest.raises(ValueError):
            compose_chain(hops)

    def test_raises_for_a_hop_with_low_mag_not_less_than_high_mag(self):
        # Found by code review: contiguity alone (prev.high_mag ==
        # next.low_mag) doesn't catch an individual hop that's internally
        # reversed -- e.g. (10x->5x) followed by (5x->20x) is "contiguous"
        # by that check alone despite the first hop being backwards, which
        # would silently compose using an inverted (>1) scale factor.
        hops = (
            ChainHop(low_mag=10, high_mag=5, result=_reg_result(1, 1)),  # reversed
            ChainHop(low_mag=5, high_mag=20, result=_reg_result(1, 1)),
        )
        with pytest.raises(ValueError):
            compose_chain(hops)

    def test_single_hop_chain_passes_position_through_unchanged(self):
        hops = (ChainHop(low_mag=5, high_mag=10, result=_reg_result(123, 45, confidence=3.0)),)
        result = compose_chain(hops)
        assert isinstance(result, ChainResult)
        assert result.x_min == 123
        assert result.y_min == 45
        assert result.confidence == 3.0

    def test_two_hop_composition_matches_independently_hand_computed_position(self):
        # hop1: 10x found at (100, 50) within the 5x frame (scale 5/10=0.5).
        # hop2: 20x found at (40, 30) within the 10x frame (scale 10/20=0.5).
        # Composed position of 20x within the 5x frame, by hand:
        #   x = 100 + 40 * (5/10) = 100 + 20 = 120
        #   y = 50  + 30 * (5/10) = 50  + 15 = 65
        hops = (
            ChainHop(low_mag=5, high_mag=10, result=_reg_result(100, 50, confidence=4.0)),
            ChainHop(low_mag=10, high_mag=20, result=_reg_result(40, 30, confidence=2.0)),
        )
        result = compose_chain(hops)
        assert result.x_min == 120
        assert result.y_min == 65
        assert result.confidence == 2.0  # min of hop confidences, per plan §5 step 2 default rule

    def test_three_hop_composition_matches_independently_hand_computed_position(self):
        # hop1: 10x at (200, 100) in 5x frame (scale 0.5)
        # hop2: 20x at (60, 20) in 10x frame (scale 0.5)
        # hop3: 40x at (10, 4) in 20x frame (scale 0.5)
        # x = 200 + 0.5*(60 + 0.5*10) = 200 + 0.5*65 = 200 + 32.5 = 232.5 -> matlab_round -> 233
        # (matlab_round(232.5) = round-half-AWAY-FROM-ZERO -> 233, not banker's-rounding 232)
        # y = 100 + 0.5*(20 + 0.5*4)  = 100 + 0.5*22   = 100 + 11   = 111
        hops = (
            ChainHop(low_mag=5, high_mag=10, result=_reg_result(200, 100, confidence=5.0)),
            ChainHop(low_mag=10, high_mag=20, result=_reg_result(60, 20, confidence=3.0)),
            ChainHop(low_mag=20, high_mag=40, result=_reg_result(10, 4, confidence=8.0)),
        )
        result = compose_chain(hops)
        assert result.x_min == matlab_round(232.5) == 233
        assert result.y_min == 111
        assert result.confidence == 3.0

    def test_unsupported_confidence_combination_raises(self):
        hops = (ChainHop(low_mag=5, high_mag=10, result=_reg_result(1, 1)),)
        with pytest.raises(ValueError):
            compose_chain(hops, config=ChainConfig(confidence_combination="weighted_product"))


class TestChainCropBox:
    def test_matches_geometry_formula_for_the_full_skip_ratio(self):
        # chain_crop_box must use the FULL low_mag/high_mag ratio (5/20=0.25 here),
        # not any individual hop's ratio, matching what a direct registration at
        # that same skip-level scale would produce (needed for the cross-check to
        # compare like-sized boxes).
        result = ChainResult(x_min=120, y_min=65, confidence=2.0, hops=())
        high_w, high_h = 5120, 3840
        box = chain_crop_box(result, high_w=high_w, high_h=high_h, low_mag=5, high_mag=20)
        assert isinstance(box, CropBox)
        assert box.x_min == 120
        assert box.y_min == 65
        assert box.width == matlab_round(high_w * 0.25)
        assert box.height == matlab_round(high_h * 0.25)


class TestCrossCheck:
    def test_agrees_when_within_tolerance(self):
        chained = ChainResult(x_min=100, y_min=100, confidence=3.0, hops=())
        direct = _reg_result(110, 95, confidence=1.5)  # max(|10|, |5|) = 10
        result = cross_check(chained, direct, tolerance=20)
        assert isinstance(result, CrossCheckResult)
        assert result.agrees is True
        assert result.pixel_disagreement == 10.0
        assert result.tolerance_used == 20

    def test_preserves_the_direct_registration_position_and_confidence(self):
        # Found by code review: on disagreement, the direct result was
        # discarded entirely except for a scalar distance -- exactly the
        # data a manual reviewer needs most (plan §7: "the manifest is the
        # audit trail -- nothing about registration outcomes lives only in
        # a log line").
        chained = ChainResult(x_min=83, y_min=2475, confidence=1.03, hops=())
        direct = _reg_result(378, 1889, confidence=1.01)
        result = cross_check(chained, direct, tolerance=20)
        assert result.direct_x_min == 378
        assert result.direct_y_min == 1889
        assert result.direct_confidence == 1.01

    def test_disagrees_when_beyond_tolerance(self):
        chained = ChainResult(x_min=100, y_min=100, confidence=3.0, hops=())
        direct = _reg_result(150, 100)  # max(|50|, |0|) = 50
        result = cross_check(chained, direct, tolerance=20)
        assert result.agrees is False
        assert result.pixel_disagreement == 50.0

    def test_exactly_at_tolerance_boundary_agrees(self):
        chained = ChainResult(x_min=100, y_min=100, confidence=3.0, hops=())
        direct = _reg_result(120, 100)  # exactly 20
        result = cross_check(chained, direct, tolerance=20)
        assert result.agrees is True

    def test_uses_chebyshev_distance_not_euclidean(self):
        # A large diagonal move where EITHER axis alone would be within
        # tolerance, but combined Euclidean distance would exceed it, must
        # still be judged by the larger single-axis deviation (max), matching
        # how geometry.py's own boundary checks are axis-aligned throughout
        # this codebase, not by a combined radius.
        chained = ChainResult(x_min=100, y_min=100, confidence=3.0, hops=())
        direct = _reg_result(115, 115)  # each axis 15 < 20, would agree
        result = cross_check(chained, direct, tolerance=20)
        assert result.agrees is True
        assert result.pixel_disagreement == 15.0


class TestResolveSkipLevelPair:
    def test_raises_for_adjacent_pair(self):
        # This module's job is specifically skip-level resolution (plan §5
        # step 2) -- adjacent pairs are registered directly elsewhere.
        images = {5: np.zeros((64, 64), dtype=np.uint8), 10: np.zeros((64, 64), dtype=np.uint8)}
        with pytest.raises(ValueError):
            resolve_skip_level_pair(images, low_mag=5, high_mag=10)

    def test_raises_a_clear_error_when_an_endpoint_image_is_missing(self):
        # Found by code review: images_by_level[low_mag]/[high_mag] were
        # indexed directly with no validation, so a missing endpoint (not
        # an intermediate -- that's the documented fallback-to-direct case)
        # raised an opaque KeyError instead of a clear, actionable message,
        # inconsistent with intermediate_levels()'s own ValueError-with-
        # message convention one function away.
        images_missing_low = {10: np.zeros((64, 64), dtype=np.uint8), 20: np.zeros((64, 64), dtype=np.uint8)}
        with pytest.raises(ValueError, match="5"):
            resolve_skip_level_pair(images_missing_low, low_mag=5, high_mag=20)

        images_missing_high = {5: np.zeros((64, 64), dtype=np.uint8), 10: np.zeros((64, 64), dtype=np.uint8)}
        with pytest.raises(ValueError, match="20"):
            resolve_skip_level_pair(images_missing_high, low_mag=5, high_mag=20)

    def test_falls_back_to_direct_when_intermediate_image_missing(self, monkeypatch):
        import magniprep.chaining as chaining_module

        direct_result = _reg_result(300, 200, confidence=4.0)
        calls = []

        def fake_register(low_img, high_img, scale, config=None):
            calls.append(scale)
            return direct_result

        monkeypatch.setattr(chaining_module, "register", fake_register)

        images = {5: np.zeros((64, 64), dtype=np.uint8), 20: np.zeros((64, 64), dtype=np.uint8)}  # no 10x
        resolution = resolve_skip_level_pair(images, low_mag=5, high_mag=20)

        assert isinstance(resolution, PairResolution)
        assert resolution.pair_kind == "skip_level_direct"
        assert resolution.x_min == 300
        assert resolution.y_min == 200
        assert resolution.confidence == 4.0
        assert resolution.chain_hops == ()
        assert resolution.cross_check is None
        assert resolution.raw_chain_confidence is None
        assert calls == [5 / 20]  # exactly one direct registration at the full skip ratio

    def test_chains_and_cross_checks_when_intermediate_available_and_agrees(self, monkeypatch):
        import magniprep.chaining as chaining_module

        hop1_result = _reg_result(100, 50, confidence=4.0)   # 10x within 5x
        hop2_result = _reg_result(40, 30, confidence=2.0)    # 20x within 10x
        direct_result = _reg_result(120, 65, confidence=1.5)  # close to composed (120, 65)

        responses = iter([hop1_result, hop2_result, direct_result])
        calls = []

        def fake_register(low_img, high_img, scale, config=None):
            calls.append(scale)
            return next(responses)

        monkeypatch.setattr(chaining_module, "register", fake_register)

        images = {
            5: np.zeros((64, 64), dtype=np.uint8),
            10: np.zeros((64, 64), dtype=np.uint8),
            20: np.zeros((64, 64), dtype=np.uint8),
        }
        resolution = resolve_skip_level_pair(images, low_mag=5, high_mag=20)

        assert resolution.pair_kind == "skip_level_chained"
        assert resolution.x_min == 120  # composed, see TestComposeChain's hand-computed case
        assert resolution.y_min == 65
        assert resolution.raw_chain_confidence == 2.0  # min(4.0, 2.0), before any override
        assert resolution.confidence == 2.0  # cross-check agrees -> confidence unchanged
        assert resolution.chain_hops == ("5x->10x", "10x->20x")
        assert resolution.cross_check is not None
        assert resolution.cross_check.agrees is True
        assert calls == [5 / 10, 10 / 20, 5 / 20]

    def test_disagreement_forces_confidence_to_zero_for_manual_review(self, monkeypatch):
        import magniprep.chaining as chaining_module

        hop1_result = _reg_result(100, 50, confidence=4.0)
        hop2_result = _reg_result(40, 30, confidence=2.0)   # composed -> (120, 65)
        direct_result = _reg_result(900, 700, confidence=3.0)  # wildly different position

        responses = iter([hop1_result, hop2_result, direct_result])

        def fake_register(low_img, high_img, scale, config=None):
            return next(responses)

        monkeypatch.setattr(chaining_module, "register", fake_register)

        images = {
            5: np.zeros((64, 64), dtype=np.uint8),
            10: np.zeros((64, 64), dtype=np.uint8),
            20: np.zeros((64, 64), dtype=np.uint8),
        }
        resolution = resolve_skip_level_pair(images, low_mag=5, high_mag=20)

        assert resolution.pair_kind == "skip_level_chained"
        assert resolution.raw_chain_confidence == 2.0  # the chain's own (unmodified) confidence is preserved
        assert resolution.confidence == 0.0  # but the USED confidence is forced down by the disagreement
        assert resolution.cross_check.agrees is False

    def test_three_hop_chain_uses_both_intermediates_when_both_available(self, monkeypatch):
        # Found by code review: this test previously asserted only
        # pair_kind/chain_hops, never the composed position or the scales
        # passed to register() -- proving which BRANCH was taken but not
        # that resolve_skip_level_pair's hop-construction wiring (the
        # zip(chain_levels, chain_levels[1:]) loop) is actually correct.
        # compose_chain's own arithmetic is separately unit-tested; what's
        # new here is the wiring around it.
        import magniprep.chaining as chaining_module

        hop1_result = _reg_result(10, 10, confidence=5.0)
        hop2_result = _reg_result(10, 10, confidence=5.0)
        hop3_result = _reg_result(10, 10, confidence=5.0)
        direct_result = _reg_result(0, 0, confidence=5.0)
        responses = iter([hop1_result, hop2_result, hop3_result, direct_result])
        calls = []

        def fake_register(low_img, high_img, scale, config=None):
            calls.append(scale)
            return next(responses)

        monkeypatch.setattr(chaining_module, "register", fake_register)

        images = {m: np.zeros((64, 64), dtype=np.uint8) for m in (5, 10, 20, 40)}
        resolution = resolve_skip_level_pair(images, low_mag=5, high_mag=40)

        assert resolution.pair_kind == "skip_level_chained"
        assert resolution.chain_hops == ("5x->10x", "10x->20x", "20x->40x")
        assert calls == [5 / 10, 10 / 20, 20 / 40, 5 / 40]
        # Independently hand-computed (same formula as
        # TestComposeChain.test_three_hop_composition...):
        # x = y = matlab_round(10 + 0.5*(10 + 0.5*10)) = matlab_round(17.5) = 18
        assert resolution.x_min == 18
        assert resolution.y_min == 18
        assert resolution.raw_chain_confidence == 5.0

    def test_falls_back_to_direct_when_only_one_of_two_intermediates_available(self, monkeypatch):
        # 5->40 needs BOTH 10x and 20x present to chain; having only one
        # must not produce a partial/incomplete chain.
        import magniprep.chaining as chaining_module

        direct_result = _reg_result(5, 5, confidence=2.5)

        def fake_register(low_img, high_img, scale, config=None):
            return direct_result

        monkeypatch.setattr(chaining_module, "register", fake_register)

        images = {5: np.zeros((64, 64), dtype=np.uint8), 10: np.zeros((64, 64), dtype=np.uint8), 40: np.zeros((64, 64), dtype=np.uint8)}  # 20x missing
        resolution = resolve_skip_level_pair(images, low_mag=5, high_mag=40)

        assert resolution.pair_kind == "skip_level_direct"
        assert resolution.chain_hops == ()


class TestResolveSkipLevelPairWithRealRegistration:
    """Real register() calls (not mocked) against synthetic multi-level image
    stacks built by chaining synthetic_ground_truth.make_synthetic_pair, so
    the true composed position is known independently of chaining.py."""

    def test_chains_correctly_on_a_synthetic_three_level_stack(self):
        from magniprep.synthetic_ground_truth import make_synthetic_pair

        rng = np.random.default_rng(42)
        five_x = np.random.default_rng(1).integers(0, 255, size=(960, 1280), dtype=np.uint8)

        pair_10 = make_synthetic_pair(five_x, scale=0.5, rng=rng, crop_xy=(300, 200))
        ten_x = pair_10.high_img
        pair_20 = make_synthetic_pair(ten_x, scale=0.5, rng=rng, crop_xy=(150, 100))
        twenty_x = pair_20.high_img

        # Independently hand-computed expected composed position (not using
        # chaining.py's own compose_chain formula, to avoid tautology):
        expected_x = pair_10.true_x + pair_20.true_x * 0.5
        expected_y = pair_10.true_y + pair_20.true_y * 0.5

        images = {5: five_x, 10: ten_x, 20: twenty_x}
        resolution = resolve_skip_level_pair(images, low_mag=5, high_mag=20)

        assert resolution.pair_kind == "skip_level_chained"
        assert abs(resolution.x_min - expected_x) <= 2
        assert abs(resolution.y_min - expected_y) <= 2

    def test_chains_correctly_on_a_synthetic_four_level_stack(self):
        # Found by code review: the 3-hop (5x->40x) path previously had
        # zero real-or-synthetic-registration coverage -- only mocked
        # branch-selection coverage (which branch is taken), never that a
        # real chain of THREE actual register() calls composes correctly.
        # No real 40x data exists in this repo (plan §12), so this uses the
        # same synthetic-stack methodology as the 2-hop test above, chained
        # one level further.
        from magniprep.synthetic_ground_truth import make_synthetic_pair

        rng = np.random.default_rng(7)
        five_x = np.random.default_rng(2).integers(0, 255, size=(960, 1280), dtype=np.uint8)

        pair_10 = make_synthetic_pair(five_x, scale=0.5, rng=rng, crop_xy=(250, 150))
        ten_x = pair_10.high_img
        pair_20 = make_synthetic_pair(ten_x, scale=0.5, rng=rng, crop_xy=(120, 80))
        twenty_x = pair_20.high_img
        pair_40 = make_synthetic_pair(twenty_x, scale=0.5, rng=rng, crop_xy=(60, 40))
        forty_x = pair_40.high_img

        expected_x = pair_10.true_x + 0.5 * (pair_20.true_x + 0.5 * pair_40.true_x)
        expected_y = pair_10.true_y + 0.5 * (pair_20.true_y + 0.5 * pair_40.true_y)

        images = {5: five_x, 10: ten_x, 20: twenty_x, 40: forty_x}
        resolution = resolve_skip_level_pair(images, low_mag=5, high_mag=40)

        assert resolution.pair_kind == "skip_level_chained"
        assert resolution.chain_hops == ("5x->10x", "10x->20x", "20x->40x")
        assert abs(resolution.x_min - expected_x) <= 2
        assert abs(resolution.y_min - expected_y) <= 2


@requires_real_fixtures
class TestResolveSkipLevelPairRealFixtures:
    def test_hydrilla_5x_to_20x_via_10x_chains_and_cross_checks(self):
        five_x = load_grayscale(FIXTURE_ROOT / "Hydrilla Verticillata Leaf" / "5x.tif")
        ten_x = load_grayscale(FIXTURE_ROOT / "Hydrilla Verticillata Leaf" / "10x" / "10x-1.tif")
        twenty_x = load_grayscale(FIXTURE_ROOT / "Hydrilla Verticillata Leaf" / "20x" / "20x-1.tif")

        images = {5: five_x, 10: ten_x, 20: twenty_x}
        resolution = resolve_skip_level_pair(images, low_mag=5, high_mag=20)

        assert resolution.pair_kind == "skip_level_chained"
        assert resolution.chain_hops == ("5x->10x", "10x->20x")
        # Composed chain position must land within the 5x image bounds.
        assert 0 <= resolution.x_min < five_x.shape[1]
        assert 0 <= resolution.y_min < five_x.shape[0]
