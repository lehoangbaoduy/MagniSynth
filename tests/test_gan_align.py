"""magnigan.align: refine a reviewed (LR crop, HR image) pair to sub-pixel
alignment by warping the HR onto the native LR grid (GAN-FR3, PRD R2).

Sign convention under test: dx_lr/dy_lr is the shift d (in LR pixels) such
that down(hr)(p + d) matches lr(p); tests.gan_fixtures.make_pair builds pairs
with exactly that relation, so the recovered shift must equal shift_lr.
"""
import cv2
import numpy as np
import pytest

from magnigan.align import AlignmentConfig, refine_alignment
from tests.gan_fixtures import make_pair, texture


def _ncc(a, b, mask=None):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    if mask is not None:
        keep = mask > 0
        a, b = a[keep], b[keep]
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


@pytest.mark.parametrize("scale", [2, 4])
@pytest.mark.parametrize("shift", [(0.6, -1.3), (-2.25, 0.4), (0.0, 0.0)])
def test_recovers_a_known_subpixel_shift(scale, shift):
    lr, hr, _ = make_pair((96, 128), scale, shift_lr=shift, seed=3)
    result = refine_alignment(lr, hr, scale)
    assert result.ok, result.reason
    assert result.dx_lr == pytest.approx(shift[0], abs=0.1)
    assert result.dy_lr == pytest.approx(shift[1], abs=0.1)
    assert result.scale == pytest.approx(1.0, abs=0.003)


AFFINE = AlignmentConfig(motion="affine")


def test_recovers_a_small_scale_error_when_affine_is_enabled():
    lr, hr, _ = make_pair((120, 160), 2, shift_lr=(0.5, 0.0), zoom=1.01, seed=5)
    result = refine_alignment(lr, hr, 2, AFFINE)
    assert result.ok, result.reason
    assert result.scale == pytest.approx(1.01, abs=0.003)


def test_aligned_hr_reduces_to_the_lr_better_than_the_raw_hr():
    lr, hr, hr_true = make_pair((96, 128), 2, shift_lr=(1.4, -0.7), seed=7)
    result = refine_alignment(lr, hr, 2)
    assert result.ok
    down = cv2.resize(result.hr_aligned, (128, 96), interpolation=cv2.INTER_AREA)
    down_mask = cv2.resize(result.valid_mask, (128, 96), interpolation=cv2.INTER_NEAREST)
    assert result.ncc_after > result.ncc_before
    # ncc_after is blur-matched (D2), so its absolute value is capped for this sharp synthetic
    # LR; the raw reduction below is the absolute check.
    assert _ncc(down, lr, down_mask) > 0.97
    # and it really is the registered truth, not just something correlated
    assert _ncc(result.hr_aligned, hr_true, result.valid_mask) > 0.95


def test_outputs_are_uint8_hr_sized_and_the_inputs_are_untouched():
    lr, hr, _ = make_pair((96, 128), 2, shift_lr=(2.0, 1.0), seed=8)
    lr_before, hr_before = lr.copy(), hr.copy()
    result = refine_alignment(lr, hr, 2)
    assert result.hr_aligned.dtype == np.uint8 and result.hr_aligned.shape == hr.shape
    assert result.valid_mask.dtype == np.uint8 and result.valid_mask.shape == hr.shape
    np.testing.assert_array_equal(lr, lr_before)  # the LR is never resampled or modified
    np.testing.assert_array_equal(hr, hr_before)


def test_the_mask_marks_pixels_pulled_from_outside_the_hr_as_invalid():
    lr, hr, _ = make_pair((96, 128), 2, shift_lr=(3.0, 0.0), seed=9)
    result = refine_alignment(lr, hr, 2)
    assert result.ok
    assert set(np.unique(result.valid_mask)) <= {0, 1}
    # shifting right by 3 LR px (6 HR px) leaves the right-hand strip without source pixels
    assert result.valid_mask[:, -4:].max() == 0
    # everything else is valid except the cubic kernel's 1-2 px frame (+1 px for the tiny dy)
    assert result.valid_mask[3:-3, 1:-12].min() == 1


def test_unrelated_images_are_rejected_with_a_reason():
    lr = texture((96, 128), 1)
    hr = texture((192, 256), 2)
    result = refine_alignment(lr, hr, 2)
    assert not result.ok
    assert result.ncc_after < AlignmentConfig().min_ncc_after   # rejected because nothing matches
    # either no correction was proposed (low_ncc) or a far one was declined (residual_too_large)
    assert result.reason in {"low_ncc", "residual_too_large"}


def test_a_shift_beyond_the_limit_rejects_a_pair_whose_reviewed_placement_is_poor():
    lr, hr, _ = make_pair((96, 128), 2, shift_lr=(10.0, 0.0), seed=11)
    result = refine_alignment(lr, hr, 2, AlignmentConfig(max_shift_lr_px=3.0))
    assert not result.ok
    assert result.reason == "residual_too_large"
    assert result.declined == "residual_too_large"


def test_a_correction_beyond_the_limit_is_declined_when_the_reviewed_placement_is_good():
    # D3: on these specimens a modest gain at a large shift is the NCC plateau, not evidence;
    # when the reviewed placement already passes the structural floor it is kept as is
    lr, hr, _ = make_pair((96, 128), 2, shift_lr=(2.5, 0.0), seed=31)
    result = refine_alignment(lr, hr, 2, AlignmentConfig(max_shift_lr_px=1.0))
    assert result.ok and result.reason is None
    assert result.refinement == "identity" and result.declined == "residual_too_large"
    assert (result.dx_lr, result.dy_lr) == (0.0, 0.0)
    assert result.ncc_after == result.ncc_before
    np.testing.assert_array_equal(result.hr_aligned, hr)


def test_a_scale_error_beyond_the_limit_is_rejected():
    lr, hr, _ = make_pair((120, 160), 2, zoom=1.04, seed=12)
    result = refine_alignment(lr, hr, 2, AlignmentConfig(max_scale_dev=0.02, motion="affine",
                                                         min_ncc_after=0.99))
    assert not result.ok
    assert result.reason == "scale_out_of_range" and result.declined == "scale_out_of_range"


def test_low_ncc_threshold_is_enforced():
    lr, hr, _ = make_pair((96, 128), 2, shift_lr=(0.7, 0.3), seed=13)
    result = refine_alignment(lr, hr, 2, AlignmentConfig(min_ncc_after=1.0))   # never reached exactly
    assert not result.ok
    assert result.reason == "low_ncc"


def test_hr_must_be_exactly_scale_times_the_lr():
    lr, hr, _ = make_pair((96, 128), 2, seed=14)
    with pytest.raises(ValueError, match="shape"):
        refine_alignment(lr, hr[:-1], 2)
    with pytest.raises(ValueError, match="uint8"):
        refine_alignment(lr.astype(np.float32), hr, 2)


def test_summary_is_json_friendly():
    lr, hr, _ = make_pair((96, 128), 2, shift_lr=(0.3, 0.2), seed=15)
    summary = refine_alignment(lr, hr, 2).summary()
    assert set(summary) == {"ok", "reason", "refinement", "declined", "dx_lr", "dy_lr", "scale",
                            "rotation_deg", "ncc_before", "ncc_after"}
    assert all(isinstance(summary[k], float) for k in ("dx_lr", "dy_lr", "scale", "rotation_deg"))


# ---- D2: real pairs (2026-11-17 backup) showed ECC wandering to false optima on
# near-repetitive specimen texture (shifts of 100-400 px, scale 0.79-1.16, lower NCC).
# A correction is applied only when it improves the blur-matched NCC; otherwise the
# human-reviewed placement (identity) is kept.

def _wild_warp(*args, **kwargs):
    return np.array([[0.85, 0.0, 300.0], [0.0, 0.85, -80.0]], dtype=np.float32)


def test_a_wandering_ecc_that_lowers_the_match_keeps_the_reviewed_placement(monkeypatch):
    from magnigan import align as align_mod
    lr, hr, _ = make_pair((96, 128), 2, seed=21)
    monkeypatch.setattr(align_mod, "_ecc", _wild_warp)
    result = refine_alignment(lr, hr, 2)
    assert result.ok and result.refinement == "identity"
    assert (result.dx_lr, result.dy_lr, result.scale) == (0.0, 0.0, 1.0)
    np.testing.assert_array_equal(result.hr_aligned, hr)


def test_ecc_failure_keeps_the_reviewed_placement(monkeypatch):
    from magnigan import align as align_mod
    lr, hr, _ = make_pair((96, 128), 2, seed=22)

    def fail(*a, **k):
        raise cv2.error("did not converge")

    monkeypatch.setattr(align_mod, "_ecc", fail)
    result = refine_alignment(lr, hr, 2)
    assert result.ok and result.refinement == "identity"


def test_a_correction_with_no_real_gain_is_not_applied():
    lr, hr, _ = make_pair((96, 128), 2, seed=23)
    result = refine_alignment(lr, hr, 2, AlignmentConfig(min_ncc_gain=0.5))
    assert result.ok and result.refinement == "identity"


def test_default_refinement_is_translation_only_and_affine_is_opt_in():
    # D3: on the real pairs the affine stage wandered (scale 0.77-1.4) and Unit M found no
    # gain from scale, so the default never applies an affine warp
    assert AlignmentConfig().motion == "translation"
    lr, hr, _ = make_pair((96, 128), 2, shift_lr=(1.2, -0.8), seed=24)
    assert refine_alignment(lr, hr, 2).refinement == "translation"
    lr, hr, _ = make_pair((120, 160), 2, zoom=1.012, seed=25)
    assert refine_alignment(lr, hr, 2).refinement != "affine"
    # affine mode can apply a scale (a 1.2% zoom gains less than the default 0.01 here)
    assert refine_alignment(lr, hr, 2, AlignmentConfig(motion="affine", min_ncc_gain=0.001)).refinement == "affine"


def test_unknown_motion_is_refused():
    with pytest.raises(ValueError):
        AlignmentConfig(motion="homography")


def test_ncc_is_measured_on_a_band_pass_that_tolerates_softer_optics():
    # an LR that is optically softer than the reduced HR still scores as a good match in the
    # default (4, 32) LR-px band, but not in a band that keeps the finest detail
    lr, hr, _ = make_pair((96, 128), 2, seed=26)
    soft = cv2.GaussianBlur(lr, (0, 0), 2.0)
    fine = refine_alignment(soft, hr, 2, AlignmentConfig(score_band_lr_px=(0.5, 32.0))).ncc_before
    default = refine_alignment(soft, hr, 2).ncc_before
    assert default > fine and default > 0.9


def test_a_band_pass_ignores_an_illumination_gradient():
    # D3: blurred-intensity NCC rewarded big warps that matched illumination fall-off on the
    # real images; the band-pass score must not care about a smooth gradient across the HR
    # (a band sized for this small synthetic image; reflected borders within 3 sigma of the
    # edge are not linear, which on real 2560 px crops is a thin margin)
    cfg = AlignmentConfig(score_band_lr_px=(2.0, 8.0))
    lr, hr, _ = make_pair((96, 128), 2, seed=27)
    ramp = np.linspace(-20, 20, hr.shape[1], dtype=np.float32)[None, :]
    lit = np.clip(hr.astype(np.float32) + ramp, 0, 255).astype(np.uint8)
    plain_score = refine_alignment(lr, hr, 2, cfg).ncc_before
    assert refine_alignment(lr, lit, 2, cfg).ncc_before == pytest.approx(plain_score, abs=0.02)


def test_band_must_be_ordered():
    with pytest.raises(ValueError):
        AlignmentConfig(score_band_lr_px=(32.0, 4.0))


def test_affine_mode_keeps_a_good_translation_when_the_affine_stage_is_out_of_limits(monkeypatch):
    # review M4: a declined affine stage must not throw away a translation that was in limits
    from magnigan import align as align_mod
    lr, hr, _ = make_pair((96, 128), 2, shift_lr=(1.5, -1.0), seed=32)
    real_ecc = align_mod._ecc

    def ecc(lr_f, target, warp, motion, cfg):
        if motion == cv2.MOTION_AFFINE:  # a "better" affine with a 10% zoom -> out of limits
            return np.array([[1.1, 0.0, warp[0, 2]], [0.0, 1.1, warp[1, 2]]], dtype=np.float32)
        return real_ecc(lr_f, target, warp, motion, cfg)

    monkeypatch.setattr(align_mod, "_ecc", ecc)
    monkeypatch.setattr(align_mod, "_score", lambda lr_band, small, warp, band: (
        0.99 if abs(warp[0, 0] - 1.1) < 1e-6 else (0.9 if abs(warp[0, 2]) > 0.5 else 0.5)))
    result = refine_alignment(lr, hr, 2, AlignmentConfig(motion="affine"))
    assert result.ok and result.refinement == "translation"
    assert result.declined == "scale_out_of_range"
    assert result.dx_lr == pytest.approx(1.5, abs=0.15)
