"""magnigan.degrade: calibrate the real low-mag degradation from training pairs and
synthesise low-mag images from any high-mag patch (GAN-FR11, GAN-NFR2)."""
import json

import cv2
import numpy as np
import pytest

from magnigan.bundle import build_bundle
from magnigan.degrade import (
    DegradationModel, calibrate_bundle, calibrate_pair, main, synthesize_lr,
)
from magnigan.splits import LeakageError
from tests.gan_fixtures import make_export, texture


def _degraded_pair(sigma_lr, noise, gain=0.8, offset=20.0, seed=0, shape=(96, 128), scale=2):
    hr = texture((shape[0] * scale, shape[1] * scale), seed, sigma=4.0)
    reduced = cv2.resize(hr, (shape[1], shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32)
    blurred = cv2.GaussianBlur(reduced, (0, 0), sigma_lr) if sigma_lr > 0 else reduced
    rng = np.random.default_rng(seed + 100)
    lr = blurred * gain + offset + rng.normal(0, noise, reduced.shape)
    return np.clip(np.rint(lr), 0, 255).astype(np.uint8), hr


@pytest.mark.parametrize("sigma, noise", [(1.5, 3.0), (0.8, 1.0), (2.5, 5.0)])
def test_calibration_recovers_a_known_blur_and_noise_despite_an_exposure_change(sigma, noise):
    lr, hr = _degraded_pair(sigma, noise, seed=int(sigma * 10))
    fit = calibrate_pair(lr, hr, np.ones(hr.shape, np.uint8), scale=2)
    assert fit["sigma_lr"] == pytest.approx(sigma, abs=0.2)
    assert fit["noise_std"] == pytest.approx(noise, rel=0.25, abs=0.6)


@pytest.mark.parametrize("shift", [2, 5])
def test_calibration_ignores_a_residual_misalignment(shift):
    # D13: the real pairs keep a few pixels of residual misregistration; a pixel-domain fit
    # absorbed it as blur (sigma pinned at the grid maximum). The spectrum ignores phase.
    lr, hr = _degraded_pair(1.2, 2.0, seed=7)
    shifted = np.roll(lr, shift, axis=1)
    fit = calibrate_pair(shifted, hr, np.ones(hr.shape, np.uint8), scale=2)
    assert fit["sigma_lr"] == pytest.approx(1.2, abs=0.2)
    assert fit["noise_std"] == pytest.approx(2.0, rel=0.3, abs=0.6)


def test_a_sharp_low_mag_image_gets_a_small_sigma_and_its_noise_from_flat_regions():
    lr, hr = _degraded_pair(0.3, 1.5, seed=8)
    fit = calibrate_pair(lr, hr, np.ones(hr.shape, np.uint8), scale=2)
    assert fit["sigma_lr"] < 0.6
    assert fit["noise_std"] == pytest.approx(1.5, rel=0.35, abs=0.6)


def test_masked_pixels_are_ignored_by_calibration():
    lr, hr = _degraded_pair(1.5, 2.0, seed=4)
    mask = np.ones(hr.shape, np.uint8)
    hr_bad = hr.copy()
    hr_bad[:, :40] = 0
    mask[:, :40] = 0
    fit = calibrate_pair(lr, hr_bad, mask, scale=2)
    assert fit["sigma_lr"] == pytest.approx(1.5, abs=0.25)


def test_synthesis_is_deterministic_and_matches_the_physics():
    hr = texture((128, 160), 5)
    a = synthesize_lr(hr, 2, sigma_lr=1.2, noise_std=2.0, rng=np.random.default_rng(1))
    b = synthesize_lr(hr, 2, sigma_lr=1.2, noise_std=2.0, rng=np.random.default_rng(1))
    np.testing.assert_array_equal(a, b)
    assert a.shape == (64, 80) and a.dtype == np.uint8
    plain = synthesize_lr(hr, 2, sigma_lr=0.0, noise_std=0.0, rng=np.random.default_rng(1))
    np.testing.assert_array_equal(plain, cv2.resize(hr, (80, 64), interpolation=cv2.INTER_AREA))


def test_synthesis_then_calibration_round_trips():
    hr = texture((192, 256), 6, sigma=4.0)
    lr = synthesize_lr(hr, 2, sigma_lr=1.8, noise_std=2.5, rng=np.random.default_rng(2))
    fit = calibrate_pair(lr, hr, np.ones(hr.shape, np.uint8), scale=2)
    assert fit["sigma_lr"] == pytest.approx(1.8, abs=0.2)


def test_model_ranges_come_from_calibration_quantiles_and_sampling_stays_inside():
    cal = {"fold": "final", "transitions": {"10x->20x": {"scale": 2, "per_pair": [
        {"sigma_lr": s, "noise_std": n} for s, n in zip(np.linspace(1, 2, 11), np.linspace(2, 4, 11))]}}}
    model = DegradationModel.from_calibration(cal, "10x->20x", expected_fold="final")
    assert model.sigma_range == pytest.approx((1.1, 1.9)) and model.noise_range == pytest.approx((2.2, 3.8))
    rng = np.random.default_rng(0)
    for _ in range(50):
        s, n = model.sample(rng)
        assert 1.1 <= s <= 1.9 and 2.2 <= n <= 3.8
    with pytest.raises(KeyError):
        DegradationModel.from_calibration(cal, "5x->10x", expected_fold="final")


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("cal")
    make_export(root / "export", [{"sample": s, "low_mag": 10, "high_mag": 20, "seed": i}
                                  for i, s in enumerate(["A", "A", "A", "B", "B"])])
    build_bundle(root / "export", root / "bundle", scale=2)
    return root / "bundle"


def test_fold_calibration_never_reads_the_held_out_specimen(bundle):
    splits = json.loads((bundle / "splits.json").read_text())
    fold = next(f for f in splits["folds"] if f["test_specimen"] == "A")
    cal = calibrate_bundle(bundle, fold="test=A")
    used = {p["pair_id"] for t in cal["transitions"].values() for p in t["per_pair"]}
    assert used and used <= set(fold["train"] + fold["val"])
    assert used.isdisjoint(fold["test"])
    assert cal["fold"] == "test=A" and sorted(cal["pair_ids"]) == sorted(used)


def test_final_calibration_uses_every_training_pair(bundle):
    splits = json.loads((bundle / "splits.json").read_text())
    cal = calibrate_bundle(bundle, fold="final")
    used = {p["pair_id"] for t in cal["transitions"].values() for p in t["per_pair"]}
    assert used == set(splits["final"]["train"] + splits["final"]["val"])


def test_calibrating_on_an_explicit_test_pair_is_refused(bundle):
    splits = json.loads((bundle / "splits.json").read_text())
    fold = next(f for f in splits["folds"] if f["test_specimen"] == "A")
    with pytest.raises(LeakageError):
        calibrate_bundle(bundle, fold="test=A", pair_ids=fold["test"][:1])


def test_cli_writes_calibration_and_preview(bundle, tmp_path):
    out = tmp_path / "cal.json"
    assert main(["calibrate", str(bundle), str(out), "--fold", "test=B"]) == 0
    cal = json.loads(out.read_text())
    assert cal["version"] == 1 and "10x->20x" in cal["transitions"]
    assert main(["preview", str(bundle), str(out), str(tmp_path / "prev"), "--pairs", "2"]) == 0
    assert (tmp_path / "prev" / "preview.png").is_file()
    summary = json.loads((tmp_path / "prev" / "preview.json").read_text())
    assert len(summary["pairs"]) == 2
    cal_pairs = {p["pair_id"]: p for t in cal["transitions"].values() for p in t["per_pair"]}
    for row in summary["pairs"]:
        assert {"ncc_real_vs_synthetic", "spectrum_log_rmse_synthetic", "spectrum_log_rmse_plain_area"} <= set(row)
        # each preview row uses that pair's own fitted degradation and exposure, so the difference
        # column shows only what the model cannot explain
        fitted = cal_pairs[row["pair_id"]]
        assert (row["sigma_lr"], row["noise_std"], row["gain"], row["offset"]) == (
            fitted["sigma_lr"], fitted["noise_std"], fitted["gain"], fitted["offset"])


# ---- review fixes (M4, M5, L2) ----

def test_a_fit_without_enough_signal_is_flagged_not_reported_as_no_blur():
    flat = np.full((96, 128), 120, np.uint8)
    noisy = np.clip(flat + np.random.default_rng(0).normal(0, 2, flat.shape), 0, 255).astype(np.uint8)
    hr = np.full((192, 256), 120, np.uint8)
    fit = calibrate_pair(noisy, hr, np.ones(hr.shape, np.uint8), scale=2)
    assert fit["converged"] is False


def test_unconverged_pairs_do_not_shape_the_synthesis_ranges():
    per_pair = [{"sigma_lr": s, "noise_std": 2.0, "converged": True} for s in (1.0, 1.1, 1.2, 1.3)]
    per_pair += [{"sigma_lr": 0.0, "noise_std": 9.0, "converged": False}] * 4
    cal = {"fold": "test=A", "transitions": {"10x->20x": {"scale": 2, "per_pair": per_pair}}}
    model = DegradationModel.from_calibration(cal, "10x->20x", expected_fold="test=A")
    assert model.sigma_range[0] >= 1.0 and model.noise_range[1] == pytest.approx(2.0)


def test_a_calibration_from_another_fold_is_refused():
    cal = {"fold": "test=A", "transitions": {"10x->20x": {"scale": 2, "per_pair": [
        {"sigma_lr": 1.0, "noise_std": 2.0, "converged": True}] * 3}}}
    with pytest.raises(ValueError, match="fold"):
        DegradationModel.from_calibration(cal, "10x->20x", expected_fold="test=B")


def test_too_few_converged_pairs_is_an_error():
    cal = {"fold": "final", "transitions": {"10x->20x": {"scale": 2, "per_pair": [
        {"sigma_lr": 0.0, "noise_std": 2.0, "converged": False}] * 5}}}
    with pytest.raises(ValueError, match="converged"):
        DegradationModel.from_calibration(cal, "10x->20x", expected_fold="final")


def test_an_unusable_pair_is_skipped_and_listed_not_fatal(bundle, monkeypatch):
    from magnigan import degrade as dg
    real = dg.calibrate_pair
    calls = []

    def flaky(lr, hr, mask, scale):
        calls.append(1)
        if len(calls) == 1:
            raise ValueError("valid region too small to calibrate")
        return real(lr, hr, mask, scale)

    monkeypatch.setattr(dg, "calibrate_pair", flaky)
    cal = calibrate_bundle(bundle, fold="final")
    assert len(cal["skipped"]) == 1 and "too small" in cal["skipped"][0]["reason"]
