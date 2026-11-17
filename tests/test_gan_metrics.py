"""magnigan.metrics + magnigan.baselines: shift-tolerant, mask-aware PSNR/SSIM, LPIPS,
and the bicubic/Lanczos baselines (GAN-FR30 methods 1-2, GAN-FR31)."""
import os

import cv2
import numpy as np
import pytest

from magnigan.baselines import upscale_classical
from magnigan.metrics import PSNR_CAP, pair_metrics, psnr, shift_tolerant
from tests.gan_fixtures import texture


def test_psnr_of_identical_images_is_capped_and_ssim_is_one():
    a = texture((64, 64), 1)
    m = pair_metrics(a, a, max_shift=0)
    assert m["psnr"] == PSNR_CAP and m["ssim"] == pytest.approx(1.0)
    assert psnr(a, a) == PSNR_CAP


def test_a_one_pixel_shift_is_forgiven_within_the_tolerance():
    hr = texture((80, 80), 2)
    out = np.roll(hr, 1, axis=1)
    strict = pair_metrics(out, hr, max_shift=0)
    tolerant = pair_metrics(out, hr, max_shift=2)
    assert tolerant["psnr"] > strict["psnr"] + 10
    assert tuple(tolerant["shift"]) in {(1, 0), (-1, 0)}


def test_masked_out_pixels_do_not_count():
    hr = texture((64, 64), 3)
    out = hr.copy()
    out[:, :16] = 0
    mask = np.ones_like(hr)
    mask[:, :16] = 0
    assert pair_metrics(out, hr, mask=mask, max_shift=0)["psnr"] == PSNR_CAP


def test_metrics_require_uint8_images_of_one_shape():
    a = texture((16, 16), 4)
    with pytest.raises(ValueError):
        pair_metrics(a.astype(np.float32), a)
    with pytest.raises(ValueError):
        pair_metrics(a, a[:8])


def test_shift_tolerant_picks_the_best_shift():
    hr = texture((40, 40), 5)
    out = np.roll(np.roll(hr, 2, axis=0), -1, axis=1)
    _, shift = shift_tolerant(out, hr, None, 2, lambda a, b, m: -float(np.abs(a.astype(int) - b).mean()))
    assert shift in ((1, -2), (-1, 2))


@pytest.mark.parametrize("method", ["bicubic", "lanczos"])
@pytest.mark.parametrize("scale", [2, 4])
def test_classical_baselines_upscale_uint8(method, scale):
    lr = texture((20, 30), 6)
    out = upscale_classical(lr, scale, method)
    assert out.shape == (20 * scale, 30 * scale) and out.dtype == np.uint8
    flat = np.full((10, 10), 77, np.uint8)
    assert (upscale_classical(flat, scale, method) == 77).all()


def test_baselines_share_the_pixel_centre_convention():
    # reducing a baseline output by INTER_AREA gives back the LR (the convention align.py uses)
    lr = texture((40, 40), 7, sigma=6)
    up = upscale_classical(lr, 2, "bicubic")
    back = cv2.resize(up, (40, 40), interpolation=cv2.INTER_AREA)
    assert np.abs(back.astype(int) - lr.astype(int))[4:-4, 4:-4].max() <= 2


def test_unknown_baseline_is_refused():
    with pytest.raises(ValueError):
        upscale_classical(texture((8, 8), 1), 2, "nearest-ish")


@pytest.mark.skipif(os.environ.get("MAGNIGAN_NETWORK_TESTS") != "1",
                    reason="LPIPS downloads its backbone on first use; set MAGNIGAN_NETWORK_TESTS=1")
def test_lpips_is_zero_for_identical_images():
    pytest.importorskip("lpips")
    a = texture((64, 64), 8)
    assert pair_metrics(a, a, max_shift=0, with_lpips=True)["lpips"] == pytest.approx(0.0, abs=1e-4)
