"""Synthetic ground-truth pair generation (spec MAGNI-DOM-003).

The project's primary registration-accuracy gate, in the absence of any
prior MATLAB-produced coordinates or output to compare against (plan §9,
§10, §12 decision #1). Crops a known rectangle out of a real, existing
low-mag image and resamples it up to simulate what a genuine higher-
magnification capture of that exact physical region would look like —
matching the empirically-confirmed real-world convention that every
magnification level shares the same native sensor pixel dimensions.

Critical, deliberate design choices (both found necessary by code review,
not obvious up front — see progress doc):

1. Synthesis uses Lanczos interpolation (cv2.INTER_LANCZOS4) to upsample,
   while registration.py's pyramid search uses area-average interpolation
   (cv2.INTER_AREA) to downsample. Using the SAME interpolation for both
   would make the up-then-down resampling chain close to an identity
   operation, so the matcher would look artificially perfect — validating
   the resampling round-trip rather than real registration.

2. Noise (and a small Gaussian blur simulating defocus) is applied to the
   CROP, BEFORE it is upsampled — not to the final upsampled image. Noise
   added AFTER upsampling is high-frequency relative to the crop's native
   resolution, and area-average downsampling (which is exactly what
   registration.py's matcher does to compare the template back against the
   parent image) largely cancels high-frequency noise back out — at an 8x
   upsample factor (scale=0.125), std=2.0 noise added post-upsample
   averages down to std~0.25 after the matcher's own downsampling,
   an imperceptible perturbation. Applying it to the crop first means the
   perturbation is baked into the low-frequency content the Lanczos
   upsampling then spreads across neighboring pixels — it survives the
   matcher's downsampling because it isn't just high-frequency noise
   anymore. See test_perturbation_survives_the_matchers_own_downsampling.

Both are still acknowledged as a partial, insufficient stand-in for real
cross-magnification differences (real focus, exposure, and possibly
staining/contrast variation) that a pure resample-plus-noise can never
fully reproduce — see plan §9's stated limitation of synthetic ground
truth.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from magniprep.geometry import matlab_round


@dataclass(frozen=True)
class SyntheticPair:
    high_img: np.ndarray
    true_x: int
    true_y: int
    scale: float


def make_synthetic_pair(
    low_img: np.ndarray,
    scale: float,
    rng: np.random.Generator,
    noise_std: float = 2.0,
    blur_sigma: float = 0.6,
    crop_xy: tuple[int, int] | None = None,
) -> SyntheticPair:
    """Synthesize a high-mag capture of a region of `low_img`. `scale` is
    low_mag/high_mag as elsewhere in this project. Raises ValueError if
    `scale` doesn't produce a usable (positive, fits-within-image) crop.
    noise_std and blur_sigma are applied to the crop BEFORE upsampling —
    see module docstring for why that ordering matters."""
    low_h, low_w = low_img.shape[:2]
    crop_w = matlab_round(low_w * scale)
    crop_h = matlab_round(low_h * scale)
    if crop_w < 1 or crop_h < 1 or crop_w > low_w or crop_h > low_h:
        raise ValueError(
            f"scale={scale} produces an unusable crop size ({crop_w}x{crop_h}) "
            f"for a {low_w}x{low_h} image"
        )

    if crop_xy is None:
        x = int(rng.integers(0, low_w - crop_w + 1))
        y = int(rng.integers(0, low_h - crop_h + 1))
    else:
        x, y = crop_xy
        if not (0 <= x <= low_w - crop_w) or not (0 <= y <= low_h - crop_h):
            raise ValueError(
                f"crop_xy={crop_xy} is out of bounds for a {crop_w}x{crop_h} crop "
                f"from a {low_w}x{low_h} image (valid range: x in [0, {low_w - crop_w}], "
                f"y in [0, {low_h - crop_h}])"
            )

    crop = low_img[y : y + crop_h, x : x + crop_w].astype(np.float32)

    if blur_sigma > 0:
        crop = cv2.GaussianBlur(crop, (0, 0), blur_sigma)
    if noise_std > 0:
        crop = crop + rng.normal(0, noise_std, size=crop.shape)
    crop = np.clip(crop, 0, 255).astype(low_img.dtype)

    high_img = cv2.resize(crop, (low_w, low_h), interpolation=cv2.INTER_LANCZOS4)
    return SyntheticPair(high_img=high_img, true_x=x, true_y=y, scale=scale)
