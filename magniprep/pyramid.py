"""Matched-density image pyramid construction (spec MAGNI-DOM-003).

Used by registration.py to run its coarse-to-fine search at matched
effective pixel density between the low-mag parent and the (already
scale-resized) high-mag template — see plan §5 step 4, which is explicit
that the scale reduction must happen INSIDE this pyramid stage, not as a
one-shot pre-decimation, precisely because pre-decimating a template all
the way to its final size before any correlation runs throws away the
high-frequency detail that makes correlation discriminative (the exact
setup that fails hardest on repetitive microscopy texture).
"""
import cv2
import numpy as np


def build_pyramid(image: np.ndarray, num_levels: int, downscale_factor: int = 2) -> tuple[np.ndarray, ...]:
    """Return `num_levels` progressively downsampled copies of `image`,
    level 0 being the original (unmodified) array and each subsequent level
    downsampled by `downscale_factor` relative to the previous one, using
    area-average interpolation (appropriate for downsampling, and
    deliberately different from synthetic_ground_truth's Lanczos upsampling
    — see that module's docstring for why that distinction matters)."""
    if num_levels < 1:
        raise ValueError(f"num_levels must be >= 1, got {num_levels}")
    if downscale_factor < 1:
        raise ValueError(f"downscale_factor must be >= 1, got {downscale_factor}")

    levels = [image.copy()]
    for _ in range(num_levels - 1):
        prev = levels[-1]
        h, w = prev.shape[:2]
        new_h, new_w = round(h / downscale_factor), round(w / downscale_factor)
        if new_h < 1 or new_w < 1:
            raise ValueError(
                f"Requested {num_levels} levels at downscale_factor={downscale_factor} "
                f"would shrink a {image.shape[:2]} image below 1x1"
            )
        levels.append(cv2.resize(prev, (new_w, new_h), interpolation=cv2.INTER_AREA))
    return tuple(levels)
