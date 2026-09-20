"""Pixel-index crop execution and output writing (spec MAGNI-DOM-005, FR5/FR6/FR7).

Native-size, no-resampling crop of the low-mag image at a computed
CropBox — mirrors the MATLAB reference's behavior exactly (plan §5 step 7,
§10). This module does NOT decide whether a box is safe to crop (that's
geometry.check_bounds's job, called by pipeline.py before this module is
ever invoked) — crop_image/write_crop re-validate bounds defensively and
raise ValueError on violation, rather than silently clamping or producing
a partial crop, but the routing decision (skip vs. crop) belongs upstream.
"""
from pathlib import Path

import cv2
import numpy as np

from magniprep.geometry import CropBox


def crop_image(image: np.ndarray, box: CropBox) -> np.ndarray:
    """Pixel-index slice of `image` at `box`, no resampling. Raises
    ValueError if `box` is not fully within `image`'s bounds — this is a
    defensive re-check, not the primary bounds-validation mechanism (see
    module docstring)."""
    height, width = image.shape[:2]
    if box.x_min < 0 or box.y_min < 0 or box.x_max >= width or box.y_max >= height:
        raise ValueError(
            f"CropBox {box} is not fully within image bounds ({width}x{height})"
        )
    return image[box.y_min : box.y_max + 1, box.x_min : box.x_max + 1].copy()


def crop_filename(high_stem: str, low_stem: str, low_ext: str) -> str:
    """Output crop filename per plan §4's naming convention:
    <high_stem>__crop_from_<low_stem>.<low_ext> — keeps the low-mag
    image's native extension, matching MATLAB's format-preservation
    behavior."""
    ext = low_ext if low_ext.startswith(".") else f".{low_ext}"
    return f"{high_stem}__crop_from_{low_stem}{ext}"


def write_crop(image: np.ndarray, box: CropBox, output_path: Path) -> None:
    """Crops `image` at `box` and writes it to `output_path`, creating any
    missing parent directories. Raises ValueError (and writes nothing) if
    `box` is out of bounds — see crop_image."""
    crop = crop_image(image, box)  # raises before any filesystem write on an invalid box
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), crop):
        # cv2.imwrite returns False (rather than raising) on several
        # failure modes -- disk full, permission denied, unwritable
        # target -- so a silently-ignored return value here would let a
        # caller record status="matched" with an output_crop_path that
        # doesn't actually exist on disk.
        raise OSError(f"cv2.imwrite failed to write crop to {output_path}")
