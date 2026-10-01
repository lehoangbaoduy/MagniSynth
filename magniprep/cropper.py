"""Pixel-index crop execution and output writing (spec MAGNI-DOM-005, FR5/FR6/FR7).

Native-size, no-resampling crop of the low-mag image at a computed
CropBox — mirrors the MATLAB reference's behavior exactly (plan §5 step 7,
§10). This module does NOT decide whether a box is safe to crop (that's
geometry.check_bounds's job, called by pipeline.py before this module is
ever invoked) — crop_image/write_crop re-validate bounds defensively and
raise ValueError on violation, rather than silently clamping or producing
a partial crop, but the routing decision (skip vs. crop) belongs upstream.

crop_with_padding/write_padded_crop (Unit U) are the one deliberate
exception: for a box KNOWN to legitimately extend past the low-mag frame
(an automatic out-of-frame/out-of-bounds match, or a manual anchor
overhang), the low-mag crop and the real high-mag capture reviewed beside
it should cover the same field of view at the same size -- so the missing
part is synthesized with a fill color (e.g. matching a white background)
rather than raising, or silently shrinking the output like clip_box would.
"""
from pathlib import Path

import cv2
import numpy as np

from magniprep.geometry import CropBox, clip_box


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


def crop_with_padding(image: np.ndarray, box: CropBox, fill_value: int) -> np.ndarray:
    """Crop `image` at `box`, synthesizing `fill_value` pixels for any part
    of `box` outside `image`'s bounds -- always returns an array of exactly
    `box`'s size, unlike crop_image (raises) or clip_box (returns a smaller
    box). The real pixels, where any exist, land at their correct position
    relative to the padding."""
    result = np.full((box.height, box.width), fill_value, dtype=image.dtype)
    visible = clip_box(box, image.shape[1], image.shape[0])
    if visible is None:
        return result
    src_px = image[visible.y_min : visible.y_max + 1, visible.x_min : visible.x_max + 1]
    dst_y, dst_x = visible.y_min - box.y_min, visible.x_min - box.x_min
    result[dst_y : dst_y + src_px.shape[0], dst_x : dst_x + src_px.shape[1]] = src_px
    return result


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


def write_padded_crop(image: np.ndarray, box: CropBox, output_path: Path, fill_value: int) -> None:
    """Like write_crop, but for a box that may legitimately extend past
    `image`'s bounds (see crop_with_padding) -- never raises for that
    reason, only for a genuine write failure."""
    crop = crop_with_padding(image, box, fill_value)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), crop):
        raise OSError(f"cv2.imwrite failed to write crop to {output_path}")
