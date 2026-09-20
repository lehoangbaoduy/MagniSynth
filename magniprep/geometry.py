"""MATLAB-parity coordinate math (spec MAGNI-DOM-001).

Coordinate convention: every function here is 0-based (matching numpy array
indices), not MATLAB's 1-based pixel coordinates. ``CropBox.x_max``/``y_max``
are the last INCLUDED pixel (an inclusive box, mirroring MATLAB's inclusive
``x_min:x_max`` range) — converting that to a numpy slice
(``img[y_min:y_max+1, x_min:x_max+1]``) is the cropper's responsibility
(Unit E), not this module's.

Why 0-based inputs still reproduce MATLAB's formula exactly: MATLAB's
``x_min = round(x20 - x40*scale)`` is a pure coordinate *difference*, which
is invariant under a shared shift of origin. As long as both anchor points
are expressed in the same (0-based) coordinate system, the formula produces
the correct 0-based x_min directly — no origin-shift correction needed.
"""
import math
from dataclasses import dataclass


def matlab_round(x: float) -> int:
    """Round half away from zero, matching MATLAB's round() (not Python's
    builtin round(), which is banker's rounding: round(2.5) == 2 in Python
    but MATLAB's round(2.5) == 3).

    Deliberately does NOT use the naive floor(x + 0.5)/ceil(x - 0.5) idiom:
    that pre-adds 0.5 in IEEE double arithmetic, which misrounds doubles
    that sit just below a half-integer boundary (e.g. matlab_round(x) for
    x = 0.49999999999999994, the double strictly less than 0.5, wrongly
    returns 1 under floor(x+0.5) because x+0.5 itself rounds to exactly
    1.0). Comparing the fractional part against 0.5 directly, without ever
    adding 0.5 to x, avoids that precision loss.
    """
    if x >= 0:
        floor_x = math.floor(x)
        return int(floor_x + 1) if (x - floor_x) >= 0.5 else int(floor_x)
    ceil_x = math.ceil(x)
    return int(ceil_x - 1) if (ceil_x - x) >= 0.5 else int(ceil_x)


@dataclass(frozen=True)
class CropBox:
    """An inclusive-both-ends pixel box in 0-based coordinates."""

    x_min: int
    y_min: int
    x_max: int
    y_max: int

    @property
    def width(self) -> int:
        return self.x_max - self.x_min + 1

    @property
    def height(self) -> int:
        return self.y_max - self.y_min + 1


@dataclass(frozen=True)
class BoundaryCheckResult:
    in_bounds: bool
    image_width: int
    image_height: int


def compute_crop_box(
    scale: float,
    anchor_x_low: float,
    anchor_y_low: float,
    anchor_x_high: float,
    anchor_y_high: float,
    high_w: int,
    high_h: int,
) -> CropBox:
    """Compute the low-magnification crop box for a high-magnification image,
    given one anchor point correspondence and the low/high magnification
    ratio. Direct generalization of crop_images_from_point_v3's formula
    (hardcoded there to scale=20/40) to an arbitrary scale.
    """
    crop_w = matlab_round(high_w * scale)
    crop_h = matlab_round(high_h * scale)
    x_min = matlab_round(anchor_x_low - anchor_x_high * scale)
    y_min = matlab_round(anchor_y_low - anchor_y_high * scale)
    x_max = x_min + crop_w - 1
    y_max = y_min + crop_h - 1
    return CropBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max)


def check_bounds(box: CropBox, image_width: int, image_height: int) -> BoundaryCheckResult:
    """A box is in bounds iff it has positive size and lies fully within
    [0, image_width) x [0, image_height) (0-based, half-open image extent)."""
    in_bounds = (
        box.x_min >= 0
        and box.y_min >= 0
        and box.x_max >= box.x_min
        and box.y_max >= box.y_min
        and box.x_max < image_width
        and box.y_max < image_height
    )
    return BoundaryCheckResult(in_bounds=in_bounds, image_width=image_width, image_height=image_height)


def clip_box(box: CropBox, image_width: int, image_height: int) -> CropBox | None:
    """The part of `box` inside [0, image_width) x [0, image_height), or None
    when nothing overlaps."""
    x_min, y_min = max(box.x_min, 0), max(box.y_min, 0)
    x_max, y_max = min(box.x_max, image_width - 1), min(box.y_max, image_height - 1)
    if x_max < x_min or y_max < y_min:
        return None
    return CropBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max)
