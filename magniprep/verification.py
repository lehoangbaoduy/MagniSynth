"""Independent checks on a registration result (Unit K, plan §13).

Two checks, both motivated by real-data experiments on 80 adjacent pairs
(see the progress doc's handoff-review section):

1. Out-of-frame detection. Template matching can only return positions
   where the whole tile fits inside the low-mag frame, so a high-mag tile
   that actually extends past the frame gets clamped to the nearest edge --
   a crop hundreds of pixels away from the true region. When a match is
   clamped, each half of the tile is matched separately; the half that
   stays in frame reveals where the whole tile really sits, and if that is
   beyond the clamp by more than a threshold the tile is out of frame.

2. SIFT cross-check. An independent feature-based similarity fit, compared
   with the template-matching position. It is NOT a fallback matcher: on
   real data only ~12% of pairs yield a geometrically sane fit (these
   images are smooth and low-texture) and RANSAC returns garbage on the
   rest, so a fit only counts after passing sanity gates (enough inliers,
   scale within a few % of nominal, rotation ~0, non-degenerate). Where it
   does count, agreement is evidence a pair is right and disagreement is a
   flag for a human.

Both are pure functions of their inputs (SIFT's RANSAC is explicitly
seeded) so reprocessing an unchanged pair stays idempotent.
"""
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from magniprep.geometry import matlab_round

SiftAgreement = Literal["agree", "disagree", "unavailable"]

_SIFT_WORK_SCALE = 0.5  # SIFT runs at half resolution: ~0.3 s per pair, same conclusions as full-res in testing
_SIFT_MIN_SIDE = 32
_RANSAC_REPROJ_THRESHOLD_PX = 4.0
_RANSAC_MAX_ITERS = 5000
_RANSAC_SEED = 0
_LOWE_RATIO = 0.75


@dataclass(frozen=True)
class VerificationConfig:
    # Out-of-frame: a match counts as "clamped" when it sits within this
    # many pixels of the largest/smallest position a whole tile may take.
    clamp_tolerance_px: int = 3
    # The in-frame half must imply a tile origin at least this far beyond
    # the clamp. Real out-of-frame pairs measured 259-664 px; a genuinely
    # flush tile measured ~9 px.
    min_overhang_px: int = 150
    # ...with an absolute half-tile correlation of at least this (real
    # positives: 0.66-0.83)...
    min_half_peak: float = 0.5
    # ...that is competitive with the full-tile peak (half >= full - margin).
    half_peak_margin: float = 0.15
    # SIFT sanity gates. Real sane fits had 8-35 inliers, scale 0.986-1.009
    # of nominal and |rotation| < 0.5 deg.
    sift_min_inliers: int = 8
    sift_scale_tolerance: float = 0.05
    sift_max_rotation_deg: float = 1.0
    # Agreement threshold between the SIFT position and the NCC position.
    sift_agreement_px: float = 25.0


@dataclass(frozen=True)
class OutOfFrameResult:
    is_out_of_frame: bool
    # Signed pixels the tile extends past the frame per axis (positive =
    # right/bottom, negative = left/top); 0 for an axis that is not flagged.
    overhang_x: int
    overhang_y: int


@dataclass(frozen=True)
class SiftCheck:
    agreement: SiftAgreement
    dx: float | None  # SIFT position minus NCC position, in low-mag pixels
    dy: float | None
    inliers: int | None
    scale_ratio: float | None  # fitted scale relative to nominal (1.0 = nominal ratio exactly right)


def _clamp_side(pos: int, max_pos: int, tolerance: int) -> Literal["low", "high"] | None:
    """Which end of the valid range [0, max_pos] `pos` is pinned to, if any.
    An axis with no room for the tile to move (max_pos within tolerance of
    0) is never treated as clamped."""
    if max_pos <= 2 * tolerance:
        return None
    if pos >= max_pos - tolerance:
        return "high"
    if pos <= tolerance:
        return "low"
    return None


def _best_position(low_img: np.ndarray, template: np.ndarray) -> tuple[int, int, float]:
    result = cv2.matchTemplate(low_img, template, cv2.TM_CCOEFF_NORMED)
    _, peak, _, (x, y) = cv2.minMaxLoc(result)
    return int(x), int(y), float(peak)


def _axis_overhang(
    match_pos: int, peak: float, half_offset: int, search_max: int, max_pos: int,
    side: Literal["low", "high"], full_peak: float | None, config: VerificationConfig,
) -> int:
    """Overhang (signed px) on one axis implied by the match of an in-frame
    part of the tile (`match_pos`, `peak`), or 0 when the evidence doesn't
    meet the configured criteria. `search_max` is the largest position the
    matched part could take inside the frame along this axis."""
    # A part matched at the very edge of its own search range is itself
    # clamped: that says nothing about where the tile really sits.
    if side == "high" and match_pos >= search_max - config.clamp_tolerance_px:
        return 0
    if side == "low" and match_pos <= config.clamp_tolerance_px:
        return 0
    origin = match_pos - half_offset
    overhang = origin - max_pos if side == "high" else origin
    beyond = overhang if side == "high" else -overhang
    if beyond < config.min_overhang_px:
        return 0
    if peak < config.min_half_peak:
        return 0
    if full_peak is not None and peak < full_peak - config.half_peak_margin:
        return 0
    return int(overhang)


def detect_out_of_frame(
    low_img: np.ndarray, high_img: np.ndarray, scale: float, x_min: int, y_min: int,
    full_peak: float | None, config: VerificationConfig = VerificationConfig(),
) -> OutOfFrameResult:
    """See module docstring. `x_min`/`y_min` is the full-tile match
    position; `full_peak` its correlation at that position (None when
    unknown, e.g. a chained pair -- the competitiveness check is then
    skipped and only the absolute half-tile criteria apply). Matching only
    runs when the position is pinned to a frame edge. When both axes are
    pinned (a corner) the in-frame quadrant is matched, since either half
    would itself be partly out of frame."""
    low_h, low_w = low_img.shape[:2]
    high_h, high_w = high_img.shape[:2]
    crop_w = matlab_round(high_w * scale)
    crop_h = matlab_round(high_h * scale)
    max_x = low_w - crop_w
    max_y = low_h - crop_h
    x_side = _clamp_side(x_min, max_x, config.clamp_tolerance_px)
    y_side = _clamp_side(y_min, max_y, config.clamp_tolerance_px)
    if x_side is None and y_side is None:
        return OutOfFrameResult(False, 0, 0)

    template = cv2.resize(high_img, (crop_w, crop_h), interpolation=cv2.INTER_AREA)
    half_w, half_h = crop_w // 2, crop_h // 2
    # The in-frame part of the tile on each pinned axis: the half nearest the
    # frame (left half when pinned right, right half when pinned left, ...).
    x_start, x_stop = {"high": (0, half_w), "low": (half_w, crop_w), None: (0, crop_w)}[x_side]
    y_start, y_stop = {"high": (0, half_h), "low": (half_h, crop_h), None: (0, crop_h)}[y_side]
    part = template[y_start:y_stop, x_start:x_stop]
    x, y, peak = _best_position(low_img, part)

    overhang_x = overhang_y = 0
    if x_side is not None:
        overhang_x = _axis_overhang(x, peak, x_start, low_w - part.shape[1], max_x, x_side, full_peak, config)
    if y_side is not None:
        overhang_y = _axis_overhang(y, peak, y_start, low_h - part.shape[0], max_y, y_side, full_peak, config)
    return OutOfFrameResult(overhang_x != 0 or overhang_y != 0, overhang_x, overhang_y)


_UNAVAILABLE = SiftCheck(agreement="unavailable", dx=None, dy=None, inliers=None, scale_ratio=None)


def sift_cross_check(
    low_img: np.ndarray, high_img: np.ndarray, scale: float, x_min: int, y_min: int,
    config: VerificationConfig = VerificationConfig(),
) -> SiftCheck:
    """Fits a similarity transform between `low_img` and the tile at matched
    physical scale using SIFT + RANSAC and compares the fitted tile origin
    with the NCC position (`x_min`, `y_min`). Returns "unavailable" -- never
    raises, never guesses -- when no geometrically sane fit exists."""
    low = cv2.resize(low_img, None, fx=_SIFT_WORK_SCALE, fy=_SIFT_WORK_SCALE, interpolation=cv2.INTER_AREA)
    tile_scale = scale * _SIFT_WORK_SCALE
    tile = cv2.resize(high_img, None, fx=tile_scale, fy=tile_scale, interpolation=cv2.INTER_AREA)
    if min(low.shape[:2]) < _SIFT_MIN_SIDE or min(tile.shape[:2]) < _SIFT_MIN_SIDE:
        return _UNAVAILABLE

    # Default SIFT finds almost no keypoints on these smooth, low-contrast
    # images: the lowered contrast threshold plus CLAHE is what makes it usable.
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    low, tile = clahe.apply(low), clahe.apply(tile)
    sift = cv2.SIFT_create(nfeatures=8000, contrastThreshold=0.005)
    low_kp, low_desc = sift.detectAndCompute(low, None)
    tile_kp, tile_desc = sift.detectAndCompute(tile, None)
    if low_desc is None or tile_desc is None or len(low_kp) < 2 or len(tile_kp) < 2:
        return _UNAVAILABLE

    knn = cv2.BFMatcher().knnMatch(tile_desc, low_desc, k=2)
    good = [pair[0] for pair in knn if len(pair) == 2 and pair[0].distance < _LOWE_RATIO * pair[1].distance]
    if len(good) < config.sift_min_inliers:
        return _UNAVAILABLE

    src = np.float32([tile_kp[m.queryIdx].pt for m in good])
    dst = np.float32([low_kp[m.trainIdx].pt for m in good])
    cv2.setRNGSeed(_RANSAC_SEED)  # RANSAC must be a pure function of its inputs (idempotent reprocess)
    matrix, inlier_mask = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=_RANSAC_REPROJ_THRESHOLD_PX,
        maxIters=_RANSAC_MAX_ITERS,
    )
    if matrix is None or inlier_mask is None:
        return _UNAVAILABLE

    inliers = int(inlier_mask.sum())
    fitted_scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))
    rotation_deg = float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0])))
    sane = (
        inliers >= config.sift_min_inliers
        and abs(fitted_scale - 1.0) <= config.sift_scale_tolerance
        and abs(rotation_deg) <= config.sift_max_rotation_deg
    )
    if not sane:
        return _UNAVAILABLE

    origin_x, origin_y = (matrix @ np.array([0.0, 0.0, 1.0])) / _SIFT_WORK_SCALE
    dx, dy = float(origin_x - x_min), float(origin_y - y_min)
    agreement: SiftAgreement = "agree" if np.hypot(dx, dy) <= config.sift_agreement_px else "disagree"
    return SiftCheck(
        agreement=agreement, dx=round(dx, 1), dy=round(dy, 1),
        inliers=inliers, scale_ratio=round(fitted_scale, 4),
    )
