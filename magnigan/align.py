"""Sub-pixel refinement of a reviewed (LR crop, HR image) pair (GAN-FR3, PRD R2).

The registration pipeline places crops to integer LR pixels with no sub-pixel
step, and manual anchors carry a few pixels of human error (PRD §4). Each pair
is refined here, conservatively:

1. reduce the HR to the LR grid with INTER_AREA (a box filter: LR pixel centre
   p corresponds to HR pixel centre s*p + (s-1)/2);
2. score the human-reviewed placement (identity) by NCC on a band-pass
   (``score_band_lr_px``) applied identically to LR and reduced HR -- it keeps
   specimen structure and drops both the finest detail the softer low-mag
   optics cannot hold and illumination gradients (decision D3);
3. run a translation ECC on the band-passed images from identity (plus an
   affine stage when ``motion = "affine"``). A stage's correction is kept
   **only if it raises the score by at least ``min_ncc_gain``** -- on the real
   specimens ECC wanders to false optima (decisions D2/D3,
   plan/GAN_plan/gan_progress.md), so an unhelpful correction must never
   replace the reviewed placement;
4. a correction beyond the scale/rotation/shift limits is *declined*, not
   obeyed: on these specimens a modest gain at a large shift is the broad NCC
   plateau the progress log describes (PROG:472), not evidence. The pair is
   then judged on its reviewed placement -- kept if that passes the structural
   floor (``min_ncc_after``), rejected with the limit as the reason if not. A
   pair whose final score is below the floor is rejected (``low_ncc``);
5. the chosen warp is lifted to HR coordinates and the **HR** is warped onto
   the LR grid. The LR is never resampled -- it stays the native capture the
   model will see at inference time. A validity mask marks the HR pixels the
   cubic kernel could not fill from inside the image.
"""
import math
from dataclasses import dataclass

import cv2
import numpy as np

from magnigan.config import AlignmentConfig

# Coarse-to-fine: ECC runs first on reduced copies while the LR's short side is at
# least twice this, so real 2560x1920 crops converge quickly.
ECC_PYRAMID_MIN_SIDE = 480
# Cubic interpolation at source position u reads floor(u)-1 .. floor(u)+2.
CUBIC_REACH_PX = 2
MASK_FULL = 0.999
IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
MOTIONS = {"translation": cv2.MOTION_TRANSLATION, "affine": cv2.MOTION_AFFINE}
STAGES_FOR = {"translation": ("translation",), "affine": ("translation", "affine")}


@dataclass(frozen=True)
class AlignmentResult:
    ok: bool
    reason: str | None
    refinement: str       # identity | translation | affine (which correction was applied)
    declined: str | None  # limit that made us decline a correction, if any
    dx_lr: float          # residual shift of the LR centre, LR pixels: reducedHR(p + d) ~= LR(p)
    dy_lr: float
    scale: float          # mean axis scale of the applied warp
    rotation_deg: float
    ncc_before: float     # band-pass NCC of the reviewed placement
    ncc_after: float      # band-pass NCC of the applied placement
    hr_aligned: np.ndarray    # uint8, HR shape
    valid_mask: np.ndarray    # uint8 {0,1}, HR shape

    def summary(self) -> dict:
        return {
            "ok": self.ok, "reason": self.reason, "refinement": self.refinement, "declined": self.declined,
            "dx_lr": round(float(self.dx_lr), 4), "dy_lr": round(float(self.dy_lr), 4),
            "scale": round(float(self.scale), 6), "rotation_deg": round(float(self.rotation_deg), 4),
            "ncc_before": round(float(self.ncc_before), 4), "ncc_after": round(float(self.ncc_after), 4),
        }


def _validate(lr: np.ndarray, hr: np.ndarray, scale: int) -> None:
    if lr.dtype != np.uint8 or hr.dtype != np.uint8:
        raise ValueError("lr and hr must be uint8 grayscale")
    if lr.ndim != 2 or hr.ndim != 2:
        raise ValueError("lr and hr must be 2-D grayscale")
    if scale < 2 or hr.shape != (lr.shape[0] * scale, lr.shape[1] * scale):
        raise ValueError(f"hr shape {hr.shape} is not exactly {scale} x lr shape {lr.shape}")


def _ncc(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    if mask is not None:
        keep = mask > 0
        if not keep.any():
            return 0.0
        a, b = a[keep], b[keep]
    a = a - a.mean()
    b = b - b.mean()
    denominator = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    return float((a * b).sum() / denominator) if denominator > 0 else 0.0


def _band(image: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    low, high = band
    blur = lambda sigma: cv2.GaussianBlur(image, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)  # noqa: E731
    return blur(low) - blur(high)


def _score(lr_band: np.ndarray, small_f: np.ndarray, warp: np.ndarray, band: tuple[float, float]) -> float:
    """Band-pass NCC of LR against the reduced HR resampled by `warp` (LR -> reduced-HR coords),
    over the pixels the warp could fill from inside the reduced HR."""
    size = (lr_band.shape[1], lr_band.shape[0])
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    warped = cv2.warpAffine(small_f, warp, size, flags=flags, borderMode=cv2.BORDER_REFLECT)
    coverage = cv2.warpAffine(np.ones_like(small_f), warp, size, flags=flags,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return _ncc(lr_band, _band(warped, band), coverage >= MASK_FULL)


def _ecc(lr_f: np.ndarray, small_f: np.ndarray, warp: np.ndarray, motion: int, cfg: AlignmentConfig) -> np.ndarray:
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, cfg.ecc_iterations, cfg.ecc_epsilon)
    # findTransformECC Gaussian-blurs float32 template/input arrays IN PLACE and refines the
    # warp in place (observed with OpenCV 5.0) -- always pass copies.
    _, refined = cv2.findTransformECC(lr_f.copy(), small_f.copy(), warp.copy(), motion, criteria, None,
                                      cfg.ecc_gauss_filter)
    return refined


def _estimate(lr_f: np.ndarray, target_f: np.ndarray, start: np.ndarray, motion: int,
              cfg: AlignmentConfig) -> np.ndarray:
    """Coarse-to-fine ECC from `start`; translation is halved/doubled between levels."""
    levels = [(lr_f, target_f)]
    while min(levels[-1][0].shape) >= 2 * ECC_PYRAMID_MIN_SIDE:
        a, b = levels[-1]
        levels.append((cv2.pyrDown(a), cv2.pyrDown(b)))
    warp = start.astype(np.float32).copy()
    warp[:, 2] = warp[:, 2] / (2 ** (len(levels) - 1))
    for depth, (level_lr, level_target) in enumerate(reversed(levels)):
        if depth:
            warp = warp.copy()
            warp[:, 2] = warp[:, 2] * 2.0
        warp = _ecc(level_lr, level_target, warp, motion, cfg)
    return warp


def _decompose(warp: np.ndarray, lr_shape: tuple[int, int]) -> tuple[float, float, float, float, float]:
    """(dx, dy at the LR centre, mean scale, max axis-scale deviation, rotation in degrees)."""
    a = warp[:, :2].astype(np.float64)
    t = warp[:, 2].astype(np.float64)
    centre = np.array([(lr_shape[1] - 1) / 2.0, (lr_shape[0] - 1) / 2.0])
    d = a @ centre + t - centre
    sx = float(np.hypot(a[0, 0], a[1, 0]))
    sy = float(np.hypot(a[0, 1], a[1, 1]))
    rotation = math.degrees(math.atan2(a[1, 0], a[0, 0]))
    return float(d[0]), float(d[1]), (sx + sy) / 2.0, max(abs(sx - 1.0), abs(sy - 1.0)), rotation


def _lift_to_hr(warp: np.ndarray, scale: int) -> np.ndarray:
    """W maps LR p to reduced-HR q. In HR pixel-centre coordinates P = s*p + (s-1)/2,
    Q = A P + s*t + (s-1)/2 * (I - A) [1, 1]^T."""
    a = warp[:, :2].astype(np.float64)
    t = warp[:, 2].astype(np.float64)
    half = (scale - 1) / 2.0
    translation = scale * t + half * ((np.eye(2) - a) @ np.ones(2))
    return np.hstack([a, translation[:, None]])


def _warp_hr(hr: np.ndarray, m_hr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    size = (hr.shape[1], hr.shape[0])
    flags = cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP
    aligned = cv2.warpAffine(hr, m_hr, size, flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    # Cubic at source u is clean only for 1 <= u <= W-3: warp exactly that region linearly;
    # coverage == 1 iff every source pixel the cubic kernel reads is inside the HR.
    support = np.zeros(hr.shape, np.float32)
    support[CUBIC_REACH_PX - 1:-CUBIC_REACH_PX, CUBIC_REACH_PX - 1:-CUBIC_REACH_PX] = 1.0
    coverage = cv2.warpAffine(support, m_hr, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return aligned, (coverage >= MASK_FULL).astype(np.uint8)


def _rejection(cfg: AlignmentConfig, dx: float, dy: float, scale_dev: float, rotation: float) -> str | None:
    if scale_dev > cfg.max_scale_dev:
        return "scale_out_of_range"
    if abs(rotation) > cfg.max_rotation_deg:
        return "rotation_out_of_range"
    if math.hypot(dx, dy) > cfg.max_shift_lr_px:
        return "residual_too_large"
    return None


def _out_of_limits(cfg: AlignmentConfig, warp: np.ndarray, lr_shape: tuple[int, int]) -> str | None:
    dx, dy, _, scale_dev, rotation = _decompose(warp, lr_shape)
    return _rejection(cfg, dx, dy, scale_dev, rotation)


def _best_warp(lr_f: np.ndarray, small_f: np.ndarray,
               cfg: AlignmentConfig) -> tuple[str, np.ndarray, float, float, str | None]:
    """(stage, warp, identity score, best score, declined limit). A stage wins only by
    min_ncc_gain AND within the limits; an out-of-limit stage is declined, so it can never
    discard an earlier in-limit stage (review M4)."""
    band = cfg.score_band_lr_px
    lr_band, target = _band(lr_f, band), _band(small_f, band)
    identity_score = _score(lr_band, small_f, IDENTITY, band)
    best = ("identity", IDENTITY, identity_score)
    declined = None
    for name in STAGES_FOR[cfg.motion]:
        try:
            candidate = _estimate(lr_band, target, best[1], MOTIONS[name], cfg)
        except cv2.error:
            continue
        score = _score(lr_band, small_f, candidate, band)
        if score < best[2] + cfg.min_ncc_gain:
            continue
        limit = _out_of_limits(cfg, candidate, lr_f.shape)
        if limit:
            declined = limit
            continue
        best = (name, candidate, score)
    return best[0], best[1], identity_score, best[2], declined


def refine_alignment(lr: np.ndarray, hr: np.ndarray, scale: int,
                     cfg: AlignmentConfig = AlignmentConfig()) -> AlignmentResult:
    """Refine one pair. Never raises on bad image content: returns ok=False with a
    reason. Raises ValueError only for inputs that are not a pair at all."""
    _validate(lr, hr, scale)
    lr_f = lr.astype(np.float32)
    small_f = cv2.resize(hr, (lr.shape[1], lr.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32)
    stage, warp, ncc_before, ncc_after, declined = _best_warp(lr_f, small_f, cfg)
    dx, dy, mean_scale, _, rotation = _decompose(warp, lr.shape)

    def result(ok: bool, reason: str | None, aligned: np.ndarray, mask: np.ndarray) -> AlignmentResult:
        return AlignmentResult(ok, reason, stage, declined, dx, dy, mean_scale, rotation,
                               ncc_before, ncc_after, aligned, mask)

    if ncc_after < cfg.min_ncc_after:
        return result(False, declined or "low_ncc", hr.copy(), np.zeros(hr.shape, np.uint8))
    if stage == "identity":
        return result(True, None, hr.copy(), np.ones(hr.shape, np.uint8))
    aligned, mask = _warp_hr(hr, _lift_to_hr(warp, scale))
    return result(True, None, aligned, mask)
