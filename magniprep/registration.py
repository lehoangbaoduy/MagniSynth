"""Coarse-to-fine correspondence search and confidence scoring (spec
MAGNI-DOM-003).

Core algorithm (plan §5 step 4, translation-only / fixed-known-scale per
stakeholder decision — no rotation solving, no independent scale search):

1. Resize the high-mag image down to its native low-mag-equivalent size
   (`template_full`, using the same matlab_round formula geometry.py's
   compute_crop_box uses, so this module's notion of crop size and
   geometry's are always identical by construction).
2. Coarse localization: normalized cross-correlation of a downsampled
   `template_full` against a downsampled `low_img`, to cheaply narrow the
   search window (NFR3 — avoids brute-force full-resolution search).
3. Full-resolution refinement: correlation of the FULL, undecimated
   `template_full` (never decimated further) within that narrowed window —
   this is the fix for the failure mode where pre-decimating a template all
   the way down before any correlation destroys the texture detail that
   makes correlation discriminative on repetitive microscopy content.
4. Confidence = ratio between the best correlation peak and the next-best
   peak outside a suppression radius — not the raw peak score. A high raw
   peak with a nearly-as-high second peak (repetitive texture, several
   equally-plausible positions) must score LOW confidence.

   Critical implementation detail (found by review, see progress doc):
   confidence must be measured on a correlation surface with enough
   spatial extent to actually CONTAIN a genuinely different candidate
   position, with a suppression radius scaled to the template's own size
   — not on the narrow full-resolution refinement window. That window is
   only ~(2*search_margin)-ish pixels wider than the template in each
   dimension (by construction, since it exists purely to pinpoint the
   exact peak near an already-good coarse estimate), so for a large
   template it contains no room for a second position at all — any
   "second peak" found there is just the flank of the same peak, and the
   resulting ratio is enormous regardless of whether real ambiguity
   exists elsewhere in the image. Confidence is therefore computed from
   the coarse, whole-image correlation surface (or the full surface when
   the coarse stage isn't used — see _coarse_search_window, which in that
   case already spans the whole image), with the suppression radius set
   to a fraction of the template's size in that surface's own resolution.

Interfacing with geometry.py: an automatically-found position doesn't need
an "anchor point pair" the way the original manual-click MATLAB workflow
did — but geometry.compute_crop_box's tested formula still applies exactly
if the found template origin is treated as (anchor_x_low, anchor_y_low)
with (anchor_x_high, anchor_y_high) = (0, 0): the formula's
`x_min = round(anchor_low - anchor_high*scale)` then reduces to
`x_min = round(anchor_x_low) = anchor_x_low` — i.e. exactly the found
position. See crop_box_from_registration().

Sub-pixel refinement (originally planned as an internal-only step feeding a
still-integer final output, per plan §12 decision #21) is NOT implemented
in this pass — register() returns cv2.matchTemplate's integer-pixel peak
directly. This is a deliberate, disclosed scope simplification (see
progress doc), not a silent gap: since the final crop box is always rounded
to whole pixels regardless, sub-pixel refinement would only matter for
choosing between two adjacent integer candidates near a boundary, not for
correctness of the core mechanism.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from magniprep.geometry import CropBox, compute_crop_box, matlab_round
from magniprep.pyramid import build_pyramid

CONFIDENCE_EPSILON = 1e-3
_MIN_COARSE_TEMPLATE_SIDE = 8


@dataclass(frozen=True)
class RegistrationConfig:
    coarse_downscale: int = 4
    search_margin: int = 16
    # Fraction of the (coarse-resolution, or full-resolution when the
    # coarse stage isn't used) template's own size used as the suppression
    # radius around the best peak when looking for a second-best candidate.
    # Must scale with template size, not be a fixed pixel count — a fixed
    # radius is trivially smaller than a large template's own footprint,
    # so it can never contain a genuinely different candidate position
    # (see registration() module docstring).
    confidence_suppression_fraction: float = 0.5


@dataclass(frozen=True)
class RegistrationResult:
    x_min: int
    y_min: int
    confidence: float
    peak_best: float
    peak_second: float
    peak_at_final: float
    method: str


def register(
    low_img: np.ndarray,
    high_img: np.ndarray,
    scale: float,
    config: RegistrationConfig = RegistrationConfig(),
) -> RegistrationResult:
    """Locate where a scale-resized copy of `high_img` best matches within
    `low_img`. Raises ValueError if `scale` doesn't produce a usable crop
    size, or if that crop size exceeds `low_img`'s dimensions (the caller's
    responsibility to route to a distinct 'no plausible match' handling
    path — this function's job is a single correctness-focused search, not
    batch-run error policy)."""
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}")

    low_h, low_w = low_img.shape[:2]
    high_h, high_w = high_img.shape[:2]
    crop_w = matlab_round(high_w * scale)
    crop_h = matlab_round(high_h * scale)
    if crop_w < 1 or crop_h < 1:
        raise ValueError(f"scale={scale} produces a degenerate template size ({crop_w}x{crop_h})")
    if crop_w > low_w or crop_h > low_h:
        raise ValueError(
            f"Template size ({crop_w}x{crop_h}) at scale={scale} exceeds "
            f"search image size ({low_w}x{low_h})"
        )

    template_full = cv2.resize(high_img, (crop_w, crop_h), interpolation=cv2.INTER_AREA)

    coarse = _run_coarse_search(low_img, template_full, config)
    if coarse is not None:
        approx_x, approx_y, confidence_surface, conf_template_h, conf_template_w = coarse
        search_img, offset_x, offset_y = _narrow_window(low_img, template_full, approx_x, approx_y, config)
        method = "pyramid_ncc"
    else:
        search_img, offset_x, offset_y = low_img, 0, 0
        confidence_surface = None
        conf_template_h, conf_template_w = crop_h, crop_w
        method = "brute_force_ncc"

    res_full = cv2.matchTemplate(search_img, template_full, cv2.TM_CCOEFF_NORMED)
    _, peak_at_final, _, max_loc = cv2.minMaxLoc(res_full)
    local_x, local_y = max_loc
    x_min, y_min = offset_x + local_x, offset_y + local_y

    if confidence_surface is None:
        confidence_surface = res_full  # already whole-image in this branch

    surface_h, surface_w = confidence_surface.shape[:2]
    radius_from_template = round(config.confidence_suppression_fraction * max(conf_template_h, conf_template_w))
    # Found by code review: at scale=0.5 (the most common adjacent-pair
    # ratio, per the plan) on production-sized images, the template covers
    # roughly half of each dimension of the coarse search image, so
    # radius_from_template alone can be as large as (or larger than) the
    # confidence surface itself — the suppression box then swallows the
    # WHOLE surface, _peak_and_second_peak falls back to peak_second=-1.0
    # ("no meaningful second place"), and confidence balloons regardless of
    # whether peak_best reflects a real match. Reproduced on two completely
    # unrelated noise images at scale=0.95: confidence=11.47 despite
    # peak_best=0.011 (near-zero real correlation). Capping the radius to a
    # bounded fraction of the surface's own (smaller) dimension guarantees
    # a genuine second-candidate region is always evaluated when the
    # surface is large enough to contain one.
    radius_cap = max(1, min(surface_h, surface_w) // 4)
    radius = max(1, min(radius_from_template, radius_cap))
    peak_best_conf, peak_second_conf = _peak_and_second_peak(confidence_surface, radius)
    confidence = peak_best_conf / max(peak_second_conf, CONFIDENCE_EPSILON)

    # peak_best/peak_second/confidence are reported together and must come
    # from the SAME surface (peak_best_conf >= peak_second_conf always
    # holds by construction of _peak_and_second_peak) — mixing the
    # full-resolution refinement window's peak_at_final here with the
    # coarse surface's peak_second_conf previously let peak_second exceed
    # peak_best on real (non-synthetic, lower-correlation) images, an
    # internally inconsistent result even though the confidence ratio
    # itself was still computed correctly. x_min/y_min are still always
    # the full-resolution position regardless of which surface confidence
    # was scored on. peak_at_final (full-resolution NCC AT the returned
    # position, on an absolute 0..1 scale unlike peak_best which may come
    # from a downsampled coarse surface) is exposed separately rather than
    # silently discarded, since a real-data cross-check (see progress doc,
    # honeybee sweep) found the confidence RATIO alone can be misleading —
    # the highest-ratio result in that sweep was a confirmed misregistration
    # with low absolute correlation. An absolute-floor gate (plan §6
    # no_plausible_match status) is not yet implemented; this field is
    # what it would need.
    return RegistrationResult(
        x_min=x_min,
        y_min=y_min,
        confidence=confidence,
        peak_best=peak_best_conf,
        peak_second=peak_second_conf,
        peak_at_final=float(peak_at_final),
        method=method,
    )


def crop_box_from_registration(result: RegistrationResult, high_w: int, high_h: int, scale: float) -> CropBox:
    """Bridge a RegistrationResult into geometry.py's tested crop-box
    formula (see module docstring for why anchor_high=(0,0) is exact, not
    an approximation)."""
    return compute_crop_box(
        scale=scale,
        anchor_x_low=result.x_min,
        anchor_y_low=result.y_min,
        anchor_x_high=0,
        anchor_y_high=0,
        high_w=high_w,
        high_h=high_h,
    )


def _run_coarse_search(
    low_img: np.ndarray, template_full: np.ndarray, config: RegistrationConfig
) -> tuple[int, int, np.ndarray, int, int] | None:
    """Returns (approx_x, approx_y, res_coarse, coarse_template_h,
    coarse_template_w) at full-resolution-equivalent approx position, or
    None when the template is too small relative to coarse_downscale for
    coarse search to be meaningful. res_coarse spans the WHOLE image (at
    coarse resolution) — this is what makes it usable for confidence
    scoring, unlike the narrow full-resolution refinement window."""
    crop_h, crop_w = template_full.shape[:2]

    # Use the SAME rounding rule (build_pyramid's) for both the low/parent
    # image and the template, so the two "coarse" images are actually
    # resized to matched effective pixel density — see module docstring.
    # A previous hand-rolled version used round() for the low image but
    # floor-division for the template, a real (if usually small)
    # inconsistency found by code review.
    coarse_template_w = round(crop_w / config.coarse_downscale)
    coarse_template_h = round(crop_h / config.coarse_downscale)
    can_use_coarse = (
        config.coarse_downscale > 1
        and coarse_template_w >= _MIN_COARSE_TEMPLATE_SIDE
        and coarse_template_h >= _MIN_COARSE_TEMPLATE_SIDE
    )
    if not can_use_coarse:
        return None

    low_coarse = build_pyramid(low_img, num_levels=2, downscale_factor=config.coarse_downscale)[1]
    template_coarse = build_pyramid(template_full, num_levels=2, downscale_factor=config.coarse_downscale)[1]
    res_coarse = cv2.matchTemplate(low_coarse, template_coarse, cv2.TM_CCOEFF_NORMED)
    _, _, _, max_loc_coarse = cv2.minMaxLoc(res_coarse)
    approx_x = max_loc_coarse[0] * config.coarse_downscale
    approx_y = max_loc_coarse[1] * config.coarse_downscale
    return approx_x, approx_y, res_coarse, coarse_template_h, coarse_template_w


def _narrow_window(
    low_img: np.ndarray, template_full: np.ndarray, approx_x: int, approx_y: int, config: RegistrationConfig
) -> tuple[np.ndarray, int, int]:
    """Build a small full-resolution search window around a coarse
    position estimate, for precise (pixel-exact) localization only — never
    used for confidence scoring (see _run_coarse_search)."""
    low_h, low_w = low_img.shape[:2]
    crop_h, crop_w = template_full.shape[:2]

    margin = config.search_margin + config.coarse_downscale
    x0 = max(0, approx_x - margin)
    y0 = max(0, approx_y - margin)
    x1 = min(low_w, approx_x + crop_w + margin)
    y1 = min(low_h, approx_y + crop_h + margin)
    window = low_img[y0:y1, x0:x1]

    if window.shape[0] < crop_h or window.shape[1] < crop_w:
        return low_img, 0, 0
    return window, x0, y0


def _peak_and_second_peak(surface: np.ndarray, radius: int) -> tuple[float, float]:
    """Find the surface's own best value and the best value outside a
    (2*radius+1)-side square suppression region centered on that peak.
    Returns second=-1.0 (the minimum possible TM_CCOEFF_NORMED value) if
    the entire surface falls within the suppression region — i.e. there is
    no meaningful 'second place' to compare against, which is itself a
    maximally-confident situation, not an error."""
    _, peak_best, _, max_loc = cv2.minMaxLoc(surface)
    x, y = max_loc
    h, w = surface.shape[:2]
    y0, y1 = max(0, y - radius), min(h, y + radius + 1)
    x0, x1 = max(0, x - radius), min(w, x + radius + 1)
    mask = np.ones_like(surface, dtype=bool)
    mask[y0:y1, x0:x1] = False
    peak_second = float(surface[mask].max()) if mask.any() else -1.0
    return float(peak_best), peak_second
