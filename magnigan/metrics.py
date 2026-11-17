"""Image-quality metrics for generated vs real high-mag images (GAN-FR31).

* PSNR and SSIM are computed after searching a small integer shift (default +-2 px):
  the bundle's HR is aligned to sub-pixel accuracy at best, and a metric that punishes
  a 1-px residual misalignment would rank a blurry output above a sharp, correct one.
* Only pixels in the HR's validity mask count (``magnigan.align`` marks the rest).
* LPIPS (perceptual distance, lower is better) is optional: its backbone downloads on
  first use, so it is computed only when asked for.
Inputs are uint8 [0, 255] of identical shape.
"""
from collections.abc import Callable

import numpy as np
from skimage.metrics import structural_similarity

PSNR_CAP = 100.0          # identical images: report this instead of infinity
DEFAULT_MAX_SHIFT = 2
DATA_RANGE = 255.0
SSIM_MAX_WINDOW = 7
_LPIPS_NET = None


def _validate(out: np.ndarray, ref: np.ndarray, mask: np.ndarray | None) -> None:
    if out.dtype != np.uint8 or ref.dtype != np.uint8:
        raise ValueError("metrics need uint8 images")
    if out.shape != ref.shape or out.ndim != 2:
        raise ValueError(f"metrics need two 2-D images of one shape, got {out.shape} and {ref.shape}")
    if mask is not None and mask.shape != ref.shape:
        raise ValueError("mask shape differs from the image shape")


def psnr(out: np.ndarray, ref: np.ndarray, mask: np.ndarray | None = None) -> float:
    diff = out.astype(np.float64) - ref.astype(np.float64)
    if mask is not None:
        diff = diff[mask > 0]
    if diff.size == 0:
        raise ValueError("no valid pixels to score")
    mse = float(np.mean(diff * diff))
    return PSNR_CAP if mse == 0 else min(PSNR_CAP, 10.0 * np.log10(DATA_RANGE ** 2 / mse))


def ssim(out: np.ndarray, ref: np.ndarray, mask: np.ndarray | None = None) -> float:
    window = min(SSIM_MAX_WINDOW, min(out.shape) // 2 * 2 - 1)
    _, ssim_map = structural_similarity(out, ref, data_range=DATA_RANGE, full=True, win_size=window)
    return float(ssim_map[mask > 0].mean() if mask is not None else ssim_map.mean())


def shift_tolerant(out: np.ndarray, ref: np.ndarray, mask: np.ndarray | None, max_shift: int,
                   score: Callable[[np.ndarray, np.ndarray, np.ndarray | None], float]
                   ) -> tuple[float, tuple[int, int]]:
    """Best `score` over integer shifts d = (dx, dy), |d| <= max_shift, comparing out(p + d)
    with ref(p) on the interior both share. Returns (score, d)."""
    h, w = ref.shape
    m = max_shift
    ref_c = ref[m:h - m, m:w - m]
    mask_c = mask[m:h - m, m:w - m] if mask is not None else None
    best = (-np.inf, (0, 0))
    for dy in range(-m, m + 1):
        for dx in range(-m, m + 1):
            value = score(out[m + dy:h - m + dy, m + dx:w - m + dx], ref_c, mask_c)
            best = max(best, (value, (dx, dy)), key=lambda item: item[0])
    return best


def _lpips(out: np.ndarray, ref: np.ndarray) -> float:
    global _LPIPS_NET
    import lpips
    import torch
    if _LPIPS_NET is None:
        _LPIPS_NET = lpips.LPIPS(net="alex", verbose=False).eval()
    to = lambda a: torch.from_numpy(a.astype(np.float32) / 127.5 - 1.0)[None, None].repeat(1, 3, 1, 1)  # noqa: E731
    with torch.inference_mode():
        return float(_LPIPS_NET(to(out), to(ref)).item())


def pair_metrics(out: np.ndarray, ref: np.ndarray, mask: np.ndarray | None = None,
                 max_shift: int = DEFAULT_MAX_SHIFT, with_lpips: bool = False) -> dict:
    """PSNR/SSIM at the best shift (and LPIPS at that shift, if asked)."""
    _validate(out, ref, mask)
    best_psnr, (dx, dy) = shift_tolerant(out, ref, mask, max_shift, psnr)
    h, w = ref.shape
    m = max_shift
    out_c, ref_c = out[m + dy:h - m + dy, m + dx:w - m + dx], ref[m:h - m, m:w - m]
    mask_c = mask[m:h - m, m:w - m] if mask is not None else None
    return {
        "psnr": round(best_psnr, 4), "ssim": round(ssim(out_c, ref_c, mask_c), 6), "shift": [dx, dy],
        "lpips": round(_lpips(out_c, ref_c), 6) if with_lpips else None,
    }
