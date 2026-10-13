"""A cheap sanity score for a (low-mag crop, high-mag image) pair.

The score is the zero-mean correlation between the high-mag image,
blurred and reduced to the crop's size, and the crop itself. It cannot
prove two images are pixel-aligned, but a pair scoring near zero shows no
visible relationship between them, which is what a wrongly accepted crop
looks like. The blur stands in for the optical softness of the real
low-mag capture: on the project's real pairs correlation kept rising with
blur up to the widest value tried, so a plain downsample under-scores
genuine pairs.
"""
import cv2
import numpy as np

# Below LOW the pair shows essentially no relationship; between LOW and WEAK
# it is doubtful. Chosen from the project's real accepted pairs (median 0.75,
# the worst ~10% below 0.5), not from a calibrated study -- they are triage
# flags for a human, never accept/reject gates.
LOW_CORRELATION_BELOW = 0.3
WEAK_CORRELATION_BELOW = 0.5
DEFAULT_BLUR_SIGMA_LOW_PX = 4.0


def pair_correlation(
    low_crop: np.ndarray, high: np.ndarray, blur_sigma_low_px: float = DEFAULT_BLUR_SIGMA_LOW_PX,
) -> float:
    """Correlation in [-1, 1]; 0.0 when either image has no variation."""
    scale = high.shape[1] / low_crop.shape[1]
    source = high.astype(np.float32)
    if blur_sigma_low_px > 0:
        source = cv2.GaussianBlur(source, (0, 0), blur_sigma_low_px * scale)
    reduced = cv2.resize(source, (low_crop.shape[1], low_crop.shape[0]), interpolation=cv2.INTER_AREA)
    a = reduced - reduced.mean()
    b = low_crop.astype(np.float32) - low_crop.mean()
    denominator = float(np.sqrt(np.sum(a * a, dtype=np.float64) * np.sum(b * b, dtype=np.float64)))
    if denominator == 0.0:
        return 0.0
    return float(np.sum(a * b, dtype=np.float64) / denominator)


def classify_correlation(correlation: float | None) -> str:
    if correlation is None:
        return "unchecked"
    if correlation < LOW_CORRELATION_BELOW:
        return "low_correlation"
    if correlation < WEAK_CORRELATION_BELOW:
        return "weak_correlation"
    return "ok"
