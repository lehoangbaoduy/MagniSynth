"""Per-pair intensity mapping (GAN-FR5).

Different objectives see the same specimen with different exposure and
contrast. Mapping the HR's intensities onto the LR's statistics lets the model
learn structure rather than an exposure shift. The map is stored as
parameters (never baked into the HR file), so evaluation can report results
with and without it.
"""
from dataclasses import dataclass

import numpy as np

from magnigan.config import INTENSITY_METHODS

LEVELS = 256
MIN_STD = 1e-6


@dataclass(frozen=True)
class IntensityMap:
    method: str
    gain: float = 1.0
    offset: float = 0.0
    lut: tuple[int, ...] | None = None

    def to_dict(self) -> dict:
        return {"method": self.method, "gain": self.gain, "offset": self.offset,
                "lut": list(self.lut) if self.lut is not None else None}

    @classmethod
    def from_dict(cls, data: dict) -> "IntensityMap":
        lut = data.get("lut")
        return cls(method=data["method"], gain=float(data.get("gain", 1.0)),
                   offset=float(data.get("offset", 0.0)), lut=tuple(int(v) for v in lut) if lut else None)


def _values(image: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    values = image.ravel() if mask is None else image[mask > 0]
    if values.size == 0:
        raise ValueError("no valid pixels to fit an intensity map")
    return values.astype(np.float64)


def _histogram_lut(source: np.ndarray, reference: np.ndarray) -> tuple[int, ...]:
    """Monotonic CDF matching: each source level goes to the reference level at the same quantile."""
    src_cdf = np.cumsum(np.bincount(source.astype(np.int64), minlength=LEVELS)) / source.size
    ref_cdf = np.cumsum(np.bincount(reference.astype(np.int64), minlength=LEVELS)) / reference.size
    mapped = np.searchsorted(ref_cdf, src_cdf, side="left").clip(0, LEVELS - 1)
    return tuple(int(v) for v in np.maximum.accumulate(mapped))


def fit_intensity_map(source: np.ndarray, reference: np.ndarray, mask: np.ndarray | None = None,
                      reference_mask: np.ndarray | None = None, method: str = "meanstd") -> IntensityMap:
    """Fit a map taking `source` (the HR, reduced to the LR grid) onto `reference` (the LR)."""
    if method not in INTENSITY_METHODS:
        raise ValueError(f"unknown intensity method {method!r}; expected one of {INTENSITY_METHODS}")
    if method == "none":
        return IntensityMap("none")
    src = _values(source, mask)
    ref = _values(reference, reference_mask)
    if method == "histogram":
        return IntensityMap("histogram", lut=_histogram_lut(src, ref))
    gain = float(ref.std() / max(src.std(), MIN_STD))
    offset = float(ref.mean() - gain * src.mean())
    return IntensityMap("meanstd", gain=round(gain, 6), offset=round(offset, 4))


def apply_intensity_map(image: np.ndarray, imap: IntensityMap) -> np.ndarray:
    """Return a new uint8 image; the input is never modified."""
    if imap.method == "none":
        return image.copy()
    if imap.method == "histogram":
        return np.asarray(imap.lut, dtype=np.uint8)[image]
    mapped = image.astype(np.float32) * imap.gain + imap.offset
    return np.clip(np.rint(mapped), 0, 255).astype(np.uint8)
