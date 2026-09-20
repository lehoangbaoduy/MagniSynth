"""Grayscale image loading (spec MAGNI-DOM-003).

Not in the plan's original §8 module list — added because Unit C needs to
load real pixel data (discovery.py deliberately only ever handles paths and
metadata, never pixels). Logged as an implementation-time addition in the
progress doc.

All sample images inspected during planning are 8-bit single-channel
(grayscale) captures. Per plan §4/§6, 16-bit or multi-channel input is out
of scope unless encountered, and must be flagged and fail loudly rather
than silently downcast/converted — a silent conversion would silently
change registration accuracy. cv2.IMREAD_GRAYSCALE does exactly the
forbidden thing (transparently truncates 16-bit to 8-bit and flattens
multi-channel input), so this loader reads with IMREAD_UNCHANGED first and
validates the source dtype/shape before accepting it.
"""
from pathlib import Path

import cv2
import numpy as np


def load_grayscale(path: Path) -> np.ndarray:
    """Load an image as a 2D uint8 grayscale array. Raises FileNotFoundError
    if the path doesn't exist, ValueError if the file exists but cannot be
    decoded as an image (corrupt/unsupported content), or ValueError if the
    decoded image isn't already 8-bit single-channel (see module docstring
    for why this isn't silently converted) — never returns None or a
    wrong-shaped/wrong-dtype array."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not decode image file (corrupt or unsupported format): {path}")
    if img.dtype != np.uint8:
        raise ValueError(
            f"Unexpected bit depth for {path}: dtype={img.dtype} (expected uint8/8-bit). "
            "Refusing to silently downcast, since that would silently change registration accuracy."
        )
    if img.ndim != 2:
        raise ValueError(
            f"Unexpected channel count for {path}: shape={img.shape} (expected a single-channel "
            "2D image). Refusing to silently convert/flatten, since that would silently change "
            "registration accuracy."
        )
    return img
