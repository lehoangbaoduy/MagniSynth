"""Classical baselines (GAN-FR30 methods 1-2): bicubic and Lanczos upscaling.

OpenCV's resize uses the pixel-centre convention (LR centre p <-> HR centre
s*p + (s-1)/2), the same one ``magnigan.align`` and INTER_AREA reduction use, so a
baseline output lines up with the bundle's HR without any shift.
"""
import cv2
import numpy as np

METHODS = {"bicubic": cv2.INTER_CUBIC, "lanczos": cv2.INTER_LANCZOS4}


def upscale_classical(image: np.ndarray, scale: int, method: str) -> np.ndarray:
    if method not in METHODS:
        raise ValueError(f"unknown baseline {method!r}; expected one of {sorted(METHODS)}")
    if image.dtype != np.uint8 or image.ndim != 2:
        raise ValueError("input must be a 2-D uint8 grayscale image")
    height, width = image.shape
    return cv2.resize(image, (width * scale, height * scale), interpolation=METHODS[method])
