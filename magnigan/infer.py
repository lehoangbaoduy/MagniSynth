"""Run a generator over a whole uint8 image, tile by tile (GAN-FR45, GAN-FR48).

Value-range contract: uint8 [0, 255] in and out; the network sees float32 [0, 1].
Uses the GPU when one is available, otherwise the CPU (GAN-NFR3). ``progress`` is
called after every tile; ``cancelled`` is polled before every tile, and a True raises
``GenerationCancelled`` -- the caller discards the partial result.
"""
from collections.abc import Callable

import numpy as np
import torch
from torch.nn import functional as F

from magnigan.tiling import TileConfig, tiled_apply

UINT8_MAX = 255.0


class GenerationCancelled(Exception):
    """The caller asked to stop; no output is produced."""


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _validate(image: np.ndarray) -> None:
    if image.dtype != np.uint8 or image.ndim != 2:
        raise ValueError("input must be a 2-D uint8 grayscale image")


def _patch_fn(net: torch.nn.Module, scale: int, device: torch.device) -> Callable[[np.ndarray], np.ndarray]:
    multiple = getattr(net, "unshuffle", 1)   # RRDBNet x2 needs even sides (pixel-unshuffle)

    def run(patch: np.ndarray) -> np.ndarray:
        h, w = patch.shape
        x = torch.from_numpy(np.ascontiguousarray(patch, dtype=np.float32) / UINT8_MAX)[None, None].to(device)
        pad_h, pad_w = (-h) % multiple, (-w) % multiple
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
        with torch.inference_mode():
            y = net(x)[0, 0, :h * scale, :w * scale]
        return y.float().cpu().numpy()

    return run


def upscale_image(image: np.ndarray, net: torch.nn.Module, scale: int, cfg: TileConfig = TileConfig(),
                  progress: Callable[[int, int], None] | None = None,
                  cancelled: Callable[[], bool] | None = None,
                  device: torch.device | None = None) -> np.ndarray:
    """Return a new uint8 image `scale` times larger; the input is never modified.
    Note: the network is moved to `device` (GPU when available) and set to eval mode."""
    _validate(image)
    if getattr(net, "scale", scale) != scale:
        raise ValueError(f"the network is x{net.scale}, but scale {scale} was requested")
    device = device or default_device()
    net = net.to(device).eval()
    out = tiled_apply(image.astype(np.float32), _patch_fn(net, scale, device), scale, cfg,
                      progress=progress, cancelled=cancelled, on_cancel=GenerationCancelled,
                      grid=getattr(net, "unshuffle", 1))
    np.clip(out, 0.0, 1.0, out=out)          # in place: no full-size temporaries (review M7)
    out *= UINT8_MAX
    np.rint(out, out=out)
    return out.astype(np.uint8)
