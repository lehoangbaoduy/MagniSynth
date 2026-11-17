"""Tiled processing with context padding and cosine-blended overlaps (GAN-FR48).

A full 5x field is 5120x3840; a GAN on it in one piece would need tens of GB. The image
is cut into tiles, each sent to the model with ``context`` extra pixels on every side
(so the model sees the same neighbourhood it would see in the whole image), the context
is cropped off the result, and neighbouring results are blended with complementary
cosine ramps that sum to exactly one -- so there are no seams. The model's working
memory depends only on the tile size; the result itself is one float32 array of the
output size (~315 MB for a 10240x7680 output). Crop origins snap to the model's
input grid (``grid``: 2 for the pixel-unshuffling x2 RRDBNet), so every tile is
processed on the same grid phase as the whole image (review M1). Pure NumPy: the
model is passed in as a function, so this module needs no PyTorch.
"""
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

DEFAULT_TILE = 192
DEFAULT_OVERLAP = 24
DEFAULT_CONTEXT = 16


@dataclass(frozen=True)
class TileConfig:
    tile: int = DEFAULT_TILE        # LR pixels per tile side (core)
    overlap: int = DEFAULT_OVERLAP  # LR pixels shared by neighbouring cores (blended)
    context: int = DEFAULT_CONTEXT  # extra LR pixels fed to the model on each side, then cropped

    def __post_init__(self) -> None:
        # a middle tile holds two blend zones; above tile/3 they could meet (review M2)
        if self.tile < 1 or self.overlap < 0 or 3 * self.overlap > self.tile:
            raise ValueError("need tile >= 1 and 0 <= overlap <= tile / 3")
        if self.context < 0:
            raise ValueError("context must be >= 0")


def tile_starts(length: int, tile: int, overlap: int) -> list[int]:
    """Evenly spaced core starts along one axis: the first at 0, the last flush with the
    end, and every neighbour overlap at least `overlap` (a flush-only last tile could
    otherwise overlap its neighbour by almost a whole tile)."""
    if length <= tile:
        return [0]
    count = math.ceil((length - overlap) / (tile - overlap))
    if count < 2:
        return [0, length - tile]
    span = length - tile
    return [round(i * span / (count - 1)) for i in range(count)]


def _cosine_up(length: int) -> np.ndarray:
    t = (np.arange(length) + 0.5) / length
    return 0.5 - 0.5 * np.cos(math.pi * t)


def _blend_zone(shared: int, ramp: int) -> tuple[int, int]:
    """(offset, length) of the blend zone inside an overlap of `shared` samples: at most
    `ramp` long and centred, computed identically by both neighbours."""
    length = min(shared, ramp)
    return (shared - length) // 2, length


def _weights(size: int, left_shared: int, right_shared: int, ramp: int) -> np.ndarray:
    """1 where this tile alone counts, 0 where the neighbour alone counts, and
    complementary cosine ramps in the blend zones (so neighbours sum to exactly one)."""
    weights = np.ones(size)
    if left_shared:
        offset, length = _blend_zone(left_shared, ramp)
        weights[:offset] = 0.0
        weights[offset:offset + length] = _cosine_up(length)
    if right_shared:
        offset, length = _blend_zone(right_shared, ramp)
        start = size - right_shared + offset
        weights[start:start + length] = 1.0 - _cosine_up(length)
        weights[start + length:] = 0.0
    return weights


def axis_tiles(length: int, tile: int, overlap: int, scale: int = 1) -> list[tuple[int, int, np.ndarray]]:
    """(start, size, output-resolution weights) for every core along one axis."""
    starts = tile_starts(length, tile, overlap)
    size = min(tile, length)
    out = []
    for i, start in enumerate(starts):
        left = (starts[i - 1] + size - start) if i else 0
        right = (start + size - starts[i + 1]) if i + 1 < len(starts) else 0
        out.append((start, size, _weights(size * scale, left * scale, right * scale, overlap * scale)))
    return out


def tiled_apply(image: np.ndarray, fn: Callable[[np.ndarray], np.ndarray], scale: int, cfg: TileConfig,
                progress: Callable[[int, int], None] | None = None,
                cancelled: Callable[[], bool] | None = None,
                on_cancel: Callable[[], Exception] | None = None, grid: int = 1) -> np.ndarray:
    """Apply `fn` (float32 LR patch -> float32 patch `scale` times larger) tile by tile.
    Crop origins are multiples of `grid` (the model's input grid)."""
    if grid < 1:
        raise ValueError("grid must be >= 1")
    height, width = image.shape
    rows = axis_tiles(height, cfg.tile, cfg.overlap, scale)
    cols = axis_tiles(width, cfg.tile, cfg.overlap, scale)
    out = np.zeros((height * scale, width * scale), np.float32)   # weights sum to 1: float32 is ample
    total, done, c = len(rows) * len(cols), 0, cfg.context
    for y, th, wy in rows:
        for x, tw, wx in cols:
            if cancelled and cancelled():
                raise (on_cancel() if on_cancel else RuntimeError("cancelled"))
            y0, x0 = max(0, y - c) // grid * grid, max(0, x - c) // grid * grid
            result = fn(image[y0:min(height, y + th + c), x0:min(width, x + tw + c)])
            oy, ox = (y - y0) * scale, (x - x0) * scale
            core = result[oy:oy + th * scale, ox:ox + tw * scale]
            out[y * scale:(y + th) * scale, x * scale:(x + tw) * scale] += core * np.outer(wy, wx).astype(np.float32)
            done += 1
            if progress:
                progress(done, total)
    return out
