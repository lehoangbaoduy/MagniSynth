"""Attach neighbour-tile layout suggestions to a pair's manifest records
(Unit O). Suggest-only: status, crop and reason are never touched, so a wrong
layout can at worst show a wrong suggestion, never a wrong crop.

Only tried when the low level is a single frame (there is one frame to place
tiles on) and the level has enough tiles to overlap; anything else is left
exactly as it was.
"""
import sys
from dataclasses import replace

import cv2
import numpy as np

from magniprep.layout import LayoutConfig, LayoutSuggestion, suggest_layout
from magniprep.manifest import ManifestRecord


def _suggestions(
    sample_name: str, low_mag: int, high_mag: int,
    images_by_level: dict[int, dict[str, np.ndarray]], config: LayoutConfig,
) -> dict[str, LayoutSuggestion]:
    """Layout of the `high_mag` tiles on the single `low_mag` frame, or {}
    when that is not possible (several low frames, too few/many tiles, or a
    failure, which is reported to stderr)."""
    low_images = images_by_level.get(low_mag, {})
    tiles = images_by_level.get(high_mag, {})
    if len(low_images) != 1 or not config.min_tiles <= len(tiles) <= config.max_tiles:
        return {}
    (low_img,) = low_images.values()
    try:
        return suggest_layout(low_img, tiles, low_mag / high_mag, config)
    except (cv2.error, ValueError) as exc:
        print(f"[layout] {sample_name} {low_mag}x->{high_mag}x: layout skipped ({exc})", file=sys.stderr)
        return {}


def _with_suggestion(record: ManifestRecord, x: int, y: int, agreeing: int) -> ManifestRecord:
    return replace(record, layout_x=x, layout_y=y, layout_agreeing_tiles=agreeing)


def _relative(record_path: str | None, sample_name: str) -> str | None:
    prefix = f"{sample_name}/"
    return record_path[len(prefix):] if record_path and record_path.startswith(prefix) else None


def attach_layout_suggestions(
    records: list[ManifestRecord], sample_name: str, low_mag: int, high_mag: int,
    images_by_level: dict[int, dict[str, np.ndarray]], config: LayoutConfig = LayoutConfig(),
) -> list[ManifestRecord]:
    suggestions = _suggestions(sample_name, low_mag, high_mag, images_by_level, config)
    if not suggestions:
        return records
    out = []
    for record in records:
        suggestion = (
            suggestions.get(_relative(record.high_image, sample_name) or "")
            if (record.low_mag, record.high_mag) == (low_mag, high_mag) else None
        )
        out.append(
            record if suggestion is None
            else _with_suggestion(record, suggestion.x, suggestion.y, suggestion.agreeing_tiles)
        )
    return out


def compute_sample_layouts(
    sample_name: str, images_by_level: dict[int, dict[str, np.ndarray]], config: LayoutConfig = LayoutConfig(),
) -> tuple[int, dict[int, dict[str, LayoutSuggestion]]] | None:
    """(reference level, {level: layout of its tiles on the reference frame}),
    or None when the sample has no single-frame lowest level to reference."""
    levels = sorted(level for level, images in images_by_level.items() if images)
    if len(levels) < 2 or len(images_by_level[levels[0]]) != 1:
        return None
    base = levels[0]
    return base, {high: _suggestions(sample_name, base, high, images_by_level, config) for high in levels[1:]}


def attach_from_layouts(
    records: list[ManifestRecord], sample_name: str, base: int, laid_out: dict[int, dict[str, LayoutSuggestion]],
) -> list[ManifestRecord]:
    """Layout suggestions for every pair kind, from `compute_sample_layouts`.

    Direct pairs from the reference frame use its layout as is. A pair
    between two higher levels (e.g. 10x->20x, where the low level is many
    separate frames) is composed from the reference frame's layout of both
    levels: (tile origin - frame origin) on the reference frame, converted
    to the frame's pixels. No extra image matching is needed."""
    out = []
    for record in records:
        low, high = record.low_mag, record.high_mag
        tile = laid_out.get(high, {}).get(_relative(record.high_image, sample_name) or "")
        if low == base and tile is not None:
            out.append(_with_suggestion(record, tile.x, tile.y, tile.agreeing_tiles))
            continue
        frame = laid_out.get(low, {}).get(_relative(record.low_image, sample_name) or "") if low > base else None
        if low < high and frame is not None and tile is not None:
            ratio = low / base  # reference-frame pixels -> this frame's pixels
            out.append(_with_suggestion(
                record, round((tile.x - frame.x) * ratio), round((tile.y - frame.y) * ratio),
                min(tile.agreeing_tiles, frame.agreeing_tiles),
            ))
            continue
        out.append(record)
    return out


def attach_sample_layout(
    records: list[ManifestRecord], sample_name: str,
    images_by_level: dict[int, dict[str, np.ndarray]], config: LayoutConfig = LayoutConfig(),
) -> list[ManifestRecord]:
    """compute_sample_layouts + attach_from_layouts in one call."""
    computed = compute_sample_layouts(sample_name, images_by_level, config)
    if computed is None:
        return records
    return attach_from_layouts(records, sample_name, *computed)
