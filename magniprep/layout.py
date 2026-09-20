"""Place high-mag tiles on the low-mag frame from how the tiles overlap EACH
OTHER (Unit O, plan §13).

Single-tile matching cannot place a tile that hangs past the low-mag frame
(NCC only returns in-bounds positions) and is ambiguous on smooth tiles. But
tiles from one sample often overlap their neighbours, and a tile-to-tile
match happens at one magnification, where matching is sharp. On the real
Honeybee sample, 35 of 105 10x tile pairs overlap and all 35 fit one rigid
mosaic to within 17 px; ~40% of that mosaic lies outside the 5x frame.

Pipeline:
1. `pair_offset` -- match a grid of patches of tile A inside tile B and keep
   the displacement that enough patches agree on.
2. `solve_layout` -- least-squares tile origins per connected component of
   the overlap graph, repeatedly dropping the worst edge while it disagrees
   with the fit by more than `outlier_residual_px`.
3. `suggest_layout` -- each in-frame tile's ordinary NCC peaks imply where
   the mosaic sits on the frame; the offset that the most tiles agree on wins
   (a component needs `min_agreeing_tiles` to be believed), and every tile of
   that component, in frame or not, gets a position from it.

A tile with no overlapping neighbour, or a component whose tiles do not agree
about the frame, gets NO suggestion (never a guess). Pure functions of their
inputs: no randomness, so reprocessing is idempotent.
"""
from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

Edge = tuple[str, str, tuple[float, float]]  # (a, b, (Ob - Oa)) in native tile pixels


@dataclass(frozen=True)
class LayoutConfig:
    # Tile-to-tile matching (at 1/pair_downscale resolution).
    pair_downscale: int = 8
    patch_w: int = 96
    patch_h: int = 72
    patch_min_std: float = 4.0
    patch_min_peak: float = 0.55
    vote_tolerance_px: int = 4
    min_votes: int = 3
    # Layout solve: an edge this far (native px) from the fit is rejected.
    outlier_residual_px: float = 200.0
    # Placing the mosaic on the low-mag frame.
    frame_downscale: int = 4
    frame_candidates: int = 3
    frame_vote_tolerance_px: float = 40.0
    min_agreeing_tiles: int = 3
    # A sample needs at least this many tiles at the level before layout is tried.
    min_tiles: int = 4
    # Pair matching is O(n^2) (~45 ms per pair on 4000x3000 tiles, ~65 s for 41 real tiles); above this
    # many tiles layout is skipped rather than stalling the run.
    max_tiles: int = 60


@dataclass(frozen=True)
class LayoutSuggestion:
    x: int  # tile origin in low-mag pixels; may be negative or past the far edge
    y: int
    agreeing_tiles: int  # in-frame tiles whose own NCC peak agrees with this placement
    component_size: int  # tiles in the overlap component this position was solved with


def _downscale(img: np.ndarray, factor: float) -> np.ndarray:
    return cv2.resize(img, None, fx=1 / factor, fy=1 / factor, interpolation=cv2.INTER_AREA)


def pair_offset(a: np.ndarray, b: np.ndarray, config: LayoutConfig = LayoutConfig()) -> tuple[int, int, int] | None:
    """(dx, dy, votes) with dx, dy = origin of B minus origin of A in native
    pixels, or None when fewer than `min_votes` patches agree."""
    return _pair_offset_small(_downscale(a, config.pair_downscale), _downscale(b, config.pair_downscale), config)


def _pair_offset_small(small_a: np.ndarray, small_b: np.ndarray, config: LayoutConfig) -> tuple[int, int, int] | None:
    """pair_offset on tiles already downscaled by `pair_downscale` (so a
    tile shared by many pairs is downscaled once)."""
    height, width = small_a.shape
    patch_w, patch_h = config.patch_w, config.patch_h
    found: list[tuple[int, int]] = []
    for y in range(0, height - patch_h + 1, patch_h):
        for x in range(0, width - patch_w + 1, patch_w):
            patch = small_a[y:y + patch_h, x:x + patch_w]
            if patch.std() < config.patch_min_std:
                continue
            surface = cv2.matchTemplate(small_b, patch, cv2.TM_CCOEFF_NORMED)
            _, peak, _, (qx, qy) = cv2.minMaxLoc(surface)
            if peak >= config.patch_min_peak:
                found.append((x - qx, y - qy))
    best: list[tuple[int, int]] = []
    for dx, dy in found:
        group = [f for f in found if abs(f[0] - dx) <= config.vote_tolerance_px and abs(f[1] - dy) <= config.vote_tolerance_px]
        if len(group) > len(best):
            best = group
    if len(best) < config.min_votes:
        return None
    return (
        int(np.median([g[0] for g in best])) * config.pair_downscale,
        int(np.median([g[1] for g in best])) * config.pair_downscale,
        len(best),
    )


def _components(names: list[str], edges: list[Edge]) -> list[list[str]]:
    parent = {n: n for n in names}

    def find(n: str) -> str:
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    for a, b, _ in edges:
        parent[find(a)] = find(b)
    groups: dict[str, list[str]] = {}
    for n in names:
        groups.setdefault(find(n), []).append(n)
    connected = {n for a, b, _ in edges for n in (a, b)}
    return [sorted(g) for g in groups.values() if len(g) > 1 and g[0] in connected]


def _solve_component(nodes: list[str], edges: list[Edge]) -> dict[str, tuple[float, float]]:
    index = {n: i for i, n in enumerate(nodes)}
    A = np.zeros((2 * len(edges) + 2, 2 * len(nodes)))
    y = np.zeros(2 * len(edges) + 2)
    for row, (a, b, (dx, dy)) in enumerate(edges):
        for axis, d in enumerate((dx, dy)):
            A[2 * row + axis, 2 * index[b] + axis] = 1
            A[2 * row + axis, 2 * index[a] + axis] = -1
            y[2 * row + axis] = d
    A[-2, 0] = A[-1, 1] = 1  # gauge: pin the first node at the origin
    sol = np.linalg.lstsq(A, y, rcond=None)[0].reshape(-1, 2)
    return {n: (float(sol[i][0]), float(sol[i][1])) for n, i in index.items()}


def solve_layout(
    names: list[str], edges: list[Edge], config: LayoutConfig = LayoutConfig(),
) -> tuple[list[dict[str, tuple[float, float]]], list[Edge]]:
    """(one {name: (x, y)} per connected component, the edges kept). Positions
    are native tile pixels relative to an arbitrary origin per component."""
    kept = list(edges)
    while True:
        components = _components(names, kept)
        solved = [_solve_component(nodes, [e for e in kept if e[0] in nodes]) for nodes in components]
        positions = {n: p for comp in solved for n, p in comp.items()}
        residuals = [
            max(abs(positions[b][0] - positions[a][0] - d[0]), abs(positions[b][1] - positions[a][1] - d[1]))
            for a, b, d in kept
        ]
        if not residuals or max(residuals) <= config.outlier_residual_px:
            return solved, kept
        del kept[int(np.argmax(residuals))]


def _frame_candidates(
    low_small: np.ndarray, tile: np.ndarray, scale: float, config: LayoutConfig,
) -> list[tuple[float, float, float]]:
    """Top NCC peaks (peak, x, y) of the tile on the frame, in low-mag pixels."""
    factor = config.frame_downscale
    template = cv2.resize(tile, None, fx=scale / factor, fy=scale / factor, interpolation=cv2.INTER_AREA)
    if template.shape[0] > low_small.shape[0] or template.shape[1] > low_small.shape[1]:
        return []
    surface = cv2.matchTemplate(low_small, template, cv2.TM_CCOEFF_NORMED).copy()
    radius = max(template.shape) // 8
    out = []
    for _ in range(config.frame_candidates):
        _, peak, _, (x, y) = cv2.minMaxLoc(surface)
        out.append((float(peak), float(x * factor), float(y * factor)))
        surface[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1] = -1.0
    return out


def _vote_frame_offset(
    rel_low: dict[str, tuple[float, float]], candidates: dict[str, list[tuple[float, float, float]]],
    config: LayoutConfig,
) -> tuple[float, float, int] | None:
    """The frame offset F (tile low position = rel_low - F) that most tiles'
    own NCC peaks agree on, or None if fewer than min_agreeing_tiles do."""
    votes = [
        (name, peak, rel_low[name][0] - x, rel_low[name][1] - y)
        for name, cands in candidates.items() for peak, x, y in cands
    ]
    tol = config.frame_vote_tolerance_px
    best: tuple[float, float, float, list[tuple[str, float, float, float]]] | None = None
    for _, _, fx, fy in votes:
        near = [v for v in votes if abs(v[2] - fx) <= tol and abs(v[3] - fy) <= tol]
        per_tile: dict[str, tuple[str, float, float, float]] = {}
        for v in near:
            if v[0] not in per_tile or v[1] > per_tile[v[0]][1]:
                per_tile[v[0]] = v
        score = sum(v[1] for v in per_tile.values())
        if best is None or score > best[0] or (score == best[0] and (fx, fy) < (best[1], best[2])):
            best = (score, fx, fy, list(per_tile.values()))
    if best is None or len(best[3]) < config.min_agreeing_tiles:
        return None
    return (
        float(np.median([v[2] for v in best[3]])), float(np.median([v[3] for v in best[3]])), len(best[3]),
    )


def suggest_layout(
    low_img: np.ndarray, tiles: dict[str, np.ndarray], scale: float, config: LayoutConfig = LayoutConfig(),
) -> dict[str, LayoutSuggestion]:
    """Position (low-mag pixels, possibly off-frame) of every tile that sits
    in an overlap component the frame can vouch for; {} when none does."""
    names = sorted(tiles)
    edges: list[Edge] = []
    small = {n: _downscale(tiles[n], config.pair_downscale) for n in names}
    for a, b in combinations(names, 2):
        found = _pair_offset_small(small[a], small[b], config)
        if found is not None:
            edges.append((a, b, (float(found[0]), float(found[1]))))
    components, _ = solve_layout(names, edges, config)
    if not components:
        return {}
    low_small = _downscale(low_img, config.frame_downscale)
    suggestions: dict[str, LayoutSuggestion] = {}
    for component in components:
        rel_low = {n: (x * scale, y * scale) for n, (x, y) in component.items()}
        candidates = {n: _frame_candidates(low_small, tiles[n], scale, config) for n in component}
        voted = _vote_frame_offset(rel_low, {n: c for n, c in candidates.items() if c}, config)
        if voted is None:
            continue
        fx, fy, agreeing = voted
        for n, (x, y) in rel_low.items():
            suggestions[n] = LayoutSuggestion(
                x=int(round(x - fx)), y=int(round(y - fy)), agreeing_tiles=agreeing, component_size=len(component),
            )
    return suggestions
