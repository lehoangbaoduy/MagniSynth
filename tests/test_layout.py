"""Tests for magniprep.layout (Unit O): place high-mag tiles on the low-mag
frame using how the tiles overlap EACH OTHER, so tiles that hang past the
frame (which single-tile matching cannot locate) still get a position.

Synthetic ground truth: a textured "world"; tiles are native-resolution crops
of it on an overlapping grid; the low-mag frame is a downscaled window of the
world. Low-frame coordinates of a tile = (world origin - frame origin) * SCALE.
"""
import cv2
import numpy as np
import pytest

from magniprep.layout import (
    LayoutConfig, LayoutSuggestion, pair_offset, solve_layout, suggest_layout,
)

SCALE = 0.5
TILE_W, TILE_H = 640, 480
CFG = LayoutConfig(
    pair_downscale=2, patch_w=64, patch_h=48, frame_downscale=2, frame_vote_tolerance_px=12,
    outlier_residual_px=60,
)


def _texture(h, w, seed):
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w), np.float32)
    for sigma, weight in ((2, 1.0), (6, 1.5), (18, 2.0), (50, 2.0)):
        img += weight * cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), sigma) * sigma
    img = (img - img.min()) / (img.max() - img.min())
    return (img * 255).astype(np.uint8)


@pytest.fixture(scope="module")
def world():
    return _texture(1300, 2400, seed=11)


def _tile(world, x, y):
    return world[y:y + TILE_H, x:x + TILE_W]


# Frame covers world x in [400, 2000), all rows the tiles use; low px = world px * SCALE.
FRAME_X0 = 400
GRID = {f"t{r}{c}": (c * 400, r * 300) for r in range(3) for c in range(4)}  # x 0..1200, y 0..600


@pytest.fixture(scope="module")
def scene(world):
    frame = cv2.resize(world[:, FRAME_X0:FRAME_X0 + 1600], None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    tiles = {name: _tile(world, x, y) for name, (x, y) in GRID.items()}
    truth = {name: ((x - FRAME_X0) * SCALE, y * SCALE) for name, (x, y) in GRID.items()}
    return frame, tiles, truth


class TestPairOffset:
    def test_recovers_the_offset_between_overlapping_tiles(self, world):
        offset = pair_offset(_tile(world, 0, 0), _tile(world, 240, 180), CFG)
        assert offset is not None
        dx, dy, votes = offset
        assert (dx, dy) == pytest.approx((240, 180), abs=6)
        assert votes >= CFG.min_votes

    def test_tiles_that_do_not_overlap_have_no_offset(self, world):
        assert pair_offset(_tile(world, 0, 0), _tile(world, 1200, 600), CFG) is None


class TestSolveLayout:
    NAMES = ["a", "b", "c", "d"]
    TRUE = {"a": (0, 0), "b": (400, 0), "c": (400, 300), "d": (0, 300)}

    def _edges(self, pairs):
        return [(a, b, (self.TRUE[b][0] - self.TRUE[a][0], self.TRUE[b][1] - self.TRUE[a][1])) for a, b in pairs]

    def test_reconstructs_relative_positions_from_consistent_edges(self):
        edges = self._edges([("a", "b"), ("b", "c"), ("c", "d"), ("d", "a")])
        layout, kept = solve_layout(self.NAMES, edges, CFG)
        assert len(kept) == 4
        assert len(layout) == 1  # one connected component
        (positions,) = layout
        for n in self.NAMES:
            assert (positions[n][0] - positions["a"][0], positions[n][1] - positions["a"][1]) == pytest.approx(self.TRUE[n], abs=1)

    def test_a_contradicting_edge_is_rejected(self):
        edges = self._edges([("a", "b"), ("b", "c"), ("c", "d"), ("d", "a")]) + [("a", "c", (900, 900))]
        _, kept = solve_layout(self.NAMES, edges, CFG)
        assert ("a", "c", (900, 900)) not in kept
        assert len(kept) == 4

    def test_disconnected_tiles_form_separate_components(self):
        edges = self._edges([("a", "b"), ("c", "d")])
        layout, _ = solve_layout(self.NAMES, edges, CFG)
        assert sorted(len(c) for c in layout) == [2, 2]


class TestSuggestLayout:
    def test_places_every_tile_including_ones_hanging_past_the_frame(self, scene):
        frame, tiles, truth = scene
        suggestions = suggest_layout(frame, tiles, SCALE, CFG)
        assert set(suggestions) == set(tiles)
        for name, (tx, ty) in truth.items():
            s = suggestions[name]
            assert (s.x, s.y) == pytest.approx((tx, ty), abs=10), name
        assert min(s.x for s in suggestions.values()) < 0  # at least one tile is genuinely off-frame
        assert all(s.agreeing_tiles >= CFG.min_agreeing_tiles for s in suggestions.values())

    def test_is_deterministic(self, scene):
        frame, tiles, _ = scene
        assert suggest_layout(frame, tiles, SCALE, CFG) == suggest_layout(frame, tiles, SCALE, CFG)

    def test_tiles_that_never_overlap_get_no_suggestion(self, world):
        frame = cv2.resize(world[:, :1600], None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
        tiles = {"far1": _tile(world, 0, 0), "far2": _tile(world, 1200, 700)}
        assert suggest_layout(frame, tiles, SCALE, CFG) == {}

    def test_too_few_tiles_agreeing_with_the_frame_gives_no_suggestion(self, scene):
        frame, tiles, _ = scene
        unrelated = cv2.resize(_texture(1300, 2400, seed=99)[:, :1600], None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
        assert suggest_layout(unrelated, tiles, SCALE, CFG) == {}
