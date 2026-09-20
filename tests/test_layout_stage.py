"""Tests for magniprep.layout_stage (Unit O): attach neighbour-tile layout
suggestions to a pair's manifest records. Suggest-only: status, crop and
reason are never touched. Samples whose low level has more than one image, or
that have too few tiles, are left alone.
"""
import numpy as np
import pytest

import magniprep.layout_stage as layout_stage
from magniprep.layout import LayoutConfig, LayoutSuggestion
from magniprep.layout_stage import attach_layout_suggestions
from magniprep.manifest import ManifestRecord

SAMPLE = "S"
CFG = LayoutConfig(min_tiles=3)


def _rec(name, low_mag=5, high_mag=10, **kw):
    d = dict(
        sample=SAMPLE, low_mag=low_mag, high_mag=high_mag, low_image=f"{SAMPLE}/5x.bmp",
        high_image=f"{SAMPLE}/10x/{name}", pair_kind="adjacent", status="skipped_low_confidence",
        crop_box=None, scale=0.5, confidence=1.1, confidence_threshold_used=None,
        registration_method="pyramid_ncc", chain_hops=(), chain_intermediate_images=(),
        reason="r", output_crop_path=None, run_id="run", pipeline_version="0.1.0",
    )
    d.update(kw)
    return ManifestRecord(**d)


def _images(n_tiles=4, n_low=1):
    img = np.zeros((10, 10), np.uint8)
    return {
        5: {f"5x{i}.bmp": img for i in range(n_low)},
        10: {f"10x/t{i}.bmp": img for i in range(n_tiles)},
    }


@pytest.fixture
def fake_suggest(monkeypatch):
    calls = []

    def fake(low_img, tiles, scale, config):
        calls.append((sorted(tiles), scale))
        return {n: LayoutSuggestion(x=i * 10, y=-i, agreeing_tiles=3, component_size=len(tiles)) for i, n in enumerate(sorted(tiles))}

    monkeypatch.setattr(layout_stage, "suggest_layout", fake)
    return calls


class TestAttachLayoutSuggestions:
    def test_attaches_position_to_each_tiles_record_and_leaves_the_rest_alone(self, fake_suggest):
        records = [_rec(f"t{i}.bmp") for i in range(4)]
        out = attach_layout_suggestions(records, SAMPLE, 5, 10, _images(), CFG)
        assert [(r.layout_x, r.layout_y, r.layout_agreeing_tiles) for r in out] == [(0, 0, 3), (10, -1, 3), (20, -2, 3), (30, -3, 3)]
        for before, after in zip(records, out):
            assert (after.status, after.crop_box, after.reason) == (before.status, before.crop_box, before.reason)
        assert fake_suggest == [(["10x/t0.bmp", "10x/t1.bmp", "10x/t2.bmp", "10x/t3.bmp"], 0.5)]

    def test_records_of_other_pairs_and_level_scoped_records_are_untouched(self, fake_suggest):
        other = _rec("t0.bmp", low_mag=10, high_mag=20)
        level = _rec("t1.bmp", low_mag=10, high_mag=10)
        out = attach_layout_suggestions([other, level] + [_rec(f"t{i}.bmp") for i in range(4)], SAMPLE, 5, 10, _images(), CFG)
        assert out[0] == other and out[1] == level

    def test_skips_when_the_low_level_has_more_than_one_image(self, fake_suggest):
        records = [_rec(f"t{i}.bmp") for i in range(4)]
        assert attach_layout_suggestions(records, SAMPLE, 5, 10, _images(n_low=2), CFG) == records
        assert fake_suggest == []

    def test_skips_when_there_are_too_few_tiles(self, fake_suggest):
        records = [_rec(f"t{i}.bmp") for i in range(2)]
        assert attach_layout_suggestions(records, SAMPLE, 5, 10, _images(n_tiles=2), CFG) == records
        assert fake_suggest == []

    def test_skips_when_there_are_more_tiles_than_the_pairwise_matching_budget(self, fake_suggest):
        # Pair matching is O(n^2); a sample past max_tiles is left alone
        # rather than stalling the run.
        records = [_rec(f"t{i}.bmp") for i in range(6)]
        capped = LayoutConfig(min_tiles=3, max_tiles=5)
        assert attach_layout_suggestions(records, SAMPLE, 5, 10, _images(n_tiles=6), capped) == records
        assert fake_suggest == []

    def test_a_tile_without_a_suggestion_keeps_none(self, monkeypatch):
        monkeypatch.setattr(layout_stage, "suggest_layout", lambda *a, **k: {"10x/t0.bmp": LayoutSuggestion(1, 2, 3, 4)})
        out = attach_layout_suggestions([_rec(f"t{i}.bmp") for i in range(4)], SAMPLE, 5, 10, _images(), CFG)
        assert (out[0].layout_x, out[1].layout_x) == (1, None)

    def test_a_layout_failure_is_reported_and_leaves_records_unchanged(self, monkeypatch, capsys):
        def boom(*a, **k):
            raise cv2_error("boom")

        class cv2_error(Exception):
            pass

        import cv2
        monkeypatch.setattr(layout_stage, "suggest_layout", lambda *a, **k: (_ for _ in ()).throw(cv2.error("boom")))
        records = [_rec(f"t{i}.bmp") for i in range(4)]
        assert attach_layout_suggestions(records, SAMPLE, 5, 10, _images(), CFG) == records
        assert "layout" in capsys.readouterr().err.lower()


def _multi_images(n_frames=2, n_tiles=4):
    img = np.zeros((10, 10), np.uint8)
    return {
        5: {"5x.bmp": img},
        10: {f"10x/f{i}.bmp": img for i in range(n_frames)},
        20: {f"20x/t{i}.bmp": img for i in range(n_tiles)},
    }


@pytest.fixture
def fake_by_scale(monkeypatch):
    """5x->10x places frames f0, f1 at (100,50), (300,80); 5x->20x places tiles t_i at (i*40+120, i*10+60)."""
    calls = []

    def fake(low_img, tiles, scale, config):
        calls.append(scale)
        if scale == 0.5:
            return {n: LayoutSuggestion(x=100 + 200 * i, y=50 + 30 * i, agreeing_tiles=3, component_size=len(tiles)) for i, n in enumerate(sorted(tiles))}
        return {n: LayoutSuggestion(x=120 + 40 * i, y=60 + 10 * i, agreeing_tiles=4, component_size=len(tiles)) for i, n in enumerate(sorted(tiles))}

    monkeypatch.setattr(layout_stage, "suggest_layout", fake)
    return calls


class TestSampleLayoutWithMultiFrameLevels:
    """Unit O follow-up: a 10x frame is one of many, so a 20x tile's position
    inside its 10x frame is composed from the single 5x frame's layout of both
    levels: (tile origin - frame origin on 5x) scaled from 5x to 10x pixels."""

    def _recs(self):
        base = [_rec(f"t{i}.bmp", 5, 10) for i in range(4)]
        base = [_rec(f"f{i}.bmp", 5, 10, high_image=f"{SAMPLE}/10x/f{i}.bmp") for i in range(2)]
        direct = [_rec(f"t{i}.bmp", 5, 20, high_image=f"{SAMPLE}/20x/t{i}.bmp", scale=0.25) for i in range(4)]
        mid = [
            _rec(f"t{i}.bmp", 10, 20, high_image=f"{SAMPLE}/20x/t{i}.bmp", low_image=f"{SAMPLE}/10x/f{i % 2}.bmp", scale=0.5)
            for i in range(4)
        ]
        return base + direct + mid

    def test_composes_the_position_of_a_20x_tile_inside_its_10x_frame(self, fake_by_scale):
        out = layout_stage.attach_sample_layout(self._recs(), SAMPLE, _multi_images(), LayoutConfig(min_tiles=2))
        mid = [r for r in out if (r.low_mag, r.high_mag) == (10, 20)]
        # tile i on 5x = (120+40i, 60+10i); frame f(i%2) on 5x = (100+200*(i%2), 50+30*(i%2)); times 10/5.
        expected = []
        for i in range(4):
            fx, fy = 100 + 200 * (i % 2), 50 + 30 * (i % 2)
            expected.append(((120 + 40 * i - fx) * 2, (60 + 10 * i - fy) * 2, 3))
        assert [(r.layout_x, r.layout_y, r.layout_agreeing_tiles) for r in mid] == expected

    def test_base_pairs_still_get_their_direct_suggestion(self, fake_by_scale):
        out = layout_stage.attach_sample_layout(self._recs(), SAMPLE, _multi_images(), LayoutConfig(min_tiles=2))
        direct = [r for r in out if (r.low_mag, r.high_mag) == (5, 20)]
        assert [(r.layout_x, r.layout_y) for r in direct] == [(120, 60), (160, 70), (200, 80), (240, 90)]

    def test_each_level_is_laid_out_once(self, fake_by_scale):
        layout_stage.attach_sample_layout(self._recs(), SAMPLE, _multi_images(), LayoutConfig(min_tiles=2))
        assert sorted(fake_by_scale) == [0.25, 0.5]

    def test_a_record_whose_frame_or_tile_has_no_suggestion_is_left_alone(self, monkeypatch):
        def fake(low_img, tiles, scale, config):
            if scale == 0.5:
                return {"10x/f0.bmp": LayoutSuggestion(100, 50, 3, 2)}  # f1 unplaced
            return {n: LayoutSuggestion(1, 1, 4, 4) for n in tiles}

        monkeypatch.setattr(layout_stage, "suggest_layout", fake)
        out = layout_stage.attach_sample_layout(self._recs(), SAMPLE, _multi_images(), LayoutConfig(min_tiles=2))
        mid = [r for r in out if (r.low_mag, r.high_mag) == (10, 20)]
        assert [r.layout_x is None for r in mid] == [False, True, False, True]

    def test_nothing_is_attached_when_the_lowest_level_has_more_than_one_image(self, fake_by_scale):
        images = _multi_images()
        images[5] = {"a.bmp": images[5]["5x.bmp"], "b.bmp": images[5]["5x.bmp"]}
        recs = self._recs()
        assert layout_stage.attach_sample_layout(recs, SAMPLE, images, LayoutConfig(min_tiles=2)) == recs
        assert fake_by_scale == []
