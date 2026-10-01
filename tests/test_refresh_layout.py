"""Tests for magniprep.refresh_layout (Unit O follow-up): add neighbour-tile
layout suggestions to EXISTING manifests without re-running the pipeline.
A full re-run would overwrite manual-anchor records; this only sets the three
layout fields and leaves every other field of every record alone.
"""
import cv2
import numpy as np
import pytest

import magniprep.layout_stage as layout_stage
from magniprep.geometry import CropBox
from magniprep.layout import LayoutConfig, LayoutSuggestion
from magniprep.manifest import ManifestRecord, pair_output_dir, read_manifest_json, write_manifest_json
from magniprep.refresh_layout import main, refresh_layout


def _write(path, w=40, h=30):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((h, w), 100, np.uint8))


def _rec(**kw):
    d = dict(
        sample="Sample", low_mag=5, high_mag=10, low_image="Sample/5x.tif", high_image="Sample/10x/10x-1.tif",
        pair_kind="adjacent", status="skipped_low_confidence", crop_box=None, scale=0.5, confidence=1.1,
        confidence_threshold_used=None, registration_method="pyramid_ncc", chain_hops=(),
        chain_intermediate_images=(), reason="r", output_crop_path=None, run_id="run", pipeline_version="0.1.0",
    )
    d.update(kw)
    return ManifestRecord(**d)


@pytest.fixture
def env(tmp_path, monkeypatch):
    inp, out = tmp_path / "in", tmp_path / "out"
    _write(inp / "Sample" / "5x.tif")
    for i in (1, 2, 3, 4):
        _write(inp / "Sample" / "10x" / f"10x-{i}.tif")
    anchored = _rec(
        high_image="Sample/10x/10x-2.tif", registration_method="manual_anchor", confidence=None,
        crop_box=CropBox(0, 5, 19, 14), intended_box=CropBox(-3, 5, 19, 14), reason="manually anchored by operator",
    )
    records = [_rec(high_image="Sample/10x/10x-1.tif"), anchored] + [
        _rec(high_image=f"Sample/10x/10x-{i}.tif") for i in (3, 4)
    ]
    manifest = pair_output_dir(out, "Sample", 5, 10) / "manifest.json"
    write_manifest_json(records, manifest)
    monkeypatch.setattr(
        layout_stage, "suggest_layout",
        lambda low, tiles, scale, cfg: {n: LayoutSuggestion(x=7, y=8, agreeing_tiles=3, component_size=len(tiles)) for n in tiles},
    )
    return inp, out, manifest, records


class TestRefreshLayout:
    def test_sets_the_layout_fields_and_changes_nothing_else(self, env):
        inp, out, manifest, before = env
        summary = refresh_layout(out, inp, LayoutConfig(min_tiles=2))
        after = read_manifest_json(manifest)
        assert [(r.layout_x, r.layout_y, r.layout_agreeing_tiles) for r in after] == [(7, 8, 3)] * 4
        from dataclasses import replace
        assert [replace(r, layout_x=None, layout_y=None, layout_agreeing_tiles=None) for r in after] == before
        assert summary.records_updated == 4

    def test_a_manual_anchor_record_survives_intact(self, env):
        inp, out, manifest, before = env
        refresh_layout(out, inp, LayoutConfig(min_tiles=2))
        anchored = [r for r in read_manifest_json(manifest) if r.registration_method == "manual_anchor"]
        assert anchored[0].intended_box == CropBox(-3, 5, 19, 14) and anchored[0].crop_box == CropBox(0, 5, 19, 14)

    def test_is_idempotent(self, env):
        inp, out, manifest, _ = env
        refresh_layout(out, inp, LayoutConfig(min_tiles=2))
        first = read_manifest_json(manifest)
        assert refresh_layout(out, inp, LayoutConfig(min_tiles=2)).records_updated == 0
        assert read_manifest_json(manifest) == first

    def test_a_sample_missing_from_the_input_is_skipped_and_reported(self, env, tmp_path, capsys):
        inp, out, manifest, before = env
        import shutil
        shutil.rmtree(inp / "Sample")
        _write(inp / "Other" / "5x.tif")
        assert refresh_layout(out, inp, LayoutConfig(min_tiles=2)).records_updated == 0
        assert read_manifest_json(manifest) == before
        assert "Sample" in capsys.readouterr().err

    def test_cli_prints_a_summary(self, env, capsys):
        inp, out, *_ = env
        assert main([str(out), str(inp)]) == 0
        assert "updated" in capsys.readouterr().out.lower()


class TestRefreshLayoutResolvesExternalObjects:
    def test_an_external_object_is_laid_out_via_the_registry(self, tmp_path):
        from magniprep.discovery import discover_sample
        from magniprep.object_paths import register_external_object

        external = tmp_path / "elsewhere" / "Sample"
        output_root = tmp_path / "out"
        _write(external / "5x.tif")
        for i in (1, 2, 3, 4):
            _write(external / "10x" / f"10x-{i}.tif")
        rec = _rec(sample="Sample", high_image="Sample/10x/10x-2.tif")
        write_manifest_json([rec], pair_output_dir(output_root, "Sample", 5, 10) / "manifest.json")
        registry_path = tmp_path / "reviews" / "external_objects.json"
        register_external_object(registry_path, "Sample", external)

        summary = refresh_layout(output_root, tmp_path / "unrelated_root", registry_path=registry_path)
        assert summary.samples_laid_out == 1

    def test_without_a_registry_path_an_external_object_is_skipped_as_before(self, tmp_path, capsys):
        output_root = tmp_path / "out"
        rec = _rec(sample="Sample", high_image="Sample/10x/10x-2.tif")
        write_manifest_json([rec], pair_output_dir(output_root, "Sample", 5, 10) / "manifest.json")
        summary = refresh_layout(output_root, tmp_path / "unrelated_root")
        assert summary.samples_laid_out == 0
        assert "not found" in capsys.readouterr().err
