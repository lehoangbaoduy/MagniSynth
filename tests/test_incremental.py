"""Tests for incremental analysis (upload_features_PRD UP-FR28-32, UP-NFR1 never break existing
results, UP-NFR5 determinism, UP-NFR6 the write lock): only images no manifest refers to yet are
analysed, and their records are appended."""
import json
import shutil
from dataclasses import replace

import cv2
import numpy as np
import pytest

from magniprep.chaining import ChainConfig
from magniprep.config import PipelineConfig
from magniprep.discovery import find_sample
from magniprep.geometry import CropBox
from magniprep.incremental import run_sample_incremental
from magniprep.manifest import patch_manifest_record, read_manifest_json
from magniprep.object_state import ManifestUnreadableError, object_status
from magniprep.pipeline import run_sample
from magniprep.registration import RegistrationConfig
from magniprep.synthetic_ground_truth import make_synthetic_pair

NAME = "Synth"
LAYOUT_FIELDS = {"layout_x", "layout_y", "layout_agreeing_tiles"}


def _run(fn, root, run_id):
    return fn(find_sample(root / "input", NAME), input_root=root / "input", output_root=root / "output",
              config=PipelineConfig(), registration_config=RegistrationConfig(), chain_config=ChainConfig(),
              run_id=run_id)


def _manifests(root):
    out = {}
    for path in sorted((root / "output" / NAME).glob("*/manifest.json")):
        out[path.parent.name] = json.loads(path.read_text())
    return out


def _strip_layout(records):
    return [{k: v for k, v in r.items() if k not in LAYOUT_FIELDS} for r in records]


@pytest.fixture
def analysed(tmp_path):
    """A real, fully analysed object (5x + two 10x) with one manual anchor applied to it."""
    folder = tmp_path / "input" / NAME
    (folder / "10x").mkdir(parents=True)
    five = np.random.default_rng(1).integers(0, 255, size=(480, 640), dtype=np.uint8)
    rng = np.random.default_rng(3)
    cv2.imwrite(str(folder / "5x.tif"), five)
    for i, xy in enumerate([(100, 80), (300, 200), (40, 150)], start=1):
        cv2.imwrite(str(tmp_path / f"spare_10x-{i}.tif"), make_synthetic_pair(five, 0.5, rng, crop_xy=xy).high_img)
    for i in (1, 2):
        shutil.copy(tmp_path / f"spare_10x-{i}.tif", folder / "10x" / f"10x-{i}.tif")
    _run(run_sample, tmp_path, "full-run")
    manifest = tmp_path / "output" / NAME / "5x_to_10x" / "manifest.json"
    first = read_manifest_json(manifest)[0]
    patch_manifest_record(manifest, replace(first, registration_method="manual_anchor", status="matched",
                                            crop_box=CropBox(1, 2, 320, 241), run_id="manual-anchor-1"))
    (tmp_path / "decisions.jsonl").write_text('{"pair_key": "x", "decision": "accept"}\n')
    return tmp_path


def _add(root, rel, spare=3):
    shutil.copy(root / f"spare_10x-{spare}.tif", root / "input" / NAME / rel)


class TestAppendOnly:
    def test_new_image_gets_a_record_and_nothing_existing_changes(self, analysed):
        before = _manifests(analysed)
        crops_before = {p: p.read_bytes() for p in (analysed / "output").rglob("crops/*")}
        decisions_before = (analysed / "decisions.jsonl").read_bytes()
        _add(analysed, "10x/10x-3.tif")
        new = _run(run_sample_incremental, analysed, "inc-1")
        assert [r.high_image for r in new] == [f"{NAME}/10x/10x-3.tif"]
        after = _manifests(analysed)
        old_count = len(before["5x_to_10x"])
        assert _strip_layout(after["5x_to_10x"][:old_count]) == _strip_layout(before["5x_to_10x"])
        assert after["5x_to_10x"][0]["registration_method"] == "manual_anchor"  # the anchor survived
        assert [r["high_image"] for r in after["5x_to_10x"][old_count:]] == [f"{NAME}/10x/10x-3.tif"]
        assert all(p.read_bytes() == b for p, b in crops_before.items())
        assert (analysed / "decisions.jsonl").read_bytes() == decisions_before
        assert object_status(analysed / "input", analysed / "output", NAME).state == "analysed"

    def test_a_second_run_with_nothing_new_is_a_no_op(self, analysed):
        _add(analysed, "10x/10x-3.tif")
        _run(run_sample_incremental, analysed, "inc-1")
        snapshot = {p: p.read_bytes() for p in (analysed / "output").rglob("*") if p.is_file()}
        assert _run(run_sample_incremental, analysed, "inc-2") == []
        assert {p: p.read_bytes() for p in (analysed / "output").rglob("*") if p.is_file()} == snapshot

    def test_existing_high_images_never_get_a_second_record(self, analysed):
        _add(analysed, "10x/10x-3.tif")
        _run(run_sample_incremental, analysed, "inc-1")
        highs = [r["high_image"] for r in _manifests(analysed)["5x_to_10x"]]
        assert len(highs) == len(set(highs))

    def test_a_new_level_creates_its_pair_folders_and_leaves_others_untouched(self, analysed):
        manifest_10 = analysed / "output" / NAME / "5x_to_10x" / "manifest.json"
        before = manifest_10.read_bytes()
        (analysed / "input" / NAME / "20x").mkdir()
        _add(analysed, "20x/20x-1.tif")
        new = _run(run_sample_incremental, analysed, "inc-1")
        assert {(r.low_mag, r.high_mag) for r in new} == {(5, 20), (10, 20)}
        assert set(_manifests(analysed)) == {"5x_to_10x", "5x_to_20x", "10x_to_20x"}
        assert manifest_10.read_bytes() == before

    def test_a_new_excluded_image_is_recorded_and_becomes_locked(self, analysed):
        _add(analysed, "10x/!10x-9.tif")
        new = _run(run_sample_incremental, analysed, "inc-1")
        assert [r.status for r in new] == ["excluded_input"]
        image = next(i for i in object_status(analysed / "input", analysed / "output", NAME).images
                     if i.path.endswith("!10x-9.tif"))
        assert image.locked and not image.is_new

    def test_writes_happen_under_the_shared_write_lock(self, analysed, monkeypatch):
        import magniprep.incremental as incremental
        held = []
        real = incremental.output_write_lock

        def spy(output_root, timeout=None):
            held.append(output_root)
            return real(output_root, timeout)

        monkeypatch.setattr(incremental, "output_write_lock", spy)
        _add(analysed, "10x/10x-3.tif")
        _run(run_sample_incremental, analysed, "inc-1")
        assert held


class TestSafety:
    def test_unreadable_results_stop_the_run_instead_of_guessing(self, analysed):
        (analysed / "output" / NAME / "5x_to_10x" / "manifest.json").write_text("{broken")
        _add(analysed, "10x/10x-3.tif")
        with pytest.raises(ManifestUnreadableError):
            _run(run_sample_incremental, analysed, "inc-1")

    def test_is_deterministic(self, analysed, tmp_path_factory):
        twin = tmp_path_factory.mktemp("twin")
        shutil.copytree(analysed, twin, dirs_exist_ok=True)
        for root in (analysed, twin):
            _add(root, "10x/10x-3.tif")
        a = _run(run_sample_incremental, analysed, "same-id")
        b = _run(run_sample_incremental, twin, "same-id")
        strip = lambda rs: [replace(r, output_crop_path=None) for r in rs]  # noqa: E731
        assert strip(a) == strip(b)

    def test_an_object_with_no_results_is_refused(self, tmp_path):
        folder = tmp_path / "input" / NAME
        (folder / "10x").mkdir(parents=True)
        cv2.imwrite(str(folder / "5x.tif"), np.zeros((48, 64), np.uint8))
        with pytest.raises(ValueError, match="no results"):
            _run(run_sample_incremental, tmp_path, "inc-1")


class TestEdgeCases:
    """Review findings (UP-4): every new image ends up referenced exactly once,
    and nothing can overwrite an existing result."""

    def test_a_new_level_with_only_excluded_images_is_recorded(self, analysed):
        (analysed / "input" / NAME / "20x").mkdir()
        _add(analysed, "20x/!20x-1.tif")
        new = _run(run_sample_incremental, analysed, "inc-1")
        assert [r.status for r in new] == ["excluded_input"]
        assert {"5x_to_20x", "10x_to_20x"} <= set(_manifests(analysed))
        assert object_status(analysed / "input", analysed / "output", NAME).state == "analysed"
        assert _run(run_sample_incremental, analysed, "inc-2") == []

    def test_a_new_overview_level_image_is_not_work(self, analysed):
        shutil.copy(analysed / "input" / NAME / "5x.tif", analysed / "input" / NAME / "5x-b.tif")
        before = {p: p.read_bytes() for p in (analysed / "output").rglob("*") if p.is_file()}
        assert _run(run_sample_incremental, analysed, "inc-1") == []
        after = {p: p.read_bytes() for p in (analysed / "output").rglob("*") if p.is_file()}
        assert after == before

    def test_an_unreadable_new_image_gets_one_error_record_without_server_paths(self, analysed):
        (analysed / "input" / NAME / "10x" / "10x-3.tif").write_bytes(b"not an image")
        new = _run(run_sample_incremental, analysed, "inc-1")
        assert [(r.status, r.high_image) for r in new] == [("error", f"{NAME}/10x/10x-3.tif")]
        assert str(analysed) not in (new[0].reason or "")
        assert _run(run_sample_incremental, analysed, "inc-2") == []

    def test_a_new_image_sharing_a_stem_cannot_overwrite_an_existing_crop(self, analysed):
        crops = {p: p.read_bytes() for p in (analysed / "output").rglob("crops/*")}
        _add(analysed, "10x/10x-1.png")
        new = _run(run_sample_incremental, analysed, "inc-1")
        assert [r.status for r in new] == ["error"] and "10x-1" in new[0].reason
        assert {p: p.read_bytes() for p in (analysed / "output").rglob("crops/*")} == crops

    def test_a_failed_write_leaves_every_existing_manifest_intact(self, analysed, monkeypatch):
        import magniprep.manifest as manifest
        before = _manifests(analysed)

        def broken_replace(src, dst):
            raise OSError("disk full")

        monkeypatch.setattr(manifest.os, "replace", broken_replace)
        _add(analysed, "10x/10x-3.tif")
        with pytest.raises(OSError):
            _run(run_sample_incremental, analysed, "inc-1")
        assert _manifests(analysed) == before
        assert not list((analysed / "output").rglob("*.tmp"))
