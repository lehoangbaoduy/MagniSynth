"""Tests for the read-only object status CLI (upload_features_PRD UP-FR34)."""
import json

import cv2
import numpy as np

from magniprep.geometry import CropBox
from magniprep.manifest import ManifestRecord, write_manifest_json
from magniprep.object_status import main


def _image(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), np.full((20, 20), 100, dtype=np.uint8))


def _snapshot(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _setup(tmp_path):
    inp, out = tmp_path / "in", tmp_path / "out"
    _image(inp / "Analysed" / "5x.bmp")
    _image(inp / "Analysed" / "10x images" / "10x_1.bmp")
    _image(inp / "Analysed" / "10x images" / "10x_new.bmp")
    _image(inp / "Fresh" / "5x.bmp")
    _image(inp / "Fresh" / "10x images" / "10x_1.bmp")
    (inp / "Empty").mkdir()
    (inp / ".hidden").mkdir()
    write_manifest_json([ManifestRecord(
        sample="Analysed", low_mag=5, high_mag=10, low_image="Analysed/5x.bmp",
        high_image="Analysed/10x images/10x_1.bmp", pair_kind="adjacent", status="skipped_low_confidence",
        crop_box=CropBox(0, 0, 9, 9), scale=0.5, confidence=1.0, confidence_threshold_used=None,
        registration_method="pyramid_ncc", chain_hops=(), chain_intermediate_images=(), reason=None,
        output_crop_path=None, run_id="r1", pipeline_version="0.1.0",
    )], out / "Analysed" / "5x_to_10x" / "manifest.json")
    return inp, out


def test_json_lists_every_top_level_object_with_state(tmp_path, capsys):
    inp, out = _setup(tmp_path)
    assert main([str(out), str(inp), "--json"]) == 0
    rows = {row["name"]: row for row in json.loads(capsys.readouterr().out)}
    assert set(rows) == {"Analysed", "Empty", "Fresh"}  # hidden folders skipped
    assert rows["Analysed"]["state"] == "new_images"
    assert rows["Analysed"]["new_count"] == 1
    assert rows["Analysed"]["new_images"] == ["Analysed/10x images/10x_new.bmp"]
    assert rows["Fresh"]["state"] == "awaiting_analysis"
    assert rows["Empty"]["state"] == "incomplete"
    assert rows["Empty"]["first_problem"]


def test_text_output_names_each_object(tmp_path, capsys):
    inp, out = _setup(tmp_path)
    assert main([str(out), str(inp)]) == 0
    text = capsys.readouterr().out
    assert "Analysed" in text and "new_images" in text and "Fresh" in text


def test_is_read_only(tmp_path):
    inp, out = _setup(tmp_path)
    before = (_snapshot(inp), _snapshot(out))
    main([str(out), str(inp), "--json"])
    assert (_snapshot(inp), _snapshot(out)) == before


def test_missing_input_root_is_an_error_exit(tmp_path, capsys):
    assert main([str(tmp_path / "out"), str(tmp_path / "nope")]) == 2
    assert "not a folder" in capsys.readouterr().err


def test_one_bad_folder_does_not_abort_the_listing(tmp_path, capsys):
    # Code review UP-1: a symlink leading outside the root crashed the whole CLI.
    inp, out = _setup(tmp_path)
    outside = tmp_path / "elsewhere"
    _image(outside / "5x.bmp")
    (inp / "Esc").symlink_to(outside, target_is_directory=True)
    assert main([str(out), str(inp), "--json"]) == 0
    rows = {row["name"]: row for row in json.loads(capsys.readouterr().out)}
    assert "Esc" not in rows  # leads outside the data root: not an object here
    assert rows["Fresh"]["state"] == "awaiting_analysis"


def test_an_object_that_fails_is_reported_as_an_error_row(tmp_path, capsys, monkeypatch):
    inp, out = _setup(tmp_path)
    import magniprep.object_status as cli

    real = cli.object_status

    def boom(input_root, output_root, name):
        if name == "Fresh":
            raise OSError("disk went away")
        return real(input_root, output_root, name)

    monkeypatch.setattr(cli, "object_status", boom)
    assert main([str(out), str(inp), "--json"]) == 0
    rows = {row["name"]: row for row in json.loads(capsys.readouterr().out)}
    assert rows["Fresh"]["state"] == "error" and "disk went away" in rows["Fresh"]["first_problem"]
    assert rows["Analysed"]["state"] == "new_images"
