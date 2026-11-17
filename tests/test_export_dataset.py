"""Tests for magniprep.export_dataset: build a publishable release folder.

Built on tiny synthetic images so the full path (manifests + decisions ->
copied files + pairs.jsonl + dataset card) runs in milliseconds. The
privacy test matters most: once collaborators use the hosted review app,
decisions carry their email addresses, which must never reach a release.
"""
import json

import cv2
import numpy as np
import pytest

from magniprep.export_dataset import export_dataset
from magniprep.geometry import CropBox
from magniprep.manifest import ManifestRecord, write_manifest_json
from magniprep.review_store import compute_pair_key, load_review_queue, save_review

REVIEWER_EMAIL = "ana@lab.org"
LICENSE_ID = "cc-by-4.0"


def _texture(shape, seed):
    rng = np.random.default_rng(seed)
    noise = rng.random(shape).astype(np.float32)
    smooth = cv2.GaussianBlur(noise, (0, 0), 3)
    return (128 + 40 * (smooth - smooth.mean()) / smooth.std()).clip(0, 255).astype(np.uint8)


def _write_image(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), array)


def _record(tmp_path, name, *, status="skipped_low_confidence", crop=True, intended_box=None):
    crop_path = tmp_path / "output" / "Sample" / "5x_to_10x" / "crops" / f"{name}__crop_from_5x.tif"
    return ManifestRecord(
        sample="Sample", low_mag=5, high_mag=10,
        low_image="Sample/5x.tif", high_image=f"Sample/10x/{name}.tif",
        pair_kind="adjacent", status=status,
        crop_box=None if status == "excluded_input" else CropBox(x_min=0, y_min=0, x_max=63, y_max=47),
        scale=0.5, confidence=None, confidence_threshold_used=None, registration_method="manual_anchor",
        chain_hops=(), chain_intermediate_images=(), reason=None,
        output_crop_path=str(crop_path) if crop else None, run_id="run1", pipeline_version="0.1.0",
        intended_box=intended_box,
    )


@pytest.fixture
def release(tmp_path):
    """Four records: good (accepted then re-decided), unrelated crop
    (regenerate), padded crop (accepted), and a '!'-excluded capture."""
    input_root = tmp_path / "input"
    output_root = tmp_path / "output"
    decisions_path = tmp_path / "reviews" / "decisions.jsonl"

    _write_image(input_root / "Sample" / "5x.tif", _texture((96, 128), 0))
    (input_root / "Sample" / "5x.tif:Zone.Identifier").write_text("[ZoneTransfer]\nZoneId=3\n")
    highs = {"good": _texture((96, 128), 1), "unrelated": _texture((96, 128), 2),
             "padded": _texture((96, 128), 3), "!rejected": _texture((96, 128), 4)}
    for name, array in highs.items():
        _write_image(input_root / "Sample" / "10x" / f"{name}.tif", array)

    records = [
        _record(tmp_path, "good"),
        _record(tmp_path, "unrelated"),
        _record(tmp_path, "padded", intended_box=CropBox(x_min=-4, y_min=0, x_max=59, y_max=47)),
        _record(tmp_path, "!rejected", status="excluded_input", crop=False),
    ]
    write_manifest_json(records, output_root / "Sample" / "5x_to_10x" / "manifest.json")
    _write_image(tmp_path / "output" / "Sample" / "5x_to_10x" / "crops" / "good__crop_from_5x.tif",
                 cv2.resize(highs["good"], (64, 48), interpolation=cv2.INTER_AREA))
    _write_image(tmp_path / "output" / "Sample" / "5x_to_10x" / "crops" / "unrelated__crop_from_5x.tif",
                 _texture((48, 64), 99))
    _write_image(tmp_path / "output" / "Sample" / "5x_to_10x" / "crops" / "padded__crop_from_5x.tif",
                 cv2.resize(highs["padded"], (64, 48), interpolation=cv2.INTER_AREA))

    items = {i.high_image: i for i in load_review_queue(output_root)}
    save_review(decisions_path, items["Sample/10x/good.tif"], "regenerate", notes="first try, call me 555-0100",
                actor=REVIEWER_EMAIL)
    save_review(decisions_path, items["Sample/10x/good.tif"], "accept", notes="fixed", actor=REVIEWER_EMAIL)
    save_review(decisions_path, items["Sample/10x/unrelated.tif"], "regenerate", notes="x", actor="claude-code")
    save_review(decisions_path, items["Sample/10x/padded.tif"], "accept", actor="bob@lab.org")
    return {"input": input_root, "output": output_root, "decisions": decisions_path, "dest": tmp_path / "release"}


def _export(release, **overrides):
    kwargs = dict(
        output_root=release["output"], input_root=release["input"], decisions_path=release["decisions"],
        dest=release["dest"], license_id=LICENSE_ID, blur_sigma_low_px=0.0,
    )
    return export_dataset(**{**kwargs, **overrides})


def _rows(release):
    lines = (release["dest"] / "pairs.jsonl").read_text().splitlines()
    return {r["high_image"].split("/")[-1]: r for r in map(json.loads, lines)}


class TestPairsFile:
    def test_has_one_row_per_non_excluded_pair_carrying_its_latest_decision(self, release):
        _export(release)
        rows = _rows(release)
        assert set(rows) == {"good.tif", "unrelated.tif", "padded.tif"}
        assert rows["good.tif"]["decision"] == "accept"  # the later of two decisions wins
        assert rows["unrelated.tif"]["decision"] == "regenerate"
        assert rows["good.tif"]["pair_key"] == compute_pair_key("Sample", 5, 10, "Sample/10x/good.tif")

    def test_rows_point_at_files_that_exist_inside_the_release(self, release):
        _export(release)
        for row in _rows(release).values():
            assert (release["dest"] / row["low_image"]).is_file()
            assert (release["dest"] / row["high_image"]).is_file()
            assert (release["dest"] / row["crop_path"]).is_file()

    def test_flags_quality_without_dropping_any_pair(self, release):
        _export(release)
        rows = _rows(release)
        assert rows["good.tif"]["quality_flag"] == "ok"
        assert rows["good.tif"]["correlation"] > 0.9
        assert rows["unrelated.tif"]["quality_flag"] == "low_correlation"
        assert rows["padded.tif"]["quality_flag"] == "padded"
        assert rows["padded.tif"]["is_padded"] is True
        assert rows["padded.tif"]["correlation"] is None

    def test_a_pair_whose_crop_file_is_missing_is_kept_and_flagged(self, release):
        (release["output"].parent / "output" / "Sample" / "5x_to_10x" / "crops" / "good__crop_from_5x.tif").unlink()
        _export(release)
        row = _rows(release)["good.tif"]
        assert row["crop_path"] is None
        assert row["quality_flag"] == "no_crop"

    def test_quality_can_be_skipped_for_a_fast_export(self, release):
        _export(release, compute_quality=False)
        assert {r["quality_flag"] for r in _rows(release).values()} == {"unchecked", "padded"}


class TestCopiedFiles:
    def test_excluded_captures_and_windows_zone_sidecars_are_not_released(self, release):
        _export(release)
        names = {p.name for p in (release["dest"] / "raw").rglob("*") if p.is_file()}
        assert "!rejected.tif" not in names
        assert not any("Zone.Identifier" in n for n in names)
        assert {"5x.tif", "good.tif", "unrelated.tif", "padded.tif"} <= names


class TestPrivacy:
    def test_reviewer_identities_and_free_text_notes_never_reach_the_release(self, release):
        _export(release)
        text = "".join(p.read_text() for p in release["dest"].rglob("*") if p.suffix in {".jsonl", ".md"})
        assert REVIEWER_EMAIL not in text
        assert "bob@lab.org" not in text
        assert "555-0100" not in text

    def test_rows_say_only_whether_a_human_or_an_automated_pass_decided(self, release):
        _export(release)
        rows = _rows(release)
        assert rows["good.tif"]["reviewer_type"] == "human"
        assert rows["unrelated.tif"]["reviewer_type"] == "automated"


class TestDatasetCard:
    def test_card_states_the_license_and_warns_about_label_quality(self, release):
        _export(release)
        card = (release["dest"] / "README.md").read_text()
        assert f"license: {LICENSE_ID}" in card
        assert "low_correlation" in card
        assert "accept" in card


    def test_card_makes_pairs_jsonl_the_default_config_so_hub_loaders_see_the_table(self, release):
        # Without this, Hugging Face auto-detects the folder as a plain image
        # folder and load_dataset() returns the images alone, with none of the
        # pairing or decisions (verified against datasets 5.1.0).
        _export(release)
        card = (release["dest"] / "README.md").read_text()
        assert "configs:" in card
        assert "data_files: pairs.jsonl" in card

    def test_card_shows_how_to_load_the_repo_it_is_published_as(self, release):
        _export(release, repo_id="someone/magnisynth")
        card = (release["dest"] / "README.md").read_text()
        assert 'load_dataset("someone/magnisynth"' in card
        assert 'hf_hub_download("someone/magnisynth"' in card

    def test_the_release_loads_as_the_pairs_table_through_the_datasets_library(self, release):
        datasets = pytest.importorskip("datasets")
        _export(release)
        loaded = datasets.load_dataset(str(release["dest"]))["train"]
        assert loaded.num_rows == 3  # the three non-excluded pairs, not the image files
        assert {"pair_key", "decision", "quality_flag", "crop_path"} <= set(loaded.column_names)


    def test_publishing_with_no_license_is_explicit_and_the_card_says_rights_are_reserved(self, release):
        # "none" is a deliberate opt-in, never a default: a missing license
        # means all rights reserved, and the card must not imply otherwise.
        _export(release, license_id="none")
        card = (release["dest"] / "README.md").read_text()
        front_matter = card.split("---")[1]
        assert "license:" not in front_matter
        assert "No license has been granted" in card
        assert "all rights reserved" in card.lower()


class TestSafety:
    def test_refuses_to_write_into_a_non_empty_destination(self, release):
        release["dest"].mkdir()
        (release["dest"] / "keep.txt").write_text("x")
        with pytest.raises(FileExistsError):
            _export(release)
        assert (release["dest"] / "keep.txt").read_text() == "x"

    @pytest.mark.parametrize("blank", ["", "   "])
    def test_requires_an_explicit_license(self, release, blank):
        with pytest.raises(ValueError, match="license"):
            _export(release, license_id=blank)
        assert not release["dest"].exists()


class TestDecisionFreshness:
    """MagniGAN D1: a training bundle must tell a current accept from one
    made on an earlier run of the pair (labels.collect_labels uses the same
    reviewed_run_id == run_id rule), so the export carries both run ids."""

    def test_rows_carry_run_ids_and_a_current_decision_is_not_stale(self, release):
        _export(release)
        row = _rows(release)["good.tif"]
        assert row["run_id"] == "run1"
        assert row["reviewed_run_id"] == "run1"
        assert row["decision_stale"] is False

    def test_a_decision_made_on_an_earlier_run_is_stale(self, release):
        manifest = release["output"] / "Sample" / "5x_to_10x" / "manifest.json"
        data = json.loads(manifest.read_text())
        for record in data:
            record["run_id"] = "run2"
        manifest.write_text(json.dumps(data))
        _export(release)
        row = _rows(release)["good.tif"]
        assert row["run_id"] == "run2" and row["reviewed_run_id"] == "run1"
        assert row["decision_stale"] is True

    def test_an_undecided_pair_has_no_reviewed_run_and_is_not_stale(self, release):
        decisions = release["decisions"]
        key = compute_pair_key("Sample", 5, 10, "Sample/10x/unrelated.tif")
        kept = [line for line in decisions.read_text().splitlines() if json.loads(line)["pair_key"] != key]
        decisions.write_text("\n".join(kept) + "\n")
        _export(release)
        row = _rows(release)["unrelated.tif"]
        assert row["decision"] is None and row["reviewed_run_id"] is None and row["decision_stale"] is False
