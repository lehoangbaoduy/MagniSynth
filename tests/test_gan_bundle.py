"""magnigan.config + magnigan.bundle: from an export_dataset folder to a
training bundle (GAN-FR1-8; edge cases E1, E2, E3, E13, E14)."""
import hashlib
import json

import cv2
import numpy as np
import pytest

from magnigan import bundle as bundle_mod
from magnigan.bundle import build_bundle, main, select_rows
from magnigan.config import BundleConfig, Transition, load_bundle_config
from tests.gan_fixtures import export_row, fake_key, make_export


# ---------- config ----------

def test_default_transitions_and_scales():
    cfg = BundleConfig()
    assert cfg.transitions == (Transition(5, 10), Transition(10, 20), Transition(5, 20))
    assert cfg.transitions_for_scale(2) == (Transition(5, 10), Transition(10, 20))
    assert cfg.transitions_for_scale(4) == (Transition(5, 20),)
    assert Transition(5, 20).scale == 4


def test_a_40x_transition_is_config_only(tmp_path):
    path = tmp_path / "b.toml"
    path.write_text('transitions = [[5, 10], [10, 20], [5, 20], [20, 40]]\n')
    cfg = load_bundle_config(path)
    assert Transition(20, 40) in cfg.transitions_for_scale(2)


@pytest.mark.parametrize("pair", [(10, 15), (10, 10), (20, 10), (0, 10)])
def test_invalid_transitions_are_refused(pair):
    with pytest.raises(ValueError):
        Transition(*pair)


def test_toml_overrides_and_unknown_keys(tmp_path):
    path = tmp_path / "b.toml"
    path.write_text('small_n_warning = 3\nval_fraction = 0.3\n[alignment]\nmax_shift_lr_px = 4.0\n')
    cfg = load_bundle_config(path)
    assert cfg.small_n_warning == 3 and cfg.val_fraction == 0.3 and cfg.alignment.max_shift_lr_px == 4.0
    path.write_text('smal_n_warning = 3\n')
    with pytest.raises(ValueError, match="smal_n_warning"):
        load_bundle_config(path)


@pytest.mark.parametrize("toml, message", [
    ('exclude_quality_flags = "low_correlation"\n', "exclude_quality_flags"),   # review M3
    ('val_fraction = "0.2"\n', "val_fraction"),
    ('small_n_warning = 2.5\n', "small_n_warning"),
    ('[alignment]\necc_iterations = 1.5\n', "ecc_iterations"),
    ('[alignment]\necc_iterations = 0\n', "ecc_iterations"),
    ('[alignment]\nmin_ncc_after = 1.5\n', "min_ncc_after"),
    ('[alignment]\nmax_shift_lr_px = -1.0\n', "max_shift_lr_px"),
    ('transitions = [[5, 10, 20]]\n', "transitions"),
])
def test_wrongly_typed_or_out_of_range_values_are_refused_with_the_key_named(tmp_path, toml, message):
    path = tmp_path / "b.toml"
    path.write_text(toml)
    with pytest.raises(ValueError, match=message):
        load_bundle_config(path)


def test_shipped_default_toml_matches_the_dataclass_defaults():
    assert load_bundle_config(bundle_mod.DEFAULT_CONFIG_PATH) == BundleConfig()


# ---------- selection (GAN-FR2, GAN-FR4) ----------

def _row(key, **kw):
    return export_row(key, "S", kw.pop("low", 10), kw.pop("high", 20), "crops/c.png", "raw/h.png", **kw)


def test_selection_keeps_only_current_unpadded_accepted_pairs_and_explains_every_exclusion():
    rows = [
        _row("ok"),
        _row("regen", decision="regenerate"),
        _row("undecided", decision=None),
        _row("stale", decision_stale=True),
        _row("padded", is_padded=True),
        _row("lowcorr", quality_flag="low_correlation"),
        _row("x4", low=5, high=20),
        {**_row("nocrop"), "crop_path": None},
    ]
    selected, excluded = select_rows(rows, BundleConfig(), scale=2)
    assert [r["pair_key"] for r in selected] == ["ok"]
    assert {e["pair_key"]: e["reason"] for e in excluded} == {
        "regen": "not_accepted", "undecided": "not_accepted", "stale": "stale_decision",
        "padded": "padded", "lowcorr": "quality_low_correlation", "x4": "transition_not_in_bundle",
        "nocrop": "no_crop",
    }


def test_weak_correlation_is_kept_by_default():
    selected, _ = select_rows([_row("weak", quality_flag="weak_correlation")], BundleConfig(), scale=2)
    assert len(selected) == 1


def test_an_export_without_freshness_fields_is_refused():
    row = _row("old")
    del row["decision_stale"]
    with pytest.raises(ValueError, match="re-export"):
        select_rows([row], BundleConfig(), scale=2)


# ---------- building ----------

SPECS = (
    [{"sample": "Honeybee", "low_mag": 10, "high_mag": 20, "seed": s, "shift_lr": (0.4, -0.6)} for s in range(4)]
    + [{"sample": "Hydrilla", "low_mag": 10, "high_mag": 20, "seed": 10 + s} for s in range(2)]
    + [{"sample": "Honeybee", "low_mag": 5, "high_mag": 10, "seed": 20}]
    + [{"sample": "Honeybee", "low_mag": 5, "high_mag": 10, "seed": 21, "unrelated": True}]
    + [{"sample": "Hydrilla", "low_mag": 10, "high_mag": 20, "seed": 22, "shape_mismatch": True}]
    + [{"sample": "Hydrilla", "low_mag": 5, "high_mag": 20, "seed": 23}]
)


@pytest.fixture
def export(tmp_path):
    root = tmp_path / "export"
    rows = make_export(root, SPECS)
    return root, rows


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_builds_a_bundle_with_pairs_images_stats_and_splits(export, tmp_path):
    root, rows = export
    dest = tmp_path / "bundle_x2"
    summary = build_bundle(root, dest, scale=2)
    pairs = _read_jsonl(dest / "pairs.jsonl")
    assert summary.pairs == len(pairs) == 7  # 4 + 2 + 1 good x2 pairs
    for p in pairs:
        lr = cv2.imread(str(dest / p["lr"]), cv2.IMREAD_UNCHANGED)
        hr = cv2.imread(str(dest / p["hr"]), cv2.IMREAD_UNCHANGED)
        mask = cv2.imread(str(dest / p["mask"]), cv2.IMREAD_UNCHANGED)
        assert hr.shape == (lr.shape[0] * 2, lr.shape[1] * 2) == mask.shape
        assert lr.dtype == hr.dtype == np.uint8
        assert p["scale"] == 2 and p["transition"] in ([10, 20], [5, 10])
        assert p["alignment"]["ok"] is True
        assert set(p["intensity"]) >= {"method"}
        assert p["specimen"] in {"Honeybee", "Hydrilla"}
        assert len(p["position"]) == 2
    stats = json.loads((dest / "stats.json").read_text())
    assert stats["counts"]["10x->20x"] == {"Honeybee": 4, "Hydrilla": 2}
    assert stats["counts"]["5x->10x"] == {"Honeybee": 1}
    assert (dest / "splits.json").is_file()


def test_the_lr_is_written_pixel_identical_to_the_exported_crop(export, tmp_path):
    root, rows = export
    dest = tmp_path / "b"
    build_bundle(root, dest, scale=2)
    by_key = {r["pair_key"]: r for r in rows}
    for p in _read_jsonl(dest / "pairs.jsonl"):
        original = cv2.imread(str(root / by_key[p["pair_key"]]["crop_path"]), cv2.IMREAD_UNCHANGED)
        np.testing.assert_array_equal(cv2.imread(str(dest / p["lr"]), cv2.IMREAD_UNCHANGED), original)


def test_alignment_failures_and_shape_mismatches_are_excluded_with_reasons(export, tmp_path):
    root, rows = export
    dest = tmp_path / "b"
    build_bundle(root, dest, scale=2)
    stats = json.loads((dest / "stats.json").read_text())
    reasons = {e["pair_key"]: e["reason"] for e in stats["excluded"]}
    assert reasons[fake_key(7)].startswith("alignment_")       # the unrelated pair (E1)
    assert reasons[fake_key(8)] == "shape_mismatch"
    assert reasons[fake_key(9)] == "transition_not_in_bundle"  # the x4 pair is for the x4 bundle
    rejected = [e for e in stats["excluded"] if e["reason"].startswith("alignment_")]
    assert all("ncc_after" in e for e in rejected)          # metrics travel with the rejection


def test_small_n_and_single_specimen_transitions_are_warned_about(export, tmp_path):
    root, _ = export
    dest = tmp_path / "b"
    build_bundle(root, dest, scale=2)
    stats = json.loads((dest / "stats.json").read_text())
    assert any("5x->10x" in w and "1 pair" in w for w in stats["warnings"])           # E2
    assert stats["loso_available"] == {"10x->20x": True, "5x->10x": False}           # E3
    assert any("5x->10x" in w and "leave-one-specimen-out" in w for w in stats["warnings"])


def test_splits_are_leave_one_specimen_out_and_leak_free(export, tmp_path):
    root, _ = export
    dest = tmp_path / "b"
    build_bundle(root, dest, scale=2)
    splits = json.loads((dest / "splits.json").read_text())
    specimen_of = {p["id"]: p["specimen"] for p in _read_jsonl(dest / "pairs.jsonl")}
    assert [f["test_specimen"] for f in splits["folds"]] == ["Honeybee", "Hydrilla"]
    for f in splits["folds"]:
        assert {specimen_of[i] for i in f["train"] + f["val"]}.isdisjoint({f["test_specimen"]})
    assert splits["final"]["test"] == []


def test_x4_bundle_takes_only_the_x4_transition(export, tmp_path):
    root, _ = export
    dest = tmp_path / "b4"
    summary = build_bundle(root, dest, scale=4)
    pairs = _read_jsonl(dest / "pairs.jsonl")
    assert summary.pairs == 1 and pairs[0]["transition"] == [5, 20]
    lr = cv2.imread(str(dest / pairs[0]["lr"]), cv2.IMREAD_UNCHANGED)
    assert cv2.imread(str(dest / pairs[0]["hr"]), cv2.IMREAD_UNCHANGED).shape == (lr.shape[0] * 4, lr.shape[1] * 4)


def test_provenance_records_input_hashes_and_config(export, tmp_path):
    root, _ = export
    dest = tmp_path / "b"
    build_bundle(root, dest, scale=2)
    prov = json.loads((dest / "stats.json").read_text())["provenance"]
    pairs_sha = hashlib.sha256((root / "pairs.jsonl").read_bytes()).hexdigest()
    assert prov["export_pairs_sha256"] == pairs_sha
    assert prov["config"]["small_n_warning"] == 10
    assert all(len(v) == 64 for v in prov["inputs_sha256"].values())


def test_building_twice_gives_identical_pairs(export, tmp_path):
    root, _ = export
    build_bundle(root, tmp_path / "a", scale=2)
    build_bundle(root, tmp_path / "b", scale=2)
    assert (tmp_path / "a" / "pairs.jsonl").read_text() == (tmp_path / "b" / "pairs.jsonl").read_text()
    assert (tmp_path / "a" / "splits.json").read_text() == (tmp_path / "b" / "splits.json").read_text()


def test_refuses_a_non_empty_destination(export, tmp_path):
    root, _ = export
    dest = tmp_path / "b"
    dest.mkdir()
    (dest / "x").write_text("keep me")
    with pytest.raises(FileExistsError):
        build_bundle(root, dest, scale=2)
    assert (dest / "x").read_text() == "keep me"


def test_a_failure_mid_build_leaves_no_destination_and_no_temp(export, tmp_path, monkeypatch):
    root, _ = export
    dest = tmp_path / "b"

    def boom(*a, **k):
        raise RuntimeError("disk full")

    monkeypatch.setattr(bundle_mod, "refine_alignment", boom)
    with pytest.raises(RuntimeError):
        build_bundle(root, dest, scale=2)
    assert not dest.exists()
    assert [p.name for p in tmp_path.iterdir()] == ["export"]


def test_a_third_specimen_joins_the_folds(tmp_path):
    root = tmp_path / "export"
    make_export(root, [{"sample": s, "low_mag": 10, "high_mag": 20, "seed": i} for i, s in enumerate("ABC")])
    build_bundle(root, tmp_path / "b", scale=2)
    splits = json.loads((tmp_path / "b" / "splits.json").read_text())
    assert [f["test_specimen"] for f in splits["folds"]] == ["A", "B", "C"]   # E13


# ---- review M1: an export is shared data; never trust its paths or keys

@pytest.mark.parametrize("field, value, reason", [
    ("pair_key", "../../../outside", "invalid_pair_key"),
    ("pair_key", "ABC", "invalid_pair_key"),
    ("crop_path", "../../outside.png", "unsafe_path"),
    ("crop_path", "/etc/passwd", "unsafe_path"),
    ("high_image", "../escape.png", "unsafe_path"),
])
def test_a_crafted_export_row_is_excluded_and_nothing_is_written_outside(tmp_path, field, value, reason):
    root = tmp_path / "export"
    rows = make_export(root, [{"sample": "A", "low_mag": 10, "high_mag": 20, "seed": 1}])
    rows[0][field] = value
    (root / "pairs.jsonl").write_text(json.dumps(rows[0]) + "\n")
    before = sorted(p for p in tmp_path.rglob("*"))
    dest = tmp_path / "b"
    summary = build_bundle(root, dest, scale=2)
    stats = json.loads((dest / "stats.json").read_text())
    assert summary.pairs == 0
    assert [e["reason"] for e in stats["excluded"]] == [reason]
    created = sorted(set(p for p in tmp_path.rglob("*")) - set(before))
    assert all(p == dest or dest in p.parents for p in created)


def test_an_unreadable_image_is_excluded_with_a_reason(export, tmp_path):
    root, rows = export
    (root / rows[0]["crop_path"]).write_bytes(b"not an image")
    build_bundle(root, tmp_path / "b", scale=2)
    reasons = {e["pair_key"]: e["reason"] for e in json.loads((tmp_path / "b" / "stats.json").read_text())["excluded"]}
    assert reasons[rows[0]["pair_key"]] == "unreadable"


def test_stale_and_padded_pairs_never_reach_the_bundle_end_to_end(tmp_path):
    root = tmp_path / "export"
    make_export(root, [
        {"sample": "A", "low_mag": 10, "high_mag": 20, "seed": 1, "row": {"decision_stale": True}},
        {"sample": "A", "low_mag": 10, "high_mag": 20, "seed": 2, "row": {"is_padded": True}},
        {"sample": "A", "low_mag": 10, "high_mag": 20, "seed": 3},
    ])
    build_bundle(root, tmp_path / "b", scale=2)
    assert [p["pair_key"] for p in _read_jsonl(tmp_path / "b" / "pairs.jsonl")] == [fake_key(2)]


def test_a_histogram_bundle_stores_a_lut(export, tmp_path):
    root, _ = export
    build_bundle(root, tmp_path / "b", scale=2, cfg=BundleConfig(intensity_method="histogram"))
    for p in _read_jsonl(tmp_path / "b" / "pairs.jsonl"):
        assert p["intensity"]["method"] == "histogram" and len(p["intensity"]["lut"]) == 256


def test_a_scale_with_no_configured_transition_is_refused(export, tmp_path):
    root, _ = export
    with pytest.raises(ValueError, match="scale 3"):
        build_bundle(root, tmp_path / "b", scale=3)
    assert not (tmp_path / "b").exists()


def test_bundle_pairs_record_both_source_images(export, tmp_path):
    root, rows = export
    build_bundle(root, tmp_path / "b", scale=2)
    by_key = {r["pair_key"]: r for r in rows}
    for p in _read_jsonl(tmp_path / "b" / "pairs.jsonl"):
        assert p["source"]["low_image"] == by_key[p["pair_key"]]["low_image"]
        assert p["source"]["high_image"] == by_key[p["pair_key"]]["high_image"]


def test_cli(export, tmp_path, capsys):
    root, _ = export
    dest = tmp_path / "cli"
    assert main([str(root), str(dest), "--scale", "2"]) == 0
    out = capsys.readouterr().out
    assert "7 pairs" in out and "excluded" in out
    assert (dest / "pairs.jsonl").is_file()
