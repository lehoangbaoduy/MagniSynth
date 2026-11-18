"""magnigan.evaluate (baseline mode): methods are scored on each fold's held-out
specimen only, on a fixed grid of fully-valid patches, with per-transition summaries
and the small-n warning (GAN-FR30 methods 1-3, GAN-FR31, E2, E3)."""
import csv
import json

import numpy as np
import pytest

from magnigan.bundle import build_bundle
from magnigan.evaluate import evaluate_methods, main, patch_grid
from tests.gan_fixtures import make_export

SPECS = ([{"sample": "A", "low_mag": 10, "high_mag": 20, "seed": s} for s in range(3)]
         + [{"sample": "B", "low_mag": 10, "high_mag": 20, "seed": 10 + s} for s in range(2)])


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("eval")
    make_export(root / "export", SPECS)
    build_bundle(root / "export", root / "bundle", scale=2)
    return root / "bundle"


def _rows(out):
    with open(out / "metrics.csv", newline="") as handle:
        return list(csv.DictReader(handle))


def test_only_held_out_pairs_are_scored(bundle, tmp_path):
    evaluate_methods(bundle, tmp_path, ["bicubic", "lanczos"], patch=32, patches_per_pair=2)
    splits = json.loads((bundle / "splits.json").read_text())
    tests = {f["name"]: set(f["test"]) for f in splits["folds"]}
    rows = _rows(tmp_path)
    assert rows
    for row in rows:
        assert row["pair_id"] in tests[row["fold"]]
    assert {r["method"] for r in rows} == {"bicubic", "lanczos"}


def test_summary_is_per_fold_transition_and_method_and_the_report_warns_on_small_n(bundle, tmp_path):
    evaluate_methods(bundle, tmp_path, ["bicubic"], patch=32, patches_per_pair=1)
    summary = json.loads((tmp_path / "summary.json").read_text())
    entry = summary["test=A"]["10x->20x"]["bicubic"]
    assert entry["pairs"] == 3 and {"psnr", "ssim"} <= set(entry)
    report = (tmp_path / "report.md").read_text()
    assert "10x->20x" in report and "small sample" in report.lower()


def test_patches_lie_inside_the_valid_mask_and_are_deterministic():
    import numpy as np
    mask = np.ones((64, 80), np.uint8)
    mask[:, :20] = 0
    a = patch_grid(mask, patch=16, count=4, scale=2)
    assert a == patch_grid(mask, patch=16, count=4, scale=2)
    for y, x in a:
        assert mask[y * 2:(y + 16) * 2, x * 2:(x + 16) * 2].all()


def test_a_model_method_needs_a_model_card(bundle, tmp_path):
    with pytest.raises(ValueError, match="model"):
        evaluate_methods(bundle, tmp_path, ["model"], patch=32, patches_per_pair=1)


def test_cli_runs_the_classical_baselines(bundle, tmp_path, capsys):
    assert main([str(bundle), str(tmp_path / "o"), "--methods", "bicubic", "--patch", "32", "--patches", "1"]) == 0
    assert (tmp_path / "o" / "report.md").is_file()


def _install_model(root, fold, scale=2):
    import torch

    from magnigan.model_card import ModelCard, write_model_card
    from magnigan.models import RRDBNet
    arch = {"name": "rrdbnet", "scale": scale, "num_feat": 8, "num_block": 1, "num_grow_ch": 4}
    folder = root / f"m-{fold}-{scale}".replace("=", "_")
    folder.mkdir(parents=True)
    torch.save(RRDBNet(scale=scale, num_feat=8, num_block=1, num_grow_ch=4).state_dict(), folder / "g.pt")
    write_model_card(folder, ModelCard(model_id=folder.name, arch=arch, scale=scale, transitions=[[10, 20]],
                                       layers=["FT"], fold=fold, metrics={}, git_commit="x"), folder / "g.pt")
    return folder


def test_a_fold_trained_model_is_scored_only_on_its_own_held_out_fold(bundle, tmp_path):
    # review M5: a model trained for fold test=A has seen B's pairs, so it must not be scored on test=B
    pytest.importorskip("torch")
    model = _install_model(tmp_path / "models", "test=A")
    evaluate_methods(bundle, tmp_path / "o", ["bicubic", "model:M"], patch=32, patches_per_pair=1,
                     model_dirs={"M": model})
    rows = _rows(tmp_path / "o")
    assert {r["fold"] for r in rows if r["method"] == "model:M"} == {"test=A"}
    assert {r["fold"] for r in rows if r["method"] == "bicubic"} == {"test=A", "test=B"}
    assert "trained on" in (tmp_path / "o" / "report.md").read_text()


def test_a_model_of_the_wrong_scale_is_refused_before_any_work(bundle, tmp_path):
    # review M6
    pytest.importorskip("torch")
    model = _install_model(tmp_path / "models", "none", scale=4)
    with pytest.raises(ValueError, match="x4"):
        evaluate_methods(bundle, tmp_path / "o", ["bicubic", "model:M"], patch=32, patches_per_pair=1,
                         model_dirs={"M": model})
    assert not (tmp_path / "o").exists()


# ---- phase 5: x4 chain mode, normalised metrics, FID/KID ----

def _x2_model(root):
    import torch

    from magnigan.model_card import ModelCard, write_model_card
    from magnigan.models import RRDBNet
    arch = {"name": "rrdbnet", "scale": 2, "num_feat": 8, "num_block": 1, "num_grow_ch": 4}
    folder = root / "x2"
    folder.mkdir(parents=True)
    torch.save(RRDBNet(scale=2, num_feat=8, num_block=1, num_grow_ch=4).state_dict(), folder / "g.pt")
    write_model_card(folder, ModelCard(model_id="x2", arch=arch, scale=2, transitions=[[10, 20]], layers=["L0"],
                                       fold="none", metrics={}, git_commit="x"), folder / "g.pt")
    return folder


@pytest.fixture(scope="module")
def bundle_x4(tmp_path_factory):
    root = tmp_path_factory.mktemp("eval4")
    make_export(root / "export", [{"sample": s, "low_mag": 5, "high_mag": 20, "seed": 30 + i}
                                  for i, s in enumerate(["A", "A", "B", "B"])], lr_shape=(48, 64))
    build_bundle(root / "export", root / "bundle", scale=4)
    return root / "bundle"


def test_chain_mode_applies_a_x2_model_twice_on_a_x4_bundle(bundle_x4, tmp_path):
    pytest.importorskip("torch")
    model = _x2_model(tmp_path / "models")
    evaluate_methods(bundle_x4, tmp_path / "o", ["bicubic", "chain:C"], patch=16, patches_per_pair=1,
                     model_dirs={"C": model})
    assert {r["method"] for r in _rows(tmp_path / "o")} == {"bicubic", "chain:C"}
    with pytest.raises(ValueError, match="x2"):
        evaluate_methods(bundle_x4, tmp_path / "o2", ["model:C"], patch=16, patches_per_pair=1, model_dirs={"C": model})


def test_rows_report_metrics_with_and_without_intensity_normalisation(bundle, tmp_path):
    evaluate_methods(bundle, tmp_path, ["bicubic"], patch=32, patches_per_pair=1)
    row = _rows(tmp_path)[0]
    assert {"psnr", "ssim", "psnr_norm", "ssim_norm"} <= set(row)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert "psnr_norm" in summary["test=A"]["10x->20x"]["bicubic"]


def test_fid_and_kid_are_added_with_an_injected_extractor(bundle, tmp_path):
    def extractor(patches):
        return np.stack([[p.mean(), p.std(), np.abs(np.diff(p.astype(float), axis=1)).mean()] for p in patches])

    evaluate_methods(bundle, tmp_path, ["bicubic", "lanczos"], patch=32, patches_per_pair=2, fid_extractor=extractor,
                     fid_min_patches=2)
    entry = json.loads((tmp_path / "summary.json").read_text())["test=A"]["10x->20x"]["bicubic"]
    assert entry["fid"] is not None and entry["kid"] is not None and entry["fid_patches"] >= 2


def test_fid_is_withheld_below_the_minimum_patch_count(bundle, tmp_path):
    """Review M2: a 2048-d covariance from a handful of patches is noise, not a measurement."""
    def extractor(patches):
        return np.stack([[p.mean(), p.std()] for p in patches])

    evaluate_methods(bundle, tmp_path, ["bicubic"], patch=32, patches_per_pair=2, fid_extractor=extractor)
    entry = json.loads((tmp_path / "summary.json").read_text())["test=A"]["10x->20x"]["bicubic"]
    assert entry["fid"] is None and entry["kid"] is None and entry["fid_patches"] < 20


def test_fid_compares_with_the_exposure_matched_real(bundle, tmp_path, monkeypatch):
    """Review M1: the distribution target is the HR mapped to the LR's exposure, like psnr_norm."""
    import magnigan.evaluate as ev
    monkeypatch.setattr(ev, "apply_intensity_map", lambda image, imap: np.zeros_like(image))
    seen = []

    def extractor(patches):
        seen.append([int(p.max()) for p in patches])
        return np.stack([[p.mean(), p.std()] for p in patches])

    ev.evaluate_methods(bundle, tmp_path, ["bicubic"], patch=32, patches_per_pair=2, fid_extractor=extractor,
                        fid_min_patches=2)
    reals = seen[1::2]
    assert reals and all(v == 0 for group in reals for v in group)
