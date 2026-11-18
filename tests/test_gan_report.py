"""magnigan.report: ablation tables and the GAN-FR32 success check, computed only from the
evaluation summaries given (no numbers invented) (GAN-FR32, GAN-FR34, PRD §11)."""
import json

import pytest

from magnigan.report import build_report, success_check


def _entry(psnr, lpips, fid, pairs=12):
    return {"pairs": pairs, "patches": pairs * 4, "psnr": psnr, "ssim": 0.5, "psnr_norm": psnr + 1,
            "ssim_norm": 0.55, "lpips": lpips, "fid": fid, "kid": None if fid is None else fid / 100}


def _summary(gan_lpips=0.20, gan_fid=30.0, l1_lpips=0.19, pairs=12):
    by_method = {"bicubic": _entry(24.0, 0.40, 80.0, pairs), "model:NOGAN": _entry(25.5, 0.30, 60.0, pairs),
                 "model:GAN": _entry(25.0, gan_lpips, gan_fid, pairs), "model:L0FT": _entry(24.8, 0.25, 45.0, pairs),
                 "model:L0L1FT": _entry(25.0, l1_lpips, 40.0, pairs)}
    return {"test=A": {"10x->20x": by_method}, "test=B": {"10x->20x": by_method}}


ROLES = {"bicubic": "bicubic", "no_gan": "model:NOGAN", "gan": "model:GAN"}


def test_success_requires_beating_bicubic_and_no_gan_on_perceptual_metrics():
    check = success_check(_summary()["test=A"]["10x->20x"], ROLES)
    assert check["beats_bicubic"] is True and check["beats_no_gan"] is True
    assert check["psnr_drop_vs_no_gan"] == pytest.approx(0.5)
    worse = success_check(_summary(gan_lpips=0.35)["test=A"]["10x->20x"], ROLES)
    assert worse["beats_no_gan"] is False


def test_missing_metrics_give_unknown_not_a_pass():
    s = _summary(gan_fid=None)["test=A"]["10x->20x"]
    s = {k: {**v, "lpips": None} for k, v in s.items()}
    check = success_check(s, ROLES)
    assert check["beats_bicubic"] is None and "not computed" in check["note"]


def test_report_states_the_pretraining_hypothesis_and_small_samples(tmp_path):
    (tmp_path / "e1").mkdir()
    (tmp_path / "e1" / "summary.json").write_text(json.dumps(_summary()))
    build_report([tmp_path / "e1"], tmp_path / "out", ROLES, ablation=("model:L0FT", "model:L0L1FT"))
    md = (tmp_path / "out" / "report.md").read_text()
    assert "supported" in md and "GAN-FR32" in md and "| model:GAN |" in md
    html = (tmp_path / "out" / "report.html").read_text()
    assert html.startswith("<!doctype html>") and "<table" in html
    (tmp_path / "e2").mkdir()
    (tmp_path / "e2" / "summary.json").write_text(json.dumps(_summary(l1_lpips=0.30, pairs=3)))
    build_report([tmp_path / "e2"], tmp_path / "out2", ROLES, ablation=("model:L0FT", "model:L0L1FT"))
    md2 = (tmp_path / "out2" / "report.md").read_text()
    assert "not supported" in md2 and "small sample" in md2.lower()


def test_html_escapes_method_names(tmp_path):
    summary = {"test=A": {"10x->20x": {"<script>": _entry(1, 0.1, 1.0), **_summary()["test=A"]["10x->20x"]}}}
    (tmp_path / "e").mkdir()
    (tmp_path / "e" / "summary.json").write_text(json.dumps(summary))
    build_report([tmp_path / "e"], tmp_path / "out", ROLES)
    assert "<script>" not in (tmp_path / "out" / "report.html").read_text()


def test_a_definite_loss_is_a_fail_even_if_another_metric_is_missing():
    """Review L5: losing to bicubic is a fail whatever the no-GAN comparison says."""
    s = _summary(gan_lpips=0.45)["test=A"]["10x->20x"]
    s = {k: ({**v, "lpips": None} if k == "model:NOGAN" else v) for k, v in s.items()}
    check = success_check(s, ROLES)
    assert check["beats_bicubic"] is False and check["beats_no_gan"] is None and check["passed"] is False


def test_normalised_lpips_is_preferred_when_present():
    s = _summary()["test=A"]["10x->20x"]
    s = {k: {**v, "lpips_norm": 0.9 if k == "model:GAN" else 0.1} for k, v in s.items()}
    assert success_check(s, ROLES)["beats_bicubic"] is False


def test_ablation_with_a_fold_missing_a_method_is_unknown(tmp_path):
    """Review M3: PRD §11 needs both folds; one evaluated fold cannot make it supported."""
    summary = _summary()
    del summary["test=B"]["10x->20x"]["model:L0L1FT"]
    (tmp_path / "e").mkdir()
    (tmp_path / "e" / "summary.json").write_text(json.dumps(summary))
    build_report([tmp_path / "e"], tmp_path / "out", ROLES, ablation=("model:L0FT", "model:L0L1FT"))
    md = (tmp_path / "out" / "report.md").read_text()
    assert "hypothesis is unknown" in md


def test_missing_summary_is_named(tmp_path):
    with pytest.raises(FileNotFoundError, match="summary.json"):
        build_report([tmp_path / "nothing"], tmp_path / "out", ROLES)


def test_failure_cases_skip_non_finite_rows(tmp_path):
    (tmp_path / "e").mkdir()
    (tmp_path / "e" / "summary.json").write_text(json.dumps(_summary()))
    rows = ["fold,transition,specimen,pair_id,method,patch,y,x,psnr,ssim,psnr_norm,ssim_norm,lpips,shift_dx,shift_dy",
            "test=A,10x->20x,A,p1,model:GAN,0,0,0,nan,0.1,,,,0,0",
            "test=A,10x->20x,A,p2,model:GAN,0,0,0,12.5,0.1,,,,0,0"]
    (tmp_path / "e" / "metrics.csv").write_text("\n".join(rows) + "\n")
    build_report([tmp_path / "e"], tmp_path / "out", ROLES)
    md = (tmp_path / "out" / "report.md").read_text()
    assert "| p2 |" in md and "| p1 |" not in md
