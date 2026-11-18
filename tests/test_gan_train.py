"""magnigan.train / checkpoint / train_config: tiny CPU smoke runs that prove the code,
not model quality (master prompt: smoke runs are labelled as such). Covers stages,
deterministic resume, corrupted checkpoints, stop signals, export and shard data
(GAN-FR24-29, edge cases E11, E12)."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from magnigan import checkpoint as ck  # noqa: E402
from magnigan.bundle import build_bundle  # noqa: E402
from magnigan.model_card import load_generator  # noqa: E402
from magnigan.shards import ShardManifest, write_shard  # noqa: E402
from magnigan.train import Trainer, main  # noqa: E402
from magnigan.train_config import TrainConfig, load_train_config  # noqa: E402
from tests.gan_fixtures import make_export, texture  # noqa: E402
from tests.test_gan_losses import FakeExtractor  # noqa: E402

TINY = {"name": "rrdbnet", "scale": 2, "num_feat": 8, "num_block": 1, "num_grow_ch": 4}


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("tr")
    make_export(root / "export", [{"sample": s, "low_mag": 10, "high_mag": 20, "seed": i}
                                  for i, s in enumerate(["A", "A", "A", "B", "B"])])
    build_bundle(root / "export", root / "bundle", scale=2)
    return root / "bundle"


def _cfg(bundle, **kw):
    base = dict(name="smoke", stage="psnr", scale=2, arch=TINY, init="none", data="bundle", bundle=str(bundle),
                fold="test=B", shards="", calibration="", transition="10x->20x", patch_lr=16, batch_size=2,
                total_steps=4, lr_g=1e-3, lr_d=1e-3, betas=[0.9, 0.99], milestones=[100], lr_gamma=0.5,
                w_pixel=1.0, w_perceptual=0.0, w_gan=0.0, w_contextual=0.0, perceptual_layers={"a": 1.0, "b": 1.0},
                ema_decay=0.9, amp="none", checkpoint_every=2, keep_checkpoints=3, val_every=2, val_crops=2,
                log_every=1, image_every=2, seed=0, intensity_normalise=True, augment=True, freeze_blocks=0)
    return TrainConfig(**{**base, **kw})


def _trainer(cfg, run_dir):
    return Trainer(cfg, run_dir, device=torch.device("cpu"), extractor=FakeExtractor())


def test_psnr_stage_smoke_run_logs_validates_and_checkpoints(bundle, tmp_path):
    result = _trainer(_cfg(bundle), tmp_path / "run").run()
    assert result == {"step": 4, "stopped_early": False}
    log = [json.loads(line) for line in (tmp_path / "run" / "log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in log] == [1, 2, 3, 4] and all(np.isfinite(r["loss"]) for r in log)
    val = [json.loads(line) for line in (tmp_path / "run" / "val.jsonl").read_text().splitlines()]
    assert [v["step"] for v in val] == [2, 4] and all("psnr" in v for v in val)
    assert sorted(p.name for p in (tmp_path / "run").glob("ckpt-*.pt")) == ["ckpt-00000002.pt", "ckpt-00000004.pt"]
    assert list((tmp_path / "run" / "images").glob("*.png"))
    assert (tmp_path / "run" / "DONE").is_file()


def _ema(run_dir):
    _, payload = ck.latest_valid(run_dir)
    return payload["generator_ema"]


def test_an_interrupted_run_resumes_to_exactly_the_same_weights(bundle, tmp_path):
    _trainer(_cfg(bundle, total_steps=6), tmp_path / "straight").run()
    _trainer(_cfg(bundle, total_steps=4), tmp_path / "split").run()
    (tmp_path / "split" / "DONE").unlink()
    result = _trainer(_cfg(bundle, total_steps=6), tmp_path / "split").run()
    assert result["step"] == 6
    a, b = _ema(tmp_path / "straight"), _ema(tmp_path / "split")
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_a_corrupted_latest_checkpoint_is_skipped(bundle, tmp_path):
    run = tmp_path / "run"
    _trainer(_cfg(bundle), run).run()
    latest = run / "ckpt-00000004.pt"
    latest.write_bytes(latest.read_bytes()[:100])
    step, _ = ck.latest_valid(run)
    assert step == 2


def test_checkpoints_are_pruned_and_loaded_without_pickle(bundle, tmp_path):
    run = tmp_path / "run"
    _trainer(_cfg(bundle, total_steps=10, checkpoint_every=2, keep_checkpoints=2, val_every=100,
                  image_every=100), run).run()
    assert sorted(p.name for p in run.glob("ckpt-*.pt")) == ["ckpt-00000008.pt", "ckpt-00000010.pt"]
    assert all((run / f"{p.name}.sha256").is_file() for p in run.glob("ckpt-*.pt"))


def test_a_stop_request_saves_a_checkpoint_and_the_next_job_continues(bundle, tmp_path):
    run = tmp_path / "run"
    trainer = _trainer(_cfg(bundle, total_steps=8, checkpoint_every=100), run)
    trainer.after_step = lambda step: trainer.request_stop() if step == 3 else None
    assert trainer.run() == {"step": 3, "stopped_early": True}
    assert (run / "ckpt-00000003.pt").is_file() and not (run / "DONE").exists()
    assert _trainer(_cfg(bundle, total_steps=8, checkpoint_every=100), run).run()["step"] == 8


def test_gan_stage_trains_a_discriminator(bundle, tmp_path):
    run = tmp_path / "run"
    _trainer(_cfg(bundle, stage="gan", w_perceptual=1.0, w_gan=0.1, total_steps=2), run).run()
    _, payload = ck.latest_valid(run)
    assert payload["discriminator"] is not None
    log = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    assert {"loss_d", "loss_gan", "loss_perceptual"} <= set(log[-1])


def test_export_writes_a_loadable_model_card(bundle, tmp_path):
    run = tmp_path / "run"
    _trainer(_cfg(bundle), run).run()
    assert main(["export", str(run), str(tmp_path / "models"), "--model-id", "smoke-x2-testB",
                 "--layers", "L0,FT"]) == 0
    net, card = load_generator(tmp_path / "models" / "smoke-x2-testB")
    assert card.fold == "test=B" and card.layers == ["L0", "FT"] and card.scale == 2
    assert "psnr" in card.metrics and card.provenance["run_config"]["name"] == "smoke"


def test_init_from_an_installed_model(bundle, tmp_path):
    first = tmp_path / "first"
    _trainer(_cfg(bundle), first).run()
    main(["export", str(first), str(tmp_path / "models"), "--model-id", "base", "--layers", "FT"])
    cfg = _cfg(bundle, init=f"model:{tmp_path / 'models' / 'base'}", total_steps=1)
    trainer = _trainer(cfg, tmp_path / "second")
    base, _ = load_generator(tmp_path / "models" / "base")
    assert all(torch.equal(trainer.generator.state_dict()[k], base.state_dict()[k]) for k in base.state_dict())


def test_training_on_pretraining_shards(tmp_path):
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    patches = np.stack([texture((64, 64), i) for i in range(6)])
    ShardManifest().with_slide("s1", [write_shard(shard_dir, "s1", 0, patches, np.zeros((6, 2), np.int32))]).save(shard_dir)
    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps({"fold": "final", "transitions": {"10x->20x": {"scale": 2, "per_pair": [
        {"sigma_lr": s, "noise_std": 1.0, "converged": True} for s in (0.5, 0.6)]}}}))
    cfg = _cfg("", data="shards", fold="final", shards=str(shard_dir), calibration=str(cal),
               total_steps=2, val_every=100, image_every=100)
    assert _trainer(cfg, tmp_path / "run").run()["step"] == 2


def test_config_files_are_strict_and_accept_runtime_overrides(tmp_path, bundle):
    import dataclasses
    data = dataclasses.asdict(_cfg(bundle))
    lines = []
    for key, value in data.items():
        lines.append(f"{key} = {json.dumps(value)}" if not isinstance(value, dict) else
                     f"{key} = {{ {', '.join(f'{k} = {json.dumps(v)}' for k, v in value.items())} }}")
    path = tmp_path / "c.toml"
    path.write_text("\n".join(lines) + "\n")
    cfg = load_train_config(path, {"fold": "test=A", "total_steps": "7"})
    assert cfg.fold == "test=A" and cfg.total_steps == 7
    path.write_text("\n".join(lines[1:]) + "\n")
    with pytest.raises(ValueError, match="missing"):
        load_train_config(path)
    path.write_text("\n".join(lines) + "\nbogus = 1\n")
    with pytest.raises(ValueError, match="bogus"):
        load_train_config(path)
    with pytest.raises(ValueError):
        load_train_config(tmp_path / "c.toml", {"not_a_key": "1"})


def test_invalid_configs_are_refused(bundle):
    with pytest.raises(ValueError):
        _cfg(bundle, stage="diffusion")
    with pytest.raises(ValueError):
        _cfg(bundle, arch={**TINY, "scale": 4})          # arch scale must equal the run scale
    with pytest.raises(ValueError):
        _cfg(bundle, amp="fp8")


def test_shipped_stage_configs_load(bundle):
    from magnigan import train_config as tc
    names = sorted(p.name for p in tc.CONFIG_DIR.glob("*.toml"))
    assert names == ["finetune_gan.toml", "pretrain_gan.toml", "pretrain_psnr.toml"]
    for name in names:
        cfg = load_train_config(tc.CONFIG_DIR / name, {"bundle": str(bundle), "fold": "final"})
        assert cfg.arch["scale"] == cfg.scale


def test_contextual_loss_runs_inside_training(bundle, tmp_path):
    run = tmp_path / "run"
    _trainer(_cfg(bundle, w_contextual=0.1, total_steps=2), run).run()
    log = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    assert "loss_contextual" in log[-1] and np.isfinite(log[-1]["loss_contextual"])


def test_shard_validation_is_labelled_in_sample(tmp_path):
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    patches = np.stack([texture((64, 64), i) for i in range(6)])
    ShardManifest().with_slide("s1", [write_shard(shard_dir, "s1", 0, patches, np.zeros((6, 2), np.int32))]).save(shard_dir)
    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps({"fold": "final", "transitions": {"10x->20x": {"scale": 2, "per_pair": [
        {"sigma_lr": s, "noise_std": 1.0, "converged": True} for s in (0.5, 0.6)]}}}))
    cfg = _cfg("", data="shards", fold="final", shards=str(shard_dir), calibration=str(cal), total_steps=2)
    _trainer(cfg, tmp_path / "run").run()
    val = [json.loads(line) for line in (tmp_path / "run" / "val.jsonl").read_text().splitlines()]
    assert val[-1]["kind"] == "in-sample synthetic (pre-training shards)"


def test_export_refuses_a_bad_model_id_before_creating_anything(bundle, tmp_path):
    run = tmp_path / "run"
    _trainer(_cfg(bundle, total_steps=2), run).run()
    before = sorted(p for p in tmp_path.rglob("*"))
    with pytest.raises(ValueError, match="model"):
        main(["export", str(run), str(tmp_path / "models"), "--model-id", "../escape", "--layers", "FT"])
    assert sorted(p for p in tmp_path.rglob("*")) == before


def test_numeric_config_errors_are_refused(bundle):
    for bad in ({"lr_g": 0.0}, {"w_pixel": -1.0}, {"betas": [0.9]}, {"freeze_blocks": -1}, {"milestones": [1.5]}):
        with pytest.raises(ValueError):
            _cfg(bundle, **bad)
