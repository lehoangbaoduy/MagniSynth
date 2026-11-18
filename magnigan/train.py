"""MagniGAN training runs (GAN-FR24-29; edge cases E11, E12).

    python -m magnigan.train run CONFIG.toml RUN_DIR [--set fold=test=X --set bundle=...]
    python -m magnigan.train export RUN_DIR MODELS_ROOT --model-id ID --layers L0,L1,FT

A run resumes automatically from its newest whole checkpoint and is deterministic per
step: each step draws its batch from ``numpy.random.default_rng([seed, step])``, so an
interrupted run continues bit-identically on CPU (tested). On a GPU, cuDNN and bf16 kernels
are not bitwise deterministic, so a resumed GPU run is statistically equivalent, not
identical (review M4). SIGTERM / SIGUSR1 (sent by SLURM
before the time limit) make the run checkpoint at the end of the current step and exit
cleanly; ``DONE`` is written only when ``total_steps`` is reached, which is what the OSC
job chain checks. The generator's EMA copy is what is validated, checkpointed for
inference and exported. Local CPU runs are smoke runs: they prove the code, not quality.
"""
import argparse
import copy
import json
import shutil
import signal
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from magnigan.checkpoint import latest_valid, load_checkpoint, save_checkpoint
from magnigan.config import BundleConfig
from magnigan.datasets import PairPatchSampler, ShardSampler
from magnigan.l0 import current_git_commit
from magnigan.losses import GANLoss, PerceptualLoss, contextual_loss, l1_loss
from magnigan.metrics import pair_metrics
from magnigan.model_card import MODEL_ID_PATTERN, ModelCard, load_generator, write_model_card
from magnigan.models import UNetDiscriminatorSN, build_generator
from magnigan.train_config import TrainConfig, load_train_config, parse_overrides

DONE_FILE = "DONE"
CX_POOL = 24          # contextual loss runs on features pooled to at most 24 x 24 (O(n^2) memory)
VAL_SEED = 12345
UINT8_MAX = 255.0


def _to_uint8(t: torch.Tensor) -> np.ndarray:
    return np.rint(t.detach().float().clamp(0, 1).cpu().numpy() * UINT8_MAX).astype(np.uint8)


class Trainer:
    def __init__(self, cfg: TrainConfig, run_dir: Path, device: torch.device | None = None,
                 extractor: torch.nn.Module | None = None):
        self.cfg, self.run_dir = cfg, Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(cfg.seed)
        self.generator = self._initial_generator().to(self.device)
        self._freeze(cfg.freeze_blocks)
        self.ema = copy.deepcopy(self.generator).eval().requires_grad_(False)
        trainable = [p for p in self.generator.parameters() if p.requires_grad]
        self.opt_g = torch.optim.Adam(trainable, lr=cfg.lr_g, betas=tuple(cfg.betas))
        self.sched_g = torch.optim.lr_scheduler.MultiStepLR(self.opt_g, cfg.milestones, cfg.lr_gamma)
        self.discriminator = self.opt_d = self.sched_d = None
        if cfg.stage == "gan":
            self.discriminator = UNetDiscriminatorSN(num_in_ch=1).to(self.device)
            self.opt_d = torch.optim.Adam(self.discriminator.parameters(), lr=cfg.lr_d, betas=tuple(cfg.betas))
            self.sched_d = torch.optim.lr_scheduler.MultiStepLR(self.opt_d, cfg.milestones, cfg.lr_gamma)
        needs_features = cfg.w_perceptual > 0 or cfg.w_contextual > 0
        self.perceptual = PerceptualLoss(cfg.perceptual_layers, extractor).to(self.device) if needs_features else None
        self.val_kind = "none"
        self.sampler, self.val = self._samplers()
        self.step, self.last_val, self.stop_requested, self.after_step = 0, {}, False, None
        self._resume()

    # ---- setup ----
    def _initial_generator(self) -> torch.nn.Module:
        kind, _, target = self.cfg.init.partition(":")
        if kind == "model":
            net, card = load_generator(Path(target))
            if card.arch != self.cfg.arch:
                raise ValueError(f"init model arch {card.arch} differs from the config arch {self.cfg.arch}")
            return net.train()
        net = build_generator(self.cfg.arch)
        if kind == "checkpoint":
            net.load_state_dict(load_checkpoint(Path(target))["generator_ema"])
        return net.train()

    def _freeze(self, blocks: int) -> None:
        body = getattr(self.generator, "body", [])
        for index, block in enumerate(body):
            if index < blocks:
                block.requires_grad_(False)

    def _samplers(self):
        cfg = self.cfg
        if cfg.data == "shards":
            calibration = json.loads(Path(cfg.calibration).read_text(encoding="utf-8"))
            train = ShardSampler(Path(cfg.shards), calibration, cfg.transition, cfg.fold, cfg.patch_lr, cfg.augment)
            fixed = ShardSampler(Path(cfg.shards), calibration, cfg.transition, cfg.fold, cfg.patch_lr, augment=False)
            rng = np.random.default_rng(VAL_SEED)
            self.val_kind = "in-sample synthetic (pre-training shards)"   # review M7: not held out
            return train, [fixed.sample(rng) for _ in range(cfg.val_crops)]
        train = PairPatchSampler(Path(cfg.bundle), cfg.fold, "train", cfg.patch_lr, cfg.augment, cfg.intensity_normalise)
        try:
            val = PairPatchSampler(Path(cfg.bundle), cfg.fold, "val", cfg.patch_lr, False, cfg.intensity_normalise)
        except ValueError:   # a fold without validation pairs: validation is skipped, not faked
            print(f"[train] fold {cfg.fold!r} has no usable validation pair: validation is skipped", file=sys.stderr)
            return train, []
        self.val_kind = "held-out validation pairs (training specimens)"
        return train, val.fixed_crops(cfg.val_crops)

    def _resume(self) -> None:
        found = latest_valid(self.run_dir)
        if not found:
            return
        self.step, payload = found
        self.generator.load_state_dict(payload["generator"])
        self.ema.load_state_dict(payload["generator_ema"])
        self.opt_g.load_state_dict(payload["opt_g"])
        self.sched_g.load_state_dict(payload["sched_g"])
        if self.discriminator is not None and payload.get("discriminator") is not None:
            self.discriminator.load_state_dict(payload["discriminator"])
            self.opt_d.load_state_dict(payload["opt_d"])
            self.sched_d.load_state_dict(payload["sched_d"])
        self.last_val = payload.get("last_val", {})
        torch.set_rng_state(payload["torch_rng"])
        print(f"[train] resumed from step {self.step}", file=sys.stderr)

    # ---- one step ----
    def request_stop(self) -> None:
        self.stop_requested = True

    def _autocast(self):
        enabled = self.cfg.amp == "bf16" and self.device.type == "cuda"
        return torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=enabled)

    def _generator_losses(self, out: torch.Tensor, hr: torch.Tensor) -> dict[str, torch.Tensor]:
        cfg = self.cfg
        losses = {"loss_pixel": cfg.w_pixel * l1_loss(out, hr)}
        if self.perceptual is not None:   # one VGG pass per image, shared by both feature losses (M5)
            fo, ft = self.perceptual.features(out), self.perceptual.features(hr.detach())
            if cfg.w_perceptual > 0:
                layers = self.perceptual.layer_weights.items()
                losses["loss_perceptual"] = cfg.w_perceptual * sum(w * F.l1_loss(fo[n], ft[n]) for n, w in layers)
            if cfg.w_contextual > 0:
                first = next(iter(cfg.perceptual_layers))
                with torch.autocast(device_type=self.device.type, enabled=False):   # fp32: exp/eps are fragile in bf16
                    losses["loss_contextual"] = cfg.w_contextual * contextual_loss(
                        F.adaptive_avg_pool2d(fo[first].float(), CX_POOL), F.adaptive_avg_pool2d(ft[first].float(), CX_POOL))
        if self.discriminator is not None and cfg.w_gan > 0:
            losses["loss_gan"] = cfg.w_gan * GANLoss.generator(self.discriminator(out))
        return losses

    def _train_step(self) -> dict[str, float]:
        lr, hr = self.sampler.batch(np.random.default_rng([self.cfg.seed, self.step]), self.cfg.batch_size)
        lr, hr = lr.to(self.device), hr.to(self.device)
        with self._autocast():
            out = self.generator(lr)
            losses = self._generator_losses(out.float(), hr)
            total = sum(losses.values())
        self.opt_g.zero_grad(set_to_none=True)
        total.backward()
        self.opt_g.step()
        self.sched_g.step()
        logged = {k: float(v.detach()) for k, v in losses.items()}
        if self.discriminator is not None:
            with self._autocast():
                loss_d = GANLoss.discriminator(self.discriminator(hr), self.discriminator(out.detach().float()))
            self.opt_d.zero_grad(set_to_none=True)
            loss_d.backward()
            self.opt_d.step()
            self.sched_d.step()
            logged["loss_d"] = float(loss_d.detach())
        self._update_ema()
        return {"loss": float(total.detach()), **logged}

    @torch.no_grad()
    def _update_ema(self) -> None:
        decay = self.cfg.ema_decay
        for ema_p, p in zip(self.ema.parameters(), self.generator.parameters()):
            ema_p.mul_(decay).add_(p.detach(), alpha=1.0 - decay)
        for ema_b, b in zip(self.ema.buffers(), self.generator.buffers()):
            ema_b.copy_(b)

    # ---- validation, images, checkpoints ----
    @torch.no_grad()
    def _validate(self) -> None:
        if not self.val:
            return
        rows = []
        for lr, hr in self.val:
            out = self.ema(torch.from_numpy(lr)[None].to(self.device))[0, 0]
            rows.append(pair_metrics(_to_uint8(out), _to_uint8(torch.from_numpy(hr[0])), max_shift=2))
        self.last_val = {"step": self.step, "n": len(rows), "kind": self.val_kind, "psnr": round(float(np.mean([r["psnr"] for r in rows])), 4),
                         "ssim": round(float(np.mean([r["ssim"] for r in rows])), 6)}
        self._append("val.jsonl", self.last_val)

    @torch.no_grad()
    def _image(self) -> None:
        if not self.val:
            return
        lr, hr = self.val[0]
        out = _to_uint8(self.ema(torch.from_numpy(lr)[None].to(self.device))[0, 0])
        size = (out.shape[1], out.shape[0])
        bicubic = cv2.resize(_to_uint8(torch.from_numpy(lr[0])), size, interpolation=cv2.INTER_CUBIC)
        folder = self.run_dir / "images"
        folder.mkdir(exist_ok=True)
        cv2.imwrite(str(folder / f"step-{self.step:08d}.png"), np.hstack([bicubic, out, _to_uint8(torch.from_numpy(hr[0]))]))

    def _append(self, name: str, record: dict) -> None:
        with open(self.run_dir / name, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    def _checkpoint(self) -> None:
        payload = {
            "generator": self.generator.state_dict(), "generator_ema": self.ema.state_dict(),
            "discriminator": self.discriminator.state_dict() if self.discriminator is not None else None,
            "opt_g": self.opt_g.state_dict(), "sched_g": self.sched_g.state_dict(),
            "opt_d": self.opt_d.state_dict() if self.opt_d else None,
            "sched_d": self.sched_d.state_dict() if self.sched_d else None,
            "config": self.cfg.to_dict(), "last_val": self.last_val, "torch_rng": torch.get_rng_state(),
        }
        save_checkpoint(self.run_dir, self.step, payload, self.cfg.keep_checkpoints)

    def run(self) -> dict:
        cfg = self.cfg
        if (self.run_dir / DONE_FILE).exists():
            return {"step": self.step, "stopped_early": False}
        while self.step < cfg.total_steps:
            record = self._train_step()
            self.step += 1
            if self.step % cfg.log_every == 0:
                self._append("log.jsonl", {"step": self.step, **record})
            if self.step % cfg.val_every == 0:
                self._validate()
            if self.step % cfg.image_every == 0:
                self._image()
            saved = self.step % cfg.checkpoint_every == 0
            if saved:
                self._checkpoint()
            if self.after_step:
                self.after_step(self.step)
            if self.stop_requested:
                if not saved:
                    self._checkpoint()
                return {"step": self.step, "stopped_early": True}
        if self.step % cfg.checkpoint_every:
            self._checkpoint()
        (self.run_dir / DONE_FILE).write_text(datetime.now(timezone.utc).isoformat(timespec="seconds") + "\n")
        return {"step": self.step, "stopped_early": False}


def export_model(run_dir: Path, models_root: Path, model_id: str, layers: list[str]) -> Path:
    """Install a run's EMA generator as a model with a card (GAN-FR29)."""
    if not MODEL_ID_PATTERN.fullmatch(model_id):   # before any path is built (review L4)
        raise ValueError(f"invalid model id {model_id!r}")
    found = latest_valid(run_dir)
    if not found:
        raise FileNotFoundError(f"no valid checkpoint in {run_dir}")
    step, payload = found
    cfg = TrainConfig(**payload["config"])
    net = build_generator(cfg.arch)
    net.load_state_dict(payload["generator_ema"])
    folder = Path(models_root) / model_id
    if folder.exists():
        raise FileExistsError(f"{folder} already exists")
    work = folder.parent / f".{model_id}.tmp-{uuid.uuid4().hex[:8]}"
    work.mkdir(parents=True)
    try:
        torch.save(net.state_dict(), work / "generator_ema.pt")
        transitions = [[t.from_mag, t.to_mag] for t in BundleConfig().transitions_for_scale(cfg.scale)]
        card = ModelCard(model_id=model_id, arch=cfg.arch, scale=cfg.scale, transitions=transitions, layers=layers,
                         fold=cfg.fold, metrics=payload.get("last_val", {}), git_commit=current_git_commit(),
                         fast=cfg.arch["name"] == "srvgg",
                         created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                         provenance={"run_dir": str(Path(run_dir).resolve()), "step": step, "run_config": cfg.to_dict()})
        write_model_card(work, card, work / "generator_ema.pt")
        work.rename(folder)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return folder


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train or export a MagniGAN generator.")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("config", type=Path)
    run.add_argument("run_dir", type=Path)
    run.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    export = sub.add_parser("export")
    export.add_argument("run_dir", type=Path)
    export.add_argument("models_root", type=Path)
    export.add_argument("--model-id", required=True)
    export.add_argument("--layers", required=True, help="comma list, e.g. L0,L1,FT")
    args = parser.parse_args(argv)
    if args.command == "export":
        print(export_model(args.run_dir, args.models_root, args.model_id, args.layers.split(",")))
        return 0
    # Handlers go in before the (possibly minutes-long) setup, so an early signal is never fatal (M3).
    early = []
    for sig in (signal.SIGTERM, signal.SIGUSR1):
        signal.signal(sig, lambda *_: early.append(True))
    trainer = Trainer(load_train_config(args.config, parse_overrides(args.set)), args.run_dir)
    for sig in (signal.SIGTERM, signal.SIGUSR1):
        signal.signal(sig, lambda *_: trainer.request_stop())
    if early:
        trainer.request_stop()
    result = trainer.run()
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
