"""Training-run configuration (GAN-FR24, GAN-NFR6): one TOML per stage, every key explicit.

Stages (GAN-FR24): ``psnr`` (L1 only, the "Net" model), ``gan`` (adds perceptual + adversarial
losses, initialised from a PSNR run). Fine-tuning is a ``gan`` (or ``psnr``) run with
``data = "bundle"``, a lower learning rate and EMA. ``init`` is ``none``,
``model:<installed model dir>`` (e.g. the L0 model, or a pre-training export) or
``checkpoint:<file>``. Runtime paths and the fold are usually given on the command line
(``--set fold=test=Hydrilla...``); everything else lives in the file.
"""
import dataclasses
import json
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

CONFIG_DIR = Path(__file__).parent / "config" / "train"
STAGES = ("psnr", "gan")
DATA_KINDS = ("bundle", "shards")
AMP_MODES = ("none", "bf16")
OVERRIDABLE = ("name", "scale", "bundle", "fold", "shards", "calibration", "transition", "init", "total_steps",
               "batch_size", "seed", "checkpoint_every", "val_every", "image_every", "amp")


@dataclass(frozen=True)
class TrainConfig:
    name: str
    stage: str
    scale: int
    arch: dict
    init: str
    data: str
    bundle: str
    fold: str
    shards: str
    calibration: str
    transition: str
    patch_lr: int
    batch_size: int
    total_steps: int
    lr_g: float
    lr_d: float
    betas: list
    milestones: list
    lr_gamma: float
    w_pixel: float
    w_perceptual: float
    w_gan: float
    w_contextual: float
    perceptual_layers: dict
    ema_decay: float
    amp: str
    checkpoint_every: int
    keep_checkpoints: int
    val_every: int
    val_crops: int
    log_every: int
    image_every: int
    seed: int
    intensity_normalise: bool
    augment: bool
    freeze_blocks: int

    def __post_init__(self) -> None:
        if self.stage not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}")
        if self.data not in DATA_KINDS:
            raise ValueError(f"data must be one of {DATA_KINDS}")
        if self.amp not in AMP_MODES:
            raise ValueError(f"amp must be one of {AMP_MODES}")
        if not isinstance(self.arch, dict) or self.arch.get("scale") != self.scale:
            raise ValueError("arch.scale must equal the run scale")
        for key in ("patch_lr", "batch_size", "total_steps", "checkpoint_every", "keep_checkpoints", "val_every",
                    "val_crops", "log_every", "image_every"):
            value = getattr(self, key)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{key} must be an integer >= 1")
        if not (self.lr_g > 0 and self.lr_d > 0) or min(self.w_pixel, self.w_perceptual, self.w_gan, self.w_contextual) < 0:
            raise ValueError("learning rates must be > 0 and loss weights >= 0")
        if len(self.betas) != 2 or any(not isinstance(m, int) or isinstance(m, bool) for m in self.milestones):
            raise ValueError("betas must have two values and milestones must be integers")
        if not isinstance(self.freeze_blocks, int) or self.freeze_blocks < 0:
            raise ValueError("freeze_blocks must be an integer >= 0")
        if not 0.0 <= self.ema_decay < 1.0:
            raise ValueError("ema_decay must be in [0, 1)")
        if self.stage == "psnr" and (self.w_gan or self.w_perceptual):
            raise ValueError("the psnr stage uses the pixel loss only (w_gan = w_perceptual = 0)")
        if not (self.init == "none" or self.init.startswith(("model:", "checkpoint:"))):
            raise ValueError("init must be none, model:<dir> or checkpoint:<file>")

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _coerce(name: str, raw: str, current):
    if isinstance(current, bool):
        if raw.lower() not in ("1", "true", "yes", "0", "false", "no"):
            raise ValueError(f"{name} expects true/false, got {raw!r}")
        return raw.lower() in ("1", "true", "yes")
    if isinstance(current, int):
        return int(raw)
    if isinstance(current, float):
        return float(raw)
    return raw


def load_train_config(path: Path, overrides: dict[str, str] | None = None) -> TrainConfig:
    with open(path, "rb") as handle:
        data = tomllib.load(handle)
    names = {f.name for f in fields(TrainConfig)}
    unknown, missing = sorted(set(data) - names), sorted(names - set(data))
    if unknown:
        raise ValueError(f"unknown train config key(s): {', '.join(unknown)}")
    if missing:
        raise ValueError(f"train config is missing key(s): {', '.join(missing)}")
    for key, raw in (overrides or {}).items():
        if key not in OVERRIDABLE:
            raise ValueError(f"{key} cannot be overridden on the command line; edit the config file")
        data[key] = _coerce(key, str(raw), data[key])
    if "scale" in (overrides or {}):   # one stage file serves x2 and x4: the arch follows the run scale
        data["arch"] = {**data["arch"], "scale": data["scale"]}
    return TrainConfig(**data)


def parse_overrides(pairs: list[str]) -> dict[str, str]:
    out = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep:
            raise ValueError(f"--set expects KEY=VALUE, got {pair!r}")
        out[key] = value
    return out


def describe(cfg: TrainConfig) -> str:
    return json.dumps(cfg.to_dict(), sort_keys=True)
