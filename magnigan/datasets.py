"""Training patch samplers (GAN-FR6, GAN-FR11, GAN-FR25, GAN-NFR2; decision D11).

* ``PairPatchSampler``: real MagniSynth pairs from a bundle. An LR patch at (y, x) is paired
  with the HR patch at (s*y, s*x) whose whole footprint is valid in the HR mask; the
  pair's GAN-FR5 intensity map is applied to the HR (optional); only the fold's training
  (or validation) pairs are readable, checked with ``assert_no_leakage``.
* ``ShardSampler``: pre-training HR patches from shards; the LR is synthesised per sample
  from the fold's calibrated degradation.

Sampling is driven entirely by the ``numpy`` Generator passed in, so a trainer that seeds
one Generator per step resumes bit-identically. Augmentation (flips, 90-degree turns,
linear brightness/contrast) is applied identically to LR and HR; it is linear and unclipped
so the LR is still the exact area reduction of the HR (gamma would break that).
"""
import json
from pathlib import Path

import cv2
import numpy as np

from magnigan.degrade import DegradationModel, synthesize_lr
from magnigan.normalise import IntensityMap, apply_intensity_map
from magnigan.shards import iter_patches
from magnigan.splits import Fold, assert_no_leakage

UINT8_MAX = 255.0
MASK_VALID = 255
GAIN_RANGE = (0.9, 1.1)
BIAS_RANGE = (-0.05, 0.05)
PURPOSES = ("train", "val")


def valid_positions(mask_hr: np.ndarray, patch_lr: int, scale: int) -> tuple[np.ndarray, np.ndarray]:
    """LR corners (ys, xs) whose patch_lr x patch_lr window maps to a fully valid HR footprint."""
    lr_h, lr_w = mask_hr.shape[0] // scale, mask_hr.shape[1] // scale
    valid = (mask_hr[:lr_h * scale, :lr_w * scale] >= MASK_VALID).astype(np.uint8) * MASK_VALID
    lr_valid = cv2.resize(valid, (lr_w, lr_h), interpolation=cv2.INTER_AREA) == MASK_VALID
    integral = np.pad(lr_valid.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    p = patch_lr
    window = integral[p:, p:] - integral[:-p, p:] - integral[p:, :-p] + integral[:-p, :-p]
    return np.nonzero(window == p * p)


def augment_pair(lr: np.ndarray, hr: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """The same random flip / 90-degree turn / linear exposure change on both; new arrays."""
    turns, flip = int(rng.integers(4)), bool(rng.integers(2))
    gain, bias = float(rng.uniform(*GAIN_RANGE)), float(rng.uniform(*BIAS_RANGE))

    def apply(image: np.ndarray) -> np.ndarray:
        out = np.rot90(image, turns, axes=(1, 2))
        out = out[:, :, ::-1] if flip else out
        return np.ascontiguousarray(out * gain + bias, dtype=np.float32)

    return apply(lr), apply(hr)


def _to_batch(samples: list[tuple[np.ndarray, np.ndarray]]):
    import torch
    return (torch.from_numpy(np.stack([s[0] for s in samples])),
            torch.from_numpy(np.stack([s[1] for s in samples])))


def _fold(splits: dict, name: str) -> dict:
    found = splits["final"] if name == "final" else next((f for f in splits["folds"] if f["name"] == name), None)
    if found is None:
        raise KeyError(f"no fold named {name!r}")
    return found


class PairPatchSampler:
    def __init__(self, bundle: Path, fold: str, purpose: str, patch_lr: int, augment: bool = True,
                 intensity_normalise: bool = True, ids: list[str] | None = None):
        if purpose not in PURPOSES:
            raise ValueError(f"purpose must be one of {PURPOSES}")
        bundle = Path(bundle)
        pairs = {p["id"]: p for p in map(json.loads, (bundle / "pairs.jsonl").read_text(encoding="utf-8").splitlines())}
        chosen = _fold(json.loads((bundle / "splits.json").read_text(encoding="utf-8")), fold)
        wanted = sorted(ids if ids is not None else chosen[purpose])
        assert_no_leakage(Fold(**chosen), {pid: p["specimen"] for pid, p in pairs.items()}, {purpose: wanted})
        self.patch_lr, self.augment = patch_lr, augment
        self.items, self.skipped = [], []
        for pid in wanted:
            item = self._load(bundle, pairs[pid], intensity_normalise)
            (self.items if item else self.skipped).append(item or pid)
        if not self.items:
            raise ValueError(f"no {purpose} pair of fold {fold!r} has a valid {patch_lr} px patch")
        self.ids = [item["id"] for item in self.items]
        self.scale = self.items[0]["scale"]

    def _load(self, bundle: Path, pair: dict, normalise: bool) -> dict | None:
        lr = cv2.imread(str(bundle / pair["lr"]), cv2.IMREAD_UNCHANGED)
        hr = cv2.imread(str(bundle / pair["hr"]), cv2.IMREAD_UNCHANGED)
        mask = cv2.imread(str(bundle / pair["mask"]), cv2.IMREAD_UNCHANGED)
        if hr.shape != (lr.shape[0] * pair["scale"], lr.shape[1] * pair["scale"]) or mask.shape != hr.shape:
            print(f"[datasets] skipping {pair['id']}: LR/HR/mask sizes disagree", flush=True)
            return None
        if normalise:
            hr = apply_intensity_map(hr, IntensityMap.from_dict(pair["intensity"]))
        ys, xs = valid_positions(mask, self.patch_lr, pair["scale"])
        if len(ys) == 0:
            return None
        return {"id": pair["id"], "lr": lr, "hr": hr, "ys": ys, "xs": xs, "scale": pair["scale"]}

    def crop(self, item: dict, index: int) -> tuple[np.ndarray, np.ndarray]:
        y, x, p, s = int(item["ys"][index]), int(item["xs"][index]), self.patch_lr, item["scale"]
        lr = item["lr"][y:y + p, x:x + p].astype(np.float32)[None] / UINT8_MAX
        hr = item["hr"][y * s:(y + p) * s, x * s:(x + p) * s].astype(np.float32)[None] / UINT8_MAX
        return lr, hr

    def sample(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        item = self.items[int(rng.integers(len(self.items)))]
        lr, hr = self.crop(item, int(rng.integers(len(item["ys"]))))
        return augment_pair(lr, hr, rng) if self.augment else (lr, hr)

    def fixed_crops(self, count: int, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
        """Deterministic, unaugmented crops (one per pair, round-robin) for validation."""
        rng = np.random.default_rng(seed)
        picks = [self.items[i % len(self.items)] for i in range(count)]
        return [self.crop(item, int(rng.integers(len(item["ys"])))) for item in picks]

    def batch(self, rng: np.random.Generator, size: int):
        return _to_batch([self.sample(rng) for _ in range(size)])


class ShardSampler:
    def __init__(self, shard_dir: Path, calibration: dict, transition: str, expected_fold: str, patch_lr: int,
                 augment: bool = True):
        self.model = DegradationModel.from_calibration(calibration, transition, expected_fold=expected_fold)
        self.scale, self.patch_lr, self.augment = self.model.scale, patch_lr, augment
        self.patches = np.concatenate(list(iter_patches(shard_dir)))
        if patch_lr * self.scale > self.patches.shape[1]:
            raise ValueError(f"patch_lr {patch_lr} x{self.scale} exceeds the {self.patches.shape[1]} px shard patches")

    def sample(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        side = self.patch_lr * self.scale
        source = self.patches[int(rng.integers(len(self.patches)))]
        y, x = (int(rng.integers(source.shape[0] - side + 1)) for _ in range(2))
        hr = source[y:y + side, x:x + side]
        sigma, noise = self.model.sample(rng)
        lr = synthesize_lr(hr, self.scale, sigma, noise, rng).astype(np.float32)[None] / UINT8_MAX
        pair = (lr, hr.astype(np.float32)[None] / UINT8_MAX)
        return augment_pair(*pair, rng) if self.augment else pair

    def batch(self, rng: np.random.Generator, size: int):
        return _to_batch([self.sample(rng) for _ in range(size)])
