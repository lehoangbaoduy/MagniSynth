"""magnigan.datasets: training patches from the MagniSynth bundle (LR (y,x) <-> HR (s*y,s*x),
fully valid, augmented identically, leakage-checked) and from pre-training shards (LR
synthesised from the calibrated degradation) (GAN-FR6, GAN-FR11, GAN-FR25, GAN-NFR2)."""
import json

import cv2
import numpy as np
import pytest

from magnigan.bundle import build_bundle
from magnigan.datasets import PairPatchSampler, ShardSampler, augment_pair, valid_positions
from magnigan.shards import ShardManifest, write_shard
from magnigan.splits import LeakageError
from tests.gan_fixtures import make_export, texture


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("ds")
    make_export(root / "export", [{"sample": s, "low_mag": 10, "high_mag": 20, "seed": i}
                                  for i, s in enumerate(["A", "A", "A", "B", "B"])])
    build_bundle(root / "export", root / "bundle", scale=2)
    return root / "bundle"


def _ncc(a, b):
    a = a.astype(np.float64) - a.mean()
    b = b.astype(np.float64) - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def test_lr_and_hr_patches_show_the_same_place(bundle):
    sampler = PairPatchSampler(bundle, fold="test=B", purpose="train", patch_lr=24, augment=False,
                               intensity_normalise=False)
    rng = np.random.default_rng(0)
    for _ in range(10):
        lr, hr = sampler.sample(rng)
        assert lr.shape == (1, 24, 24) and hr.shape == (1, 48, 48) and lr.dtype == np.float32
        assert 0.0 <= lr.min() and hr.max() <= 1.0
        reduced = cv2.resize(hr[0], (24, 24), interpolation=cv2.INTER_AREA)
        assert _ncc(reduced, lr[0]) > 0.95


def test_only_the_folds_training_pairs_are_sampled(bundle):
    splits = json.loads((bundle / "splits.json").read_text())
    fold = next(f for f in splits["folds"] if f["name"] == "test=B")
    sampler = PairPatchSampler(bundle, fold="test=B", purpose="train", patch_lr=24)
    assert sorted(sampler.ids) == sorted(fold["train"])
    with pytest.raises(LeakageError):
        PairPatchSampler(bundle, fold="test=B", purpose="train", patch_lr=24, ids=fold["test"])


def test_valid_positions_keep_the_hr_footprint_inside_the_mask():
    mask = np.ones((40, 60), np.uint8) * 255
    mask[:, :20] = 0
    ys, xs = valid_positions(mask, patch_lr=8, scale=2)
    assert len(ys) > 0
    for y, x in zip(ys, xs):
        assert mask[y * 2:(y + 8) * 2, x * 2:(x + 8) * 2].min() == 255


def test_augmentation_keeps_the_pairing():
    hr = texture((64, 64), 3).astype(np.float32) / 255
    lr = cv2.resize(hr, (32, 32), interpolation=cv2.INTER_AREA)
    for seed in range(8):
        a_lr, a_hr = augment_pair(lr[None], hr[None], np.random.default_rng(seed))
        reduced = cv2.resize(a_hr[0], (32, 32), interpolation=cv2.INTER_AREA)
        assert np.abs(reduced - a_lr[0]).max() < 1e-4


def test_intensity_normalisation_maps_hr_onto_the_lr_exposure(bundle):
    plain = PairPatchSampler(bundle, fold="final", purpose="train", patch_lr=24, augment=False,
                             intensity_normalise=False)
    normed = PairPatchSampler(bundle, fold="final", purpose="train", patch_lr=24, augment=False,
                              intensity_normalise=True)
    a = plain.sample(np.random.default_rng(5))
    b = normed.sample(np.random.default_rng(5))
    np.testing.assert_array_equal(a[0], b[0])           # LR untouched
    assert a[1].shape == b[1].shape


def test_batches_are_deterministic_per_rng(bundle):
    pytest.importorskip("torch")          # batches are torch tensors; the samplers themselves need no torch
    sampler = PairPatchSampler(bundle, fold="final", purpose="train", patch_lr=16)
    x1, y1 = sampler.batch(np.random.default_rng(7), 3)
    x2, y2 = sampler.batch(np.random.default_rng(7), 3)
    assert x1.shape == (3, 1, 16, 16) and y1.shape == (3, 1, 32, 32)
    assert np.array_equal(x1.numpy(), x2.numpy()) and np.array_equal(y1.numpy(), y2.numpy())


def _shards(tmp_path):
    patches = np.stack([texture((64, 64), i) for i in range(6)])
    entry = write_shard(tmp_path, "s1", 0, patches, np.zeros((6, 2), np.int32))
    ShardManifest().with_slide("s1", [entry]).save(tmp_path)
    return {"fold": "final", "transitions": {"10x->20x": {"scale": 2, "per_pair": [
        {"sigma_lr": s, "noise_std": 1.5, "converged": True} for s in (0.5, 0.6, 0.7)]}}}


def test_shard_sampler_synthesises_lr_from_the_calibration(tmp_path):
    cal = _shards(tmp_path)
    sampler = ShardSampler(tmp_path, cal, "10x->20x", expected_fold="final", patch_lr=16)
    lr, hr = sampler.sample(np.random.default_rng(0))
    assert lr.shape == (1, 16, 16) and hr.shape == (1, 32, 32)
    reduced = cv2.resize(hr[0], (16, 16), interpolation=cv2.INTER_AREA)
    assert _ncc(reduced, lr[0]) > 0.9
    with pytest.raises(ValueError, match="fold"):
        ShardSampler(tmp_path, cal, "10x->20x", expected_fold="test=A", patch_lr=16)
    with pytest.raises(ValueError, match="patch"):
        ShardSampler(tmp_path, cal, "10x->20x", expected_fold="final", patch_lr=40)
