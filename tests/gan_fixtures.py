"""Synthetic stand-ins for MagniGAN tests (no real data, no downloads).

A pair is made the way the microscope makes one: a smooth random texture is
the specimen; the high-mag image is a window of it; the low-mag crop is the
same window, possibly shifted/zoomed, reduced by an exact integer factor with
INTER_AREA (a box filter: LR pixel p covers HR pixels s*p .. s*p+s-1, so
LR centre p maps to HR centre s*p + (s-1)/2, the convention magnigan.align uses).
"""
import json
from pathlib import Path

import cv2
import numpy as np


def texture(shape, seed, sigma=3.0):
    rng = np.random.default_rng(seed)
    noise = rng.random(shape).astype(np.float32)
    smooth = cv2.GaussianBlur(noise, (0, 0), sigma)
    return (128 + 45 * (smooth - smooth.mean()) / smooth.std()).clip(0, 255).astype(np.uint8)


def make_pair(lr_shape=(96, 128), scale=2, shift_lr=(0.0, 0.0), zoom=1.0, seed=0, pad=40):
    """Return (lr, hr, hr_true): hr is the observed high-mag image; hr_true is
    what hr would be if it were perfectly registered to lr (lr == down(hr_true)).

    shift_lr=(dx, dy) in LR pixels and zoom are the misregistration of hr
    relative to the truth: hr_true(P) = hr(zoom*(P - c) + c + s*shift) with c
    the HR image centre.
    """
    h, w = lr_shape
    hh, ww = h * scale, w * scale
    big = texture((hh + 2 * pad * scale, ww + 2 * pad * scale), seed)
    off = pad * scale
    hr = big[off:off + hh, off:off + ww].copy()
    cx, cy = (ww - 1) / 2.0, (hh - 1) / 2.0
    tx = cx - zoom * cx + scale * shift_lr[0] + off
    ty = cy - zoom * cy + scale * shift_lr[1] + off
    m = np.array([[zoom, 0.0, tx], [0.0, zoom, ty]], dtype=np.float64)
    hr_true = cv2.warpAffine(big, m, (ww, hh), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_REFLECT)
    lr = cv2.resize(hr_true, (w, h), interpolation=cv2.INTER_AREA)
    return lr, hr, hr_true


def write_image(path: Path, array) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), array)


def export_row(pair_key, sample, low_mag, high_mag, crop_rel, high_rel, *, decision="accept",
               decision_stale=False, is_padded=False, quality_flag="ok", position=(10, 10)):
    """One pairs.jsonl row shaped like magniprep.export_dataset writes it."""
    x, y = position
    return {
        "pair_key": pair_key, "sample": sample, "low_mag": low_mag, "high_mag": high_mag,
        "pair_kind": "adjacent", "scale": low_mag / high_mag,
        "low_image": f"raw/{sample}/{low_mag}x.tif", "high_image": high_rel,
        "crop_path": crop_rel,
        "crop_box": {"x_min": x, "y_min": y, "x_max": x + 63, "y_max": y + 47},
        "intended_box": None, "is_padded": is_padded, "registration_method": "ncc",
        "decision": decision, "label_source": "auto_reviewed", "reviewer_type": "human",
        "reviewed_at": "2026-11-17T00:00:00+00:00", "correlation": 0.9, "quality_flag": quality_flag,
        "run_id": "run1", "reviewed_run_id": "run1" if decision else None, "decision_stale": decision_stale,
    }


def fake_key(i: int) -> str:
    """A pair_key shaped like review_store.compute_pair_key output (64 lowercase hex);
    readable in test failures: 'key' digits are encoded in the first characters."""
    return f"{i:03d}".encode().hex().ljust(64, "0")


def make_export(root: Path, specs, lr_shape=(96, 128)):
    """Write a synthetic export folder. specs: list of dicts with keys
    sample, low_mag, high_mag, seed, and optional shift_lr / unrelated /
    shape_mismatch / row overrides. Returns the rows written."""
    rows = []
    for i, spec in enumerate(specs):
        scale = spec["high_mag"] // spec["low_mag"]
        lr, hr, _ = make_pair(lr_shape, scale, spec.get("shift_lr", (0.0, 0.0)), seed=spec["seed"])
        if spec.get("unrelated"):
            lr = texture(lr_shape, spec["seed"] + 1000)
        if spec.get("shape_mismatch"):
            hr = hr[:-2, :]
        name = f"p{i}"
        crop_rel = f"crops/{spec['sample']}/{spec['low_mag']}x_to_{spec['high_mag']}x/crops/{name}__crop.png"
        high_rel = f"raw/{spec['sample']}/{spec['high_mag']}x/{name}.png"
        write_image(root / crop_rel, lr)
        write_image(root / high_rel, hr)
        row = export_row(fake_key(i), spec["sample"], spec["low_mag"], spec["high_mag"], crop_rel, high_rel,
                         position=spec.get("position", (10 * i, 5 * i)))
        row.update(spec.get("row", {}))
        rows.append(row)
    (root / "pairs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return rows
