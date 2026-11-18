"""Calibrated degradation: how our objectives turn a high-mag view into a low-mag one
(GAN-FR11, GAN-NFR2), and synthetic low-mag images from any high-mag patch (layer L1).

Model (per transition): ``LR = gain * blur_sigma(area_reduce(HR)) + offset + noise``.
``area_reduce`` is the exact s-times box reduction; the Gaussian ``sigma`` (LR px) is the
extra optical softness of the lower objective; ``gain/offset`` absorb exposure (as the
per-pair intensity maps do, GAN-FR5). Isotropic Gaussian only; recorded in the file.

Estimation is **alignment-free** (decision D13). The real pairs keep a few pixels of
residual misregistration, and a pixel-domain fit books that as blur (on the real backup
it pinned sigma at its 4 px limit). Blur multiplies the power spectrum by the MTF
``exp(-4 pi^2 sigma^2 f^2)`` while a shift changes only the phase, so sigma and gain come
from the radially averaged spectrum ratio P_LR(f) / P_HR(f) over frequencies where the
LR signal is well above its noise. The noise comes from the LR alone (Immerkaer's
Laplacian-mask estimator on its flattest pixels), because real low-mag images keep signal
up to Nyquist and have no pure-noise band (it reads low where flat areas saturate at 0/255,
and slightly high where the flattest pixels still hold texture).

A fit with too few usable frequency bins, or one that hits SIGMA_MAX, is flagged
``converged: false`` and never shapes the synthesis ranges (review M4). Exposure
(gain/offset) is measured but deliberately **not synthesised**: pre-training learns
structure at the HR's own exposure, and fine-tuning (with GAN-FR5 intensity maps) handles
the real objectives' exposure; ``preview`` applies it only to make the comparison fair.

Calibration reads only a fold's training and validation pairs, never its held-out
specimen (``assert_no_leakage``). Synthesis draws sigma and noise uniformly inside the
calibrated 10-90 % range, so pre-training sees realistic but varied degradations.

    python -m magnigan.degrade calibrate BUNDLE OUT.json --fold test=Hydrilla...
    python -m magnigan.degrade preview BUNDLE CAL.json OUTDIR --pairs 6
"""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from magnigan.splits import Fold, assert_no_leakage

CALIBRATION_VERSION = 1
METHOD = "spectral MTF ratio (alignment-free) + Immerkaer noise on flat pixels"
EDGE_MARGIN_LR = 12            # LR px dropped next to invalid pixels
SPECTRUM_BINS = 48
MIN_FREQ = 0.01                # cycles/px; below this the window dominates
MIN_SNR = 3.0                  # use spectrum bins whose LR signal power exceeds 3 x the noise power
MIN_FIT_BINS = 3
SIGMA_MAX = 6.0                # LR px
FLAT_QUANTILE = 0.25           # noise is measured on the flattest quarter of the pixels
MIN_BOX = 32                   # LR px: the valid region must be at least this big on each side
MIN_CONVERGED = 2
IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float64)
LOW_Q, HIGH_Q = 0.1, 0.9
PREVIEW_CROP = 128             # LR px per preview tile
PREVIEW_DIFF_GAIN = 4.0
MASK_VALID = 255


def _reduce(image: np.ndarray, lr_shape: tuple[int, int]) -> np.ndarray:
    return cv2.resize(image, (lr_shape[1], lr_shape[0]), interpolation=cv2.INTER_AREA)


def _blur(image: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(image, (0, 0), sigma, borderType=cv2.BORDER_REFLECT) if sigma > 0 else image


def _valid_lr(mask: np.ndarray, lr_shape: tuple[int, int]) -> np.ndarray:
    full = _reduce((mask > 0).astype(np.uint8) * MASK_VALID, lr_shape) == MASK_VALID
    kernel = np.ones((2 * EDGE_MARGIN_LR + 1,) * 2, np.uint8)
    return cv2.erode(full.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0


def _longest_run(flags: np.ndarray) -> slice:
    best, run_start = (0, 0), None
    for i, flag in enumerate(list(flags) + [False]):
        if flag and run_start is None:
            run_start = i
        elif not flag and run_start is not None:
            if i - run_start > best[1] - best[0]:
                best = (run_start, i)
            run_start = None
    return slice(*best)


def _valid_box(valid: np.ndarray) -> tuple[slice, slice]:
    """A large fully valid block: rows holding any valid pixel, then the longest run of fully
    valid columns within them, then the longest run of fully valid rows within those columns."""
    span = _longest_run(valid.any(axis=1))
    cols = _longest_run(valid[span].all(axis=0))
    rows = _longest_run(valid[:, cols].all(axis=1))
    return rows, cols


def radial_power(image: np.ndarray, bins: int = SPECTRUM_BINS) -> tuple[np.ndarray, np.ndarray]:
    """Radially averaged power spectrum (Hann window, orthonormal FFT: white noise of std s has power s^2)."""
    a = image.astype(np.float64)
    a = a - a.mean()
    window = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    power = np.abs(np.fft.fft2(a * window, norm="ortho")) ** 2 / np.mean(window ** 2)
    radius = np.sqrt(np.fft.fftfreq(a.shape[0])[:, None] ** 2 + np.fft.fftfreq(a.shape[1])[None, :] ** 2)
    edges = np.linspace(0.0, 0.5, bins + 1)
    index = np.digitize(radius.ravel(), edges) - 1
    keep = (index >= 0) & (index < bins)
    counts = np.maximum(np.bincount(index[keep], minlength=bins), 1)
    return (edges[:-1] + edges[1:]) / 2, np.bincount(index[keep], power.ravel()[keep], bins) / counts


def immerkaer_noise(image: np.ndarray) -> float:
    """Gaussian noise std from the Laplacian-difference mask (Immerkaer 1996), on the flattest pixels."""
    a = image.astype(np.float64)
    response = np.abs(cv2.filter2D(a, -1, IMMERKAER, borderType=cv2.BORDER_REFLECT))[1:-1, 1:-1]
    gradient = np.hypot(cv2.Sobel(a, cv2.CV_64F, 1, 0), cv2.Sobel(a, cv2.CV_64F, 0, 1))[1:-1, 1:-1]
    flat = gradient <= np.quantile(gradient, FLAT_QUANTILE)
    return float(np.sqrt(np.pi / 2) * response[flat].mean() / 6.0)


def calibrate_pair(lr: np.ndarray, hr: np.ndarray, mask: np.ndarray, scale: int) -> dict:
    """(sigma_lr, noise_std, gain, offset) for one pair, independent of residual misalignment."""
    reduced = _reduce(hr, lr.shape).astype(np.float64)
    rows, cols = _valid_box(_valid_lr(mask, lr.shape))
    low, high = lr.astype(np.float64)[rows, cols], reduced[rows, cols]
    if min(low.shape) < MIN_BOX:
        raise ValueError("valid region too small to calibrate")
    freqs, p_low = radial_power(low)
    _, p_high = radial_power(high)
    noise = immerkaer_noise(low)
    signal = p_low - noise ** 2
    use = (freqs > MIN_FREQ) & (signal > MIN_SNR * noise ** 2) & (p_high > 0)
    low_band = (freqs > MIN_FREQ) & (p_high > 0)
    sigma, gain = 0.0, 1.0   # no HR structure at all: gain is undefined, the fit is not converged
    if low_band.any():
        gain = float(np.sqrt(max(np.mean(signal[low_band][:3]), 0.0) / np.mean(p_high[low_band][:3])))
    converged = bool(use.sum() >= MIN_FIT_BINS)
    if converged:
        slope, intercept = np.polyfit(freqs[use] ** 2, np.log(signal[use] / p_high[use]), 1)
        sigma = float(np.clip(np.sqrt(max(0.0, -slope) / (4 * np.pi ** 2)), 0.0, SIGMA_MAX))
        gain = float(np.exp(intercept / 2))
        converged = sigma < SIGMA_MAX
    offset = float(low.mean() - gain * high.mean())
    return {"sigma_lr": round(sigma, 3), "noise_std": round(noise, 4), "gain": round(gain, 6),
            "offset": round(offset, 4), "scale": scale, "fit_bins": int(use.sum()), "converged": converged}


def synthesize_lr(hr: np.ndarray, scale: int, sigma_lr: float, noise_std: float,
                  rng: np.random.Generator) -> np.ndarray:
    """A synthetic uint8 low-mag image `scale` times smaller than `hr` (deterministic per rng)."""
    if hr.dtype != np.uint8 or hr.ndim != 2:
        raise ValueError("hr must be a 2-D uint8 image")
    lr_shape = (hr.shape[0] // scale, hr.shape[1] // scale)
    if sigma_lr <= 0 and noise_std <= 0:
        return _reduce(hr[:lr_shape[0] * scale, :lr_shape[1] * scale], lr_shape)
    out = _blur(_reduce(hr[:lr_shape[0] * scale, :lr_shape[1] * scale], lr_shape).astype(np.float32), sigma_lr)
    if noise_std > 0:
        out = out + rng.normal(0.0, noise_std, out.shape).astype(np.float32)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


@dataclass(frozen=True)
class DegradationModel:
    transition: str
    scale: int
    sigma_range: tuple[float, float]
    noise_range: tuple[float, float]

    @classmethod
    def from_calibration(cls, calibration: dict, transition: str, expected_fold: str) -> "DegradationModel":
        """Ranges from converged fits only; the calibration must come from the training fold."""
        if calibration.get("fold") != expected_fold:
            raise ValueError(f"calibration is for fold {calibration.get('fold')!r}, not {expected_fold!r}")
        entry = calibration["transitions"][transition]
        good = [p for p in entry["per_pair"] if p.get("converged", True)]
        if len(good) < MIN_CONVERGED:
            raise ValueError(f"{transition}: only {len(good)} converged fits (need {MIN_CONVERGED})")
        sigmas = [p["sigma_lr"] for p in good]
        noises = [p["noise_std"] for p in good]
        q = lambda v: (float(np.quantile(v, LOW_Q)), float(np.quantile(v, HIGH_Q)))  # noqa: E731
        return cls(transition, int(entry["scale"]), q(sigmas), q(noises))

    def sample(self, rng: np.random.Generator) -> tuple[float, float]:
        return float(rng.uniform(*self.sigma_range)), float(rng.uniform(*self.noise_range))


def _read(bundle: Path, rel: str) -> np.ndarray:
    image = cv2.imread(str(bundle / rel), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"cannot read {rel}")
    return image


def _fold(splits: dict, name: str) -> Fold:
    found = splits["final"] if name == "final" else next((f for f in splits["folds"] if f["name"] == name), None)
    if found is None:
        raise KeyError(f"no fold named {name!r} in splits.json")
    return Fold(**found)


def _quantiles(values: list[float]) -> list[float]:
    return [round(float(np.quantile(values, q)), 4) for q in (LOW_Q, 0.5, HIGH_Q)]


def calibrate_bundle(bundle: Path, fold: str, pair_ids: list[str] | None = None) -> dict:
    """Calibrate on `fold`'s training + validation pairs (or a subset); refuse any held-out pair."""
    bundle = Path(bundle)
    pairs = {p["id"]: p for p in map(json.loads, (bundle / "pairs.jsonl").read_text(encoding="utf-8").splitlines())}
    chosen = _fold(json.loads((bundle / "splits.json").read_text(encoding="utf-8")), fold)
    ids = sorted(pair_ids if pair_ids is not None else chosen.train + chosen.val)
    assert_no_leakage(chosen, {pid: p["specimen"] for pid, p in pairs.items()}, {"calibration": ids})
    transitions: dict[str, dict] = {}
    skipped: list[dict] = []
    for pid in ids:
        pair = pairs[pid]
        label = f"{pair['transition'][0]}x->{pair['transition'][1]}x"
        try:
            fit = calibrate_pair(_read(bundle, pair["lr"]), _read(bundle, pair["hr"]), _read(bundle, pair["mask"]),
                                 pair["scale"])
        except (ValueError, FileNotFoundError) as exc:   # one unusable pair must not stop the run (review L2)
            skipped.append({"pair_id": pid, "reason": str(exc)})
            continue
        entry = transitions.setdefault(label, {"scale": pair["scale"], "per_pair": []})
        keys = ("sigma_lr", "noise_std", "gain", "offset", "fit_bins", "converged")
        entry["per_pair"].append({"pair_id": pid, **{k: fit[k] for k in keys}})
    for entry in transitions.values():
        good = [p for p in entry["per_pair"] if p["converged"]] or entry["per_pair"]
        entry["pairs"] = len(entry["per_pair"])
        entry["converged_pairs"] = sum(p["converged"] for p in entry["per_pair"])
        entry["sigma_lr_q10_q50_q90"] = _quantiles([p["sigma_lr"] for p in good])
        entry["noise_std_q10_q50_q90"] = _quantiles([p["noise_std"] for p in good])
    used = sorted(p["pair_id"] for e in transitions.values() for p in e["per_pair"])
    return {"version": CALIBRATION_VERSION, "fold": fold, "pair_ids": used, "skipped": skipped,
            "model": "isotropic gaussian + noise", "method": METHOD, "transitions": transitions}


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64) - a.mean()
    b = b.astype(np.float64) - b.mean()
    denominator = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / denominator) if denominator > 0 else 0.0


def spectrum_log_rmse(a: np.ndarray, b: np.ndarray) -> float:
    """RMSE of log10 radial power between two images (alignment-free realism score; 0 = same spectrum)."""
    freqs, pa = radial_power(a)
    _, pb = radial_power(b)
    use = freqs > MIN_FREQ
    return float(np.sqrt(np.mean((np.log10(pa[use] + 1e-9) - np.log10(pb[use] + 1e-9)) ** 2)))


def preview(bundle: Path, calibration: dict, out_dir: Path, count: int, seed: int = 0) -> dict:
    """Real LR | synthetic LR | 4x |difference| for `count` calibration pairs. Each synthetic LR
    uses that pair's own fitted sigma, noise and exposure (gain/offset), so the difference shows
    only what the degradation model cannot explain."""
    bundle, out_dir = Path(bundle), Path(out_dir)
    pairs = {p["id"]: p for p in map(json.loads, (bundle / "pairs.jsonl").read_text(encoding="utf-8").splitlines())}
    rows, report = [], []
    if count < 1 or not calibration["pair_ids"]:
        raise ValueError("preview needs at least one calibrated pair")
    for pid in calibration["pair_ids"][:count]:
        pair = pairs[pid]
        label = f"{pair['transition'][0]}x->{pair['transition'][1]}x"
        fitted = next(p for p in calibration["transitions"][label]["per_pair"] if p["pair_id"] == pid)
        sigma, noise, gain, offset = (fitted[k] for k in ("sigma_lr", "noise_std", "gain", "offset"))
        lr, hr = _read(bundle, pair["lr"]), _read(bundle, pair["hr"])
        exposed = lambda im: np.clip(np.rint(im.astype(np.float32) * gain + offset), 0, 255).astype(np.uint8)  # noqa: E731
        synth = exposed(synthesize_lr(hr, pair["scale"], sigma, noise, np.random.default_rng(seed)))
        plain = exposed(synthesize_lr(hr, pair["scale"], 0.0, 0.0, np.random.default_rng(seed)))
        report.append({"pair_id": pid, "transition": label, "sigma_lr": sigma, "noise_std": noise,
                       "gain": gain, "offset": offset,
                       "ncc_real_vs_synthetic": round(_ncc(lr, synth), 4),
                       "ncc_real_vs_plain_area": round(_ncc(lr, plain), 4),
                       "spectrum_log_rmse_synthetic": round(spectrum_log_rmse(lr, synth), 4),
                       "spectrum_log_rmse_plain_area": round(spectrum_log_rmse(lr, plain), 4)})
        cy, cx = lr.shape[0] // 2, lr.shape[1] // 2
        h = min(PREVIEW_CROP, lr.shape[0]) // 2
        w = min(PREVIEW_CROP, lr.shape[1]) // 2
        crop = lambda im: im[cy - h:cy + h, cx - w:cx + w]  # noqa: E731
        diff = np.clip(np.abs(crop(lr).astype(np.int16) - crop(synth)) * PREVIEW_DIFF_GAIN, 0, 255).astype(np.uint8)
        rows.append(np.hstack([crop(lr), crop(synth), diff]))
    out_dir.mkdir(parents=True, exist_ok=True)
    width = max(r.shape[1] for r in rows)
    grid = np.vstack([np.pad(r, ((0, 0), (0, width - r.shape[1]))) for r in rows])
    if not cv2.imwrite(str(out_dir / "preview.png"), grid):
        raise OSError("could not write preview.png")
    summary = {"columns": ["real LR", "synthetic LR (pair's own sigma, noise, exposure)", "4x |difference|"],
               "pairs": report}
    (out_dir / "preview.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate and preview the low-mag degradation.")
    sub = parser.add_subparsers(dest="command", required=True)
    cal = sub.add_parser("calibrate")
    cal.add_argument("bundle", type=Path)
    cal.add_argument("out", type=Path)
    cal.add_argument("--fold", required=True, help="a fold name from splits.json, or 'final'")
    prev = sub.add_parser("preview")
    prev.add_argument("bundle", type=Path)
    prev.add_argument("calibration", type=Path)
    prev.add_argument("out_dir", type=Path)
    prev.add_argument("--pairs", type=int, default=6)
    args = parser.parse_args(argv)
    if args.command == "calibrate":
        result = calibrate_bundle(args.bundle, args.fold)
        args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        for label, entry in result["transitions"].items():
            print(f"{label}: {entry['pairs']} pairs, sigma q10/50/90 {entry['sigma_lr_q10_q50_q90']}, "
                  f"noise {entry['noise_std_q10_q50_q90']}")
        return 0
    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    summary = preview(args.bundle, calibration, args.out_dir, args.pairs)
    for row in summary["pairs"]:
        print(f"{row['pair_id']} {row['transition']}: spectrum log-RMSE synthetic "
              f"{row['spectrum_log_rmse_synthetic']} vs plain area {row['spectrum_log_rmse_plain_area']}; "
              f"NCC {row['ncc_real_vs_synthetic']} vs {row['ncc_real_vs_plain_area']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
