"""Evaluate upscaling methods on each fold's held-out specimen (GAN-FR30-31, PRD R4).

    python -m magnigan.evaluate BUNDLE OUT --methods bicubic,lanczos,model:L0 \\
        --model L0=models/realesrgan_x2plus_gray [--patch 128] [--patches 4] [--lpips]

Only the **test** pairs of each fold are scored -- never a training or validation pair.
Each pair is scored on a fixed, deterministic grid of patches whose HR footprint is
entirely valid (``mask``), so CPU runs stay tractable; every method sees the same
patches. A model method runs on the patch plus ``context`` LR pixels of surroundings
and is cropped back, so patch borders do not penalise it. Writes ``metrics.csv`` (one
row per pair, method and patch), ``summary.json`` (means per fold, transition and
method) and ``report.md``. Numbers are only as meaningful as the models evaluated:
anything trained in a local smoke run says nothing about quality.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from magnigan.baselines import METHODS as CLASSICAL
from magnigan.baselines import upscale_classical
from magnigan.fid import frechet_distance, kernel_distance
from magnigan.metrics import DEFAULT_MAX_SHIFT, pair_metrics
from magnigan.normalise import IntensityMap, apply_intensity_map
from magnigan.tiling import DEFAULT_CONTEXT as CONTEXT

DEFAULT_PATCH = 128
DEFAULT_PATCHES = 4
UNFOLDED = "none"   # a model card fold meaning "not trained on any fold's data" (e.g. L0)
SMALL_N = 10
METRIC_KEYS = ("psnr", "ssim", "psnr_norm", "ssim_norm", "lpips", "lpips_norm")
CHAIN_STEPS = 2          # chain:NAME applies a x2 model twice (5x->20x = 5x->10x->20x)
MIN_FID_PATCHES = 20     # below this a 2048-d covariance is noise (review M2); FID/KID -> None
FIELDS = ("fold", "transition", "specimen", "pair_id", "method", "patch", "y", "x",
          "psnr", "ssim", "psnr_norm", "ssim_norm", "lpips", "lpips_norm", "shift_dx", "shift_dy")


def patch_grid(hr_mask: np.ndarray, patch: int, count: int, scale: int) -> list[tuple[int, int]]:
    """Up to `count` LR patch corners (y, x) on a regular grid whose HR footprint is fully
    valid, spread evenly over the valid candidates; deterministic."""
    lr_h, lr_w = hr_mask.shape[0] // scale, hr_mask.shape[1] // scale
    candidates = [(y, x) for y in range(0, lr_h - patch + 1, patch) for x in range(0, lr_w - patch + 1, patch)
                  if hr_mask[y * scale:(y + patch) * scale, x * scale:(x + patch) * scale].all()]
    if len(candidates) <= count:
        return candidates
    picks = np.linspace(0, len(candidates) - 1, count).round().astype(int)
    return [candidates[i] for i in picks]


def _read(bundle: Path, rel: str) -> np.ndarray:
    image = cv2.imread(str(bundle / rel), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"cannot read {rel}")
    return image


class _Methods:
    """Resolves method names: classical baselines, or ``model:NAME`` with a model card."""

    def __init__(self, names: list[str], model_dirs: dict[str, Path], bundle_scale: int):
        self.names = names
        self.nets: dict[str, tuple] = {}
        for name in names:
            if name in CLASSICAL:
                continue
            kind, _, key = name.partition(":")
            if kind not in ("model", "chain") or not key or key not in model_dirs:
                raise ValueError(f"method {name!r} needs a model card: use model:NAME or chain:NAME "
                                 "with --model NAME=DIR")
            from magnigan.model_card import load_generator
            net, card = load_generator(model_dirs[key])
            effective = card.scale ** CHAIN_STEPS if kind == "chain" else card.scale
            if effective != bundle_scale:   # refuse before any work (review M6)
                raise ValueError(f"{name} is a x{card.scale} model ({kind}); this bundle is x{bundle_scale}")
            self.nets[name] = (net, card)

    def applies(self, name: str, fold: str) -> bool:
        """A model trained for fold F has seen every other specimen, so it is scored only on
        F's held-out specimen (review M5); untrained models and baselines on every fold."""
        return name in CLASSICAL or self.nets[name][1].fold in (UNFOLDED, fold)

    def notes(self) -> list[str]:
        return [f"- `{name}` was trained on fold `{card.fold}`'s training data, so it is scored only on that "
                "fold's held-out specimen." for name, (_, card) in self.nets.items() if card.fold != UNFOLDED]

    def upscale(self, name: str, lr: np.ndarray, y: int, x: int, patch: int, scale: int) -> np.ndarray:
        y0, x0 = max(0, y - CONTEXT), max(0, x - CONTEXT)
        y1, x1 = min(lr.shape[0], y + patch + CONTEXT), min(lr.shape[1], x + patch + CONTEXT)
        region = lr[y0:y1, x0:x1]
        if name in CLASSICAL:
            up = upscale_classical(region, scale, name)
        else:
            from magnigan.infer import upscale_image
            net = self.nets[name][0]
            if name.startswith("chain:"):
                step = round(scale ** (1 / CHAIN_STEPS))
                up = upscale_image(upscale_image(region, net, step), net, step)
            else:
                up = upscale_image(region, net, scale)
        oy, ox = (y - y0) * scale, (x - x0) * scale
        return up[oy:oy + patch * scale, ox:ox + patch * scale]


def _score_pair(pair: dict, fold: str, bundle: Path, methods: _Methods, patch: int, count: int,
                max_shift: int, with_lpips: bool, collected: dict | None = None) -> list[dict]:
    lr, hr, mask = (_read(bundle, pair[k]) for k in ("lr", "hr", "mask"))
    scale = pair["scale"]
    label = f"{pair['transition'][0]}x->{pair['transition'][1]}x"
    imap = IntensityMap.from_dict(pair["intensity"])
    rows = []
    for index, (y, x) in enumerate(patch_grid(mask > 0, patch, count, scale)):
        sl = (slice(y * scale, (y + patch) * scale), slice(x * scale, (x + patch) * scale))
        for name in (n for n in methods.names if methods.applies(n, fold)):
            out = methods.upscale(name, lr, y, x, patch, scale)
            valid = (mask[sl] > 0).astype(np.uint8)
            m = pair_metrics(out, hr[sl], mask=valid, max_shift=max_shift, with_lpips=with_lpips)
            # GAN-FR5: also against the HR mapped to the LR's exposure, the target a normalised model learns
            target = apply_intensity_map(hr[sl], imap)
            norm = pair_metrics(out, target, mask=valid, max_shift=max_shift, with_lpips=with_lpips)
            rows.append({"fold": fold, "transition": label, "specimen": pair["specimen"], "pair_id": pair["id"],
                         "method": name, "patch": index, "y": y, "x": x, "psnr": m["psnr"], "ssim": m["ssim"],
                         "psnr_norm": norm["psnr"], "ssim_norm": norm["ssim"],
                         "lpips": m["lpips"], "lpips_norm": norm["lpips"], "shift_dx": m["shift"][0], "shift_dy": m["shift"][1]})
            if collected is not None:
                group = collected.setdefault((fold, label, name), ([], []))
                group[0].append(out)
                group[1].append(target)   # exposure-matched, like psnr_norm (review M1)
    return rows


def _distribution_scores(collected: dict, extractor, min_patches: int = MIN_FID_PATCHES) -> dict:
    """FID and KID per (fold, transition, method) against the exposure-matched real patches;
    None below `min_patches` (the patch count is always recorded)."""
    scores = {}
    for key, (outs, reals) in collected.items():
        if len(outs) < min_patches:
            scores[key] = {"fid": None, "kid": None, "fid_patches": len(outs)}
            continue
        fo, fr = extractor(outs), extractor(reals)
        scores[key] = {"fid": round(frechet_distance(fo, fr), 4), "kid": round(kernel_distance(fo, fr), 6),
                       "fid_patches": len(outs)}
    return scores


def _summarise(rows: list[dict], distribution: dict | None = None) -> dict:
    summary: dict = {}
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault((row["fold"], row["transition"], row["method"]), []).append(row)
    for (fold, transition, method), members in sorted(groups.items()):
        entry = {"pairs": len({r["pair_id"] for r in members}), "patches": len(members)}
        for key in METRIC_KEYS:
            values = [r[key] for r in members if r[key] is not None]
            entry[key] = round(float(np.mean(values)), 4) if values else None
        entry.update((distribution or {}).get((fold, transition, method), {"fid": None, "kid": None,
                                                                         "fid_patches": 0}))
        summary.setdefault(fold, {}).setdefault(transition, {})[method] = entry
    return summary


def _report(summary: dict, bundle_counts: dict, methods: list[str], notes: list[str]) -> str:
    lines = ["# MagniGAN evaluation", "",
             "Scored on each fold's held-out specimen only (leave-one-specimen-out). PSNR/SSIM allow a "
             f"+-{DEFAULT_MAX_SHIFT} px shift; LPIPS lower is better. Quality claims hold only for models trained "
             "on real runs, never for local smoke runs.", "", *notes, ""]
    for fold, transitions in summary.items():
        lines += [f"## {fold}", ""]
        for transition, by_method in transitions.items():
            total = sum(bundle_counts.get(transition, {}).values())
            warn = f" -- small sample: {total} pairs in the bundle (< {SMALL_N})" if total < SMALL_N else ""
            lines += [f"### {transition}{warn}", "", "| method | pairs | patches | PSNR | SSIM | LPIPS |",
                      "|---|---|---|---|---|---|"]
            for method in methods:
                e = by_method.get(method)
                if e:
                    lines.append(f"| {method} | {e['pairs']} | {e['patches']} | {e['psnr']} | {e['ssim']} | "
                                 f"{e['lpips'] if e['lpips'] is not None else '-'} |")
            lines.append("")
    return "\n".join(lines) + "\n"


def evaluate_methods(bundle: Path, out_dir: Path, methods: list[str], patch: int = DEFAULT_PATCH,
                     patches_per_pair: int = DEFAULT_PATCHES, max_shift: int = DEFAULT_MAX_SHIFT,
                     with_lpips: bool = False, model_dirs: dict[str, Path] | None = None,
                     fid_extractor=None, fid_min_patches: int = MIN_FID_PATCHES) -> dict:
    """`fid_extractor`: callable(list of uint8 patches) -> (N, D) features; enables FID/KID."""
    bundle, out_dir = Path(bundle), Path(out_dir)
    stats = json.loads((bundle / "stats.json").read_text(encoding="utf-8"))
    resolved = _Methods(methods, {k: Path(v) for k, v in (model_dirs or {}).items()}, stats["scale"])
    pairs = {p["id"]: p for p in map(json.loads, (bundle / "pairs.jsonl").read_text(encoding="utf-8").splitlines())}
    splits = json.loads((bundle / "splits.json").read_text(encoding="utf-8"))
    collected = {} if fid_extractor is not None else None
    rows = [row for fold in splits["folds"] for pid in fold["test"]
            for row in _score_pair(pairs[pid], fold["name"], bundle, resolved, patch, patches_per_pair,
                                   max_shift, with_lpips, collected)]
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "metrics.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summary = _summarise(rows, _distribution_scores(collected, fid_extractor, fid_min_patches) if collected is not None else None)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out_dir / "report.md").write_text(_report(summary, stats["counts"], methods, resolved.notes()),
                                       encoding="utf-8")
    return summary


def _model_dirs(specs: list[str]) -> dict[str, Path]:
    out = {}
    for spec in specs:
        name, _, folder = spec.partition("=")
        if not name or not folder:
            raise SystemExit(f"--model expects NAME=DIR, got {spec!r}")
        out[name] = Path(folder)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score upscaling methods on held-out specimens.")
    parser.add_argument("bundle", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--methods", default="bicubic,lanczos",
                        help="comma list: bicubic, lanczos, model:NAME, chain:NAME (a x2 model twice on x4)")
    parser.add_argument("--model", action="append", default=[], help="NAME=DIR of an installed model card")
    parser.add_argument("--patch", type=int, default=DEFAULT_PATCH, help="LR patch side")
    parser.add_argument("--patches", type=int, default=DEFAULT_PATCHES, help="patches per pair")
    parser.add_argument("--max-shift", type=int, default=DEFAULT_MAX_SHIFT)
    parser.add_argument("--lpips", action="store_true", help="also compute LPIPS (downloads its backbone once)")
    parser.add_argument("--fid", action="store_true", help="also compute FID/KID (Inception-v3 downloads once)")
    parser.add_argument("--fid-min-patches", type=int, default=MIN_FID_PATCHES,
                        help="FID/KID are reported only for groups with at least this many patches")
    args = parser.parse_args(argv)
    fid_extractor = None
    if args.fid:
        from magnigan.fid import InceptionFeatures
        fid_extractor = InceptionFeatures()
    evaluate_methods(args.bundle, args.out, [m for m in args.methods.split(",") if m], args.patch, args.patches,
                     args.max_shift, args.lpips, _model_dirs(args.model), fid_extractor,
                     args.fid_min_patches)
    print(f"wrote {args.out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
