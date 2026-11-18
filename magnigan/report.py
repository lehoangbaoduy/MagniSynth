"""Evaluation report (GAN-FR32, GAN-FR34, PRD §11): Markdown + HTML from evaluation outputs.

    python -m magnigan.report OUT EVAL_DIR [EVAL_DIR ...] --role gan=model:FT --role no_gan=model:NOGAN \\
        [--ablation model:L0FT,model:L0L1FT] [--review score.json] [--calibration cal.json ...] [--run RUN_DIR ...]

Every number in the report is read from the files given (``summary.json`` and ``metrics.csv`` of
each evaluation, review scores, calibration files, run logs); nothing is estimated or filled in.
A metric that was not computed is shown as "n/a" and makes the corresponding verdict *unknown*,
never a pass.
"""
import argparse
import csv
import html
import json
import math
from pathlib import Path

DISTRIBUTION = ("fid", "kid")
TABLE_KEYS = ("pairs", "patches", "psnr", "ssim", "psnr_norm", "ssim_norm", "lpips", "lpips_norm", "fid", "kid",
              "fid_patches")
SMALL_SAMPLE_PAIRS = 10
FAILURE_ROWS = 5
DEFAULT_ROLES = {"bicubic": "bicubic"}


# ---- success and ablation checks ----

def _missing(entry: dict | None, keys: tuple[str, ...]) -> list[str]:
    return [k for k in keys if entry is None or entry.get(k) is None]


def _lpips_key(a: dict, b: dict) -> str | None:
    """Exposure-matched LPIPS when both have it (the fair target for a normalised model), else raw."""
    for key in ("lpips_norm", "lpips"):
        if a.get(key) is not None and b.get(key) is not None:
            return key
    return None


def _beats(better: dict, worse: dict) -> tuple[bool | None, str]:
    """`better` beats `worse` on LPIPS and on every computed FID/KID; None if LPIPS or both
    distribution metrics are missing."""
    lpips = _lpips_key(better, worse)
    if lpips is None:
        return None, "LPIPS not computed"
    dist = [k for k in DISTRIBUTION if better.get(k) is not None and worse.get(k) is not None]
    if not dist:
        return None, "FID/KID not computed"
    return all(better[k] < worse[k] for k in (lpips, *dist)), ""


def success_check(by_method: dict, roles: dict) -> dict:
    """GAN-FR32 for one (fold, transition): the GAN beats bicubic and the no-GAN model on LPIPS
    and FID/KID; the PSNR/SSIM drop against no-GAN is reported (judged in the report)."""
    gan, bicubic, no_gan = (by_method.get(roles.get(r, "")) for r in ("gan", "bicubic", "no_gan"))
    notes = [f"{r} method {roles.get(r)!r} not evaluated" for r, e in
             (("gan", gan), ("bicubic", bicubic), ("no_gan", no_gan)) if e is None]
    beats_bicubic, why_b = _beats(gan, bicubic) if gan and bicubic else (None, "")
    beats_no_gan, why_n = _beats(gan, no_gan) if gan and no_gan else (None, "")
    notes += [f"{why} (vs {who}): not computed" for why, who in ((why_b, "bicubic"), (why_n, "no-GAN")) if why]
    drops = {}
    for key in ("psnr", "ssim"):
        ok = gan and no_gan and gan.get(key) is not None and no_gan.get(key) is not None
        drops[f"{key}_drop_vs_no_gan"] = round(no_gan[key] - gan[key], 6) if ok else None
    # a definite loss fails whatever else is unknown (review L5); a pass needs both known
    passed = False if False in (beats_bicubic, beats_no_gan) else (
        None if None in (beats_bicubic, beats_no_gan) else True)
    return {"beats_bicubic": beats_bicubic, "beats_no_gan": beats_no_gan, **drops, "passed": passed,
            "note": "; ".join(notes)}


def ablation_check(summary: dict, without: str, with_l1: str) -> dict:
    """PRD §11 per transition: supported if `with_l1` beats `without` on LPIPS and FID/KID in
    every fold that has the transition; unknown if any fold lacks a method or the metrics
    (review M3: one evaluated fold can never make it supported)."""
    verdicts: dict[str, dict] = {}
    for fold, transitions in summary.items():
        for transition, by_method in transitions.items():
            a, b = by_method.get(without), by_method.get(with_l1)
            if a is None or b is None:
                missing = " and ".join(m for m, e in ((without, a), (with_l1, b)) if e is None)
                verdicts.setdefault(transition, {})[fold] = {"beats": None, "note": f"{missing} not evaluated"}
                continue
            ok, why = _beats(b, a)
            verdicts.setdefault(transition, {})[fold] = {"beats": ok, "note": why}
    out = {}
    for transition, folds in verdicts.items():
        values = [v["beats"] for v in folds.values()]
        verdict = None if None in values else all(values)
        out[transition] = {"supported": verdict, "folds": folds}
    return out


# ---- loading ----

def merge_summaries(eval_dirs: list[Path]) -> dict:
    """fold -> transition -> method -> entry. The same entry may appear in several evaluations
    (e.g. bicubic in every per-fold evaluation) only with identical numbers."""
    merged: dict = {}
    for directory in eval_dirs:
        path = Path(directory) / "summary.json"
        if not path.is_file():
            raise FileNotFoundError(f"no evaluation summary at {path}")
        summary = json.loads(path.read_text(encoding="utf-8"))
        for fold, transitions in summary.items():
            for transition, by_method in transitions.items():
                target = merged.setdefault(fold, {}).setdefault(transition, {})
                for method, entry in by_method.items():
                    if method in target and target[method] != entry:
                        raise ValueError(f"{directory}: {fold} / {transition} / {method} differs from an "
                                         "earlier evaluation; evaluate it once or rename the method")
                    target[method] = entry
    return merged


def fold_means(summary: dict) -> dict:
    """transition -> method -> mean over the folds that evaluated it, plus the fold count."""
    acc: dict = {}
    for transitions in summary.values():
        for transition, by_method in transitions.items():
            for method, entry in by_method.items():
                acc.setdefault(transition, {}).setdefault(method, []).append(entry)
    out: dict = {}
    for transition, by_method in acc.items():
        for method, entries in by_method.items():
            mean = {"folds": len(entries)}
            for key in TABLE_KEYS:
                values = [e.get(key) for e in entries]
                mean[key] = None if None in values else round(sum(values) / len(values), 6)
            out.setdefault(transition, {})[method] = mean
    return out


def _failure_rows(eval_dirs: list[Path], method: str | None) -> list[dict]:
    rows = []
    for directory in eval_dirs:
        path = Path(directory) / "metrics.csv"
        if method and path.is_file():
            with open(path, newline="", encoding="utf-8") as handle:
                rows += [r for r in csv.DictReader(handle) if r["method"] == method and _finite(r["psnr"])]
    return sorted(rows, key=lambda r: float(r["psnr"]))[:FAILURE_ROWS]


def _finite(value: str) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _last_jsonl(path: Path) -> dict | None:
    if not path.is_file():
        return None
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return json.loads(lines[-1]) if lines else None


# ---- rendering: one structure, two outputs ----

def _fmt(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def _verdict(value: bool | None, yes: str = "supported", no: str = "not supported") -> str:
    return "unknown (metrics missing)" if value is None else (yes if value else no)


class _Doc:
    def __init__(self, title: str):
        self.title, self.blocks = title, []

    def h(self, text: str):
        self.blocks.append(("h", text))

    def p(self, text: str):
        self.blocks.append(("p", text))

    def table(self, header: list[str], rows: list[list]):
        self.blocks.append(("table", (header, [[_fmt(c) for c in row] for row in rows])))

    def markdown(self) -> str:
        out = [f"# {self.title}", ""]
        for kind, body in self.blocks:
            if kind == "h":
                out += [f"## {body}", ""]
            elif kind == "p":
                out += [body, ""]
            else:
                header, rows = body
                out += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                out += ["| " + " | ".join(c.replace("|", "\\|") for c in row) + " |" for row in rows] + [""]
        return "\n".join(out)

    def html(self) -> str:
        e = html.escape
        out = ["<!doctype html>", "<html lang=\"en\"><head><meta charset=\"utf-8\">",
               f"<title>{e(self.title)}</title><style>body{{font-family:sans-serif;max-width:70em;margin:2em auto;"
               "padding:0 1em}table{border-collapse:collapse;margin:1em 0}td,th{border:1px solid #999;"
               "padding:.25em .5em;text-align:right}th{background:#eee}td:first-child{text-align:left}</style>"
               "</head><body>", f"<h1>{e(self.title)}</h1>"]
        for kind, body in self.blocks:
            if kind == "h":
                out.append(f"<h2>{e(body)}</h2>")
            elif kind == "p":
                out.append(f"<p>{e(body.replace('**', ''))}</p>")
            else:
                header, rows = body
                out.append("<table><tr>" + "".join(f"<th>{e(c)}</th>" for c in header) + "</tr>")
                out += ["<tr>" + "".join(f"<td>{e(c)}</td>" for c in row) + "</tr>" for row in rows]
                out.append("</table>")
        return "\n".join(out + ["</body></html>", ""])


def _metric_table(doc: _Doc, by_method: dict):
    doc.table(["method", *TABLE_KEYS], [[m, *(e.get(k) for k in TABLE_KEYS)] for m, e in sorted(by_method.items())])


def build_report(eval_dirs: list[Path], out_dir: Path, roles: dict, ablation: tuple[str, str] | None = None,
                 review: Path | None = None, calibrations: list[Path] = (), runs: list[Path] = ()) -> Path:
    eval_dirs = [Path(d) for d in eval_dirs]
    roles = {**DEFAULT_ROLES, **roles}
    summary = merge_summaries(eval_dirs)
    doc = _Doc("MagniGAN evaluation report")
    doc.p("All numbers are read from the evaluation outputs listed below; metrics that were not computed are "
          "shown as n/a. Sources: " + ", ".join(f"`{d}`" for d in eval_dirs) + ".")
    doc.p("Roles: " + ", ".join(f"{k} = `{v}`" for k, v in sorted(roles.items())) + ".")

    doc.h("Metrics per fold (held-out specimen)")
    small = []
    for fold, transitions in sorted(summary.items()):
        for transition, by_method in sorted(transitions.items()):
            doc.p(f"**{fold}**, {transition}")
            _metric_table(doc, by_method)
            pairs = max((e.get("pairs") or 0 for e in by_method.values()), default=0)
            if pairs < SMALL_SAMPLE_PAIRS:
                small.append(f"{fold} / {transition} ({pairs} pairs)")
    if small:
        doc.p(f"Small sample warning: fewer than {SMALL_SAMPLE_PAIRS} held-out pairs in " + "; ".join(small)
              + ". Differences there are within what a few images can change.")

    doc.h("Mean across folds")
    for transition, by_method in sorted(fold_means(summary).items()):
        doc.p(f"{transition} (column `folds` = folds that evaluated the method)")
        doc.table(["method", "folds", *TABLE_KEYS],
                  [[m, e["folds"], *(e.get(k) for k in TABLE_KEYS)] for m, e in sorted(by_method.items())])

    doc.h("Success criteria (GAN-FR32)")
    doc.p("The GAN model must beat bicubic and the no-GAN model on LPIPS and FID/KID on the held-out specimen, "
          "without a large PSNR/SSIM loss against the no-GAN model. The drop is listed; what counts as large "
          "is the reader's judgement and is argued in the write-up, not fixed in advance. LPIPS and FID/KID are "
          "taken against the real capture mapped to the input's exposure (lpips_norm when computed), so a "
          "brightness difference between the two captures does not decide the comparison.")
    rows = []
    for fold, transitions in sorted(summary.items()):
        for transition, by_method in sorted(transitions.items()):
            c = success_check(by_method, roles)
            rows.append([fold, transition, c["beats_bicubic"], c["beats_no_gan"], _verdict(c["passed"], "pass", "fail"),
                         c["psnr_drop_vs_no_gan"], c["ssim_drop_vs_no_gan"], c["note"] or "-"])
    doc.table(["fold", "transition", "beats bicubic", "beats no-GAN", "GAN-FR32", "PSNR drop vs no-GAN",
               "SSIM drop vs no-GAN", "note"], rows)

    if ablation:
        without, with_l1 = ablation
        doc.h("Ablation: does pre-training on outside data help? (PRD §11)")
        doc.p(f"Hypothesis: `{with_l1}` beats `{without}` on LPIPS and FID/KID in every fold.")
        for transition, result in sorted(ablation_check(summary, without, with_l1).items()):
            doc.p(f"{transition}: the pre-training hypothesis is {_verdict(result['supported'])}"
                  f" ({len(result['folds'])} fold(s) evaluated both).")
            doc.table(["fold", "L1 beats without", "note"],
                      [[f, v["beats"], v["note"] or "-"] for f, v in sorted(result["folds"].items())])

    failures = _failure_rows(eval_dirs, roles.get("gan"))
    if failures:
        doc.h("Failure cases (lowest PSNR patches of the GAN model)")
        doc.table(["fold", "transition", "pair", "patch", "y", "x", "psnr", "ssim"],
                  [[r["fold"], r["transition"], r["pair_id"], r["patch"], r["y"], r["x"], float(r["psnr"]),
                    float(r["ssim"])] for r in failures])

    if calibrations:
        doc.h("Degradation calibration")
        rows = []
        for path in calibrations:
            cal = json.loads(Path(path).read_text(encoding="utf-8"))
            for transition, t in sorted(cal.get("transitions", {}).items()):
                sigma, noise = t.get("sigma_lr_q10_q50_q90") or [None] * 3, t.get("noise_std_q10_q50_q90") or [None] * 3
                rows.append([Path(path).name, cal.get("fold"), transition, *sigma, *noise,
                             f"{t.get('converged_pairs')}/{t.get('pairs')}"])
        doc.table(["file", "fold", "transition", "sigma q10", "sigma q50", "sigma q90", "noise q10", "noise q50",
                   "noise q90", "converged/pairs"], rows)
        doc.p("sigma is the Gaussian blur in LR pixels; noise is the gray-level standard deviation (D13).")

    if runs:
        doc.h("Training runs (last validation record)")
        rows = []
        for run in runs:
            last = _last_jsonl(Path(run) / "val.jsonl") or {}
            rows.append([Path(run).name, last.get("step"), last.get("kind"), last.get("n"), last.get("psnr"),
                         last.get("ssim")])
        doc.table(["run", "step", "validation kind", "n", "psnr", "ssim"], rows)
        doc.p("Full curves: each run's `log.jsonl` and `val.jsonl`; image strips under `images/`.")

    doc.h("Blind expert review (GAN-FR33)")
    if review:
        scores = json.loads(Path(review).read_text(encoding="utf-8"))
        doc.table(["rater", "answered", "accuracy", "95% CI low", "95% CI high"],
                  [[r, s["n"], s["accuracy"], s["ci95"][0], s["ci95"][1]] for r, s in sorted(scores["raters"].items())])
        doc.p(f"Agreement between raters (Cohen's kappa on correct/incorrect): {_fmt(scores.get('kappa'))}. "
              "An interval that includes 50% means the raters could not tell real from generated.")
    else:
        doc.p("Not run yet: no review scores were given.")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.md").write_text(doc.markdown(), encoding="utf-8")
    (out_dir / "report.html").write_text(doc.html(), encoding="utf-8")
    return out_dir


def _pairs(values: list[str], what: str) -> dict:
    out = {}
    for value in values:
        key, sep, val = value.partition("=")
        if not sep or not key or not val:
            raise SystemExit(f"{what} must be KEY=VALUE, got {value!r}")
        out[key] = val
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("evals", type=Path, nargs="+", help="evaluation output folders (summary.json)")
    parser.add_argument("--role", action="append", default=[],
                        help="ROLE=METHOD for roles gan, no_gan, bicubic (default bicubic=bicubic)")
    parser.add_argument("--ablation", help="WITHOUT_L1,WITH_L1 method names, e.g. model:L0FT,model:L0L1FT")
    parser.add_argument("--review", type=Path, help="scores JSON from `magnigan.review_kit score`")
    parser.add_argument("--calibration", type=Path, action="append", default=[])
    parser.add_argument("--run", type=Path, action="append", default=[], help="training run folder")
    args = parser.parse_args(argv)
    ablation = tuple(args.ablation.split(",")) if args.ablation else None
    if ablation and len(ablation) != 2:
        raise SystemExit("--ablation needs exactly two method names")
    out = build_report(args.evals, args.out, _pairs(args.role, "--role"), ablation, args.review,
                       args.calibration, args.run)
    print(f"[report] wrote {out / 'report.md'} and {out / 'report.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
