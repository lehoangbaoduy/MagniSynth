"""Score the registration matcher against human-derived labels (Unit L).

    python -m magniprep.evaluate OUTPUT_ROOT INPUT_ROOT [--decisions-path P] [--labels-out labels.json]

Read-only with respect to OUTPUT_ROOT and the decisions file.
"""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

from magniprep.labels import DEFAULT_HIT_PX, baseline_matcher, collect_labels, evaluate_labels, summarise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score the matcher against manual anchors and human Accepts")
    parser.add_argument("output_root", type=Path)
    parser.add_argument("input_root", type=Path)
    parser.add_argument("--decisions-path", type=Path, default=None)
    parser.add_argument("--labels-out", type=Path, default=None, help="also write the label set as JSON")
    parser.add_argument("--hit-px", type=float, default=DEFAULT_HIT_PX)
    args = parser.parse_args(argv)

    decisions_path = args.decisions_path or args.output_root.parent / "reviews" / "review_decisions.jsonl"
    labels = collect_labels(args.output_root, decisions_path)
    if args.labels_out is not None:
        args.labels_out.write_text(json.dumps([asdict(label) for label in labels], indent=2))
    if not labels:
        print("No labels found: apply a manual anchor or Accept a crop in the review app first.")
        return 0

    results = evaluate_labels(labels, args.input_root, baseline_matcher, hit_px=args.hit_px)
    print(f"{len(labels)} labels (hit = within {args.hit_px:g} px of the labelled origin)")
    for name, stats in summarise(results).items():
        median = "n/a" if stats["median_error_px"] is None else f"{stats['median_error_px']:.1f}"
        rate = "n/a" if stats["hit_rate"] is None else f"{stats['hit_rate']:.0%}"
        print(f"  {name:14} n={stats['n']:3}  hit_rate={rate:>5}  median_error_px={median}")
    for r in results:
        detail = r.error if r.error else f"error {r.error_px:.0f} px"
        print(f"    {'hit ' if r.hit else 'MISS'} [{r.label.source}] {r.label.high_image} -> {detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
