"""List every object with its upload/analysis state (upload_features_PRD UP-FR34).

    python -m magniprep.object_status OUTPUT_ROOT INPUT_ROOT [--json]

Read-only. Used by the owner (and by plan/pull_uploads_fly.sh over SSH) to
see which objects are awaiting analysis or have new images since their last
analysis. Only top-level folders of INPUT_ROOT are listed -- the same depth
the batch CLI's discovery uses and the only depth the app creates objects at.
"""
import argparse
import json
import sys
from pathlib import Path

from magniprep.object_state import ObjectNotFoundError, object_status

ERROR_STATE = "error"


def _row(output_root: Path, input_root: Path, name: str) -> dict | None:
    """One object's row; None when the folder is not an object inside the root
    (e.g. a symlink leading out). Any other failure becomes an "error" row, so
    one bad object never hides every other object's state."""
    try:
        status = object_status(input_root, output_root, name)
    except ObjectNotFoundError:
        return None
    except (ValueError, OSError) as exc:
        return {"name": name, "state": ERROR_STATE, "new_count": 0,
                "first_problem": f"{type(exc).__name__}: {exc}", "new_images": []}
    return {
        "name": status.name,
        "state": status.state,
        "new_count": status.new_count,
        "first_problem": status.first_problem,
        "new_images": [image.path for image in status.images if image.is_new],
    }


def object_rows(output_root: Path, input_root: Path) -> list[dict]:
    folders = sorted(p.name for p in input_root.iterdir() if p.is_dir() and not p.name.startswith("."))
    rows = (_row(output_root, input_root, name) for name in folders)
    return [row for row in rows if row is not None]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Show each object's upload/analysis state (read-only)")
    parser.add_argument("output_root", type=Path)
    parser.add_argument("input_root", type=Path)
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args(argv)
    if not args.input_root.is_dir():
        print(f"input root is not a folder: {args.input_root}", file=sys.stderr)
        return 2
    rows = object_rows(args.output_root, args.input_root)
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    for row in rows:
        detail = f" ({row['new_count']} new)" if row["new_count"] else ""
        problem = f" -- {row['first_problem']}" if row["first_problem"] else ""
        print(f"{row['state']:<18} {row['name']}{detail}{problem}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
