"""Review queue: human accept/regenerate decisions on crop pairs (spec
MAGNI-DOM-006).

Design notes (resolving open questions this spec doesn't itself answer):

- `compute_pair_key` deliberately excludes `low_image` from a review item's
  identity, keying only on (sample, low_mag, high_mag, high_image).
  `low_image` is the algorithm's ANSWER for a given pair, not the pair's
  identity -- candidate selection (pipeline.py's select_low_mag_candidate)
  can legitimately choose a different low-mag parent on a re-run, which
  would silently re-key (and orphan) an in-flight review/regenerate note
  if low_image were part of the key.

- `save_review`/`read_decision_history`/`read_latest_decisions` all take
  `decisions_path` as an explicit argument, never derived from
  `output_root`. This project's own real-data verification workflow does
  `rm -rf output && rerun` -- a decisions file living under `output_root`
  would be destroyed by exactly the operation this store exists to survive.

- Decision history is append-only JSONL, not last-write-wins-only storage:
  a reviewer can click Regenerate more than once with different notes on
  the same pair as investigation proceeds, and that history is what makes
  the investigation possible. `read_latest_decisions` derives the
  last-write-wins "current status" view on top of the same file for the
  queue UI; `read_decision_history` exposes the full trail.

- Each ReviewDecision snapshots the item's low_image/crop_box/confidence/
  run_id AT REVIEW TIME ("what I reviewed"), rather than only storing the
  pair_key -- so a later re-run that changes the algorithm's answer for
  the same pair_key doesn't retroactively change what a past review was
  actually looking at.
"""
import hashlib
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from magniprep.geometry import CropBox
from magniprep.manifest import ManifestRecord, read_manifest_json

VALID_DECISIONS = ("accept", "regenerate", "manual_needed")
# Not a review outcome: an append-only marker meaning "back to pending".
# Written only by reset_all_reviews, never accepted from /api/review.
RESET_DECISION = "reset"
DEFAULT_ACTOR = "human"


@dataclass(frozen=True)
class ReviewItem:
    pair_key: str
    sample: str
    low_mag: int
    high_mag: int
    high_image: str
    low_image: str | None
    # None only for an out_of_frame pair (Unit K): no valid crop exists.
    output_crop_path: str | None
    crop_box: CropBox | None
    confidence: float | None
    status: str
    reason: str | None
    run_id: str
    # Unit K verification results, copied from the manifest record.
    out_of_frame_overhang_x: int | None = None
    out_of_frame_overhang_y: int | None = None
    sift_agreement: str | None = None
    sift_dx: float | None = None
    sift_dy: float | None = None
    sift_inliers: int | None = None
    # Set whenever padding was applied (Unit P manual-anchor overhang, or
    # Unit U automatic out_of_frame/skipped_out_of_bounds) -- crop_box then
    # equals intended_box exactly, except for a record written before Unit
    # U existed, where crop_box is genuinely narrower (only the in-frame
    # part was ever cropped).
    intended_box: CropBox | None = None
    # Unit O: neighbour-tile layout suggestion (low-mag pixels), if computed.
    layout_x: int | None = None
    layout_y: int | None = None
    layout_agreeing_tiles: int | None = None


@dataclass(frozen=True)
class ReviewDecision:
    pair_key: str
    decision: str
    notes: str | None
    reviewed_at: str
    reviewed_low_image: str | None
    reviewed_crop_box: CropBox | None
    reviewed_confidence: float | None
    reviewed_run_id: str
    # Who made this decision -- "human" (a browser click, the default for
    # every call through the review app's HTTP path) or "claude-code" (an
    # investigation pass acting on a Regenerate note). Needed once a
    # decision can come from two different sources: Phase 7 sign-off
    # depends on knowing which decisions were the stakeholder's own.
    actor: str = DEFAULT_ACTOR


def compute_pair_key(sample: str, low_mag: int, high_mag: int, high_image: str) -> str:
    raw = f"{sample}|{low_mag}|{high_mag}|{high_image}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _item_from_record(record: ManifestRecord) -> ReviewItem:
    return ReviewItem(
        pair_key=compute_pair_key(record.sample, record.low_mag, record.high_mag, record.high_image),
        sample=record.sample,
        low_mag=record.low_mag,
        high_mag=record.high_mag,
        high_image=record.high_image,
        low_image=record.low_image,
        output_crop_path=record.output_crop_path,
        crop_box=record.crop_box,
        confidence=record.confidence,
        status=record.status,
        reason=record.reason,
        run_id=record.run_id,
        out_of_frame_overhang_x=record.out_of_frame_overhang_x,
        out_of_frame_overhang_y=record.out_of_frame_overhang_y,
        sift_agreement=record.sift_agreement,
        sift_dx=record.sift_dx,
        sift_dy=record.sift_dy,
        sift_inliers=record.sift_inliers,
        intended_box=record.intended_box,
        layout_x=record.layout_x,
        layout_y=record.layout_y,
        layout_agreeing_tiles=record.layout_agreeing_tiles,
    )


def load_review_queue(output_root: Path) -> list[ReviewItem]:
    """Every manifest.json under output_root, reduced to one ReviewItem per
    review-item identity. Filtering on `output_crop_path is not None` both
    selects "there is a real crop file to look at" and, as a side effect,
    excludes the level-scoped records (crop_box/output_crop_path=None)
    that can appear in more than one pair directory's manifest -- see
    pipeline.py's run_sample. The explicit `seen` set below is defense in
    depth on top of that, not the only guard against duplicates.
    """
    output_root = Path(output_root)
    seen: set[str] = set()
    items: list[ReviewItem] = []
    for manifest_path in sorted(output_root.glob("**/manifest.json")):
        for record in read_manifest_json(manifest_path):
            # An out_of_frame pair has no crop by design but is exactly the
            # kind of pair a human must see, so it is the one crop-less
            # status that is queued.
            if record.output_crop_path is None and record.status != "out_of_frame":
                continue
            item = _item_from_record(record)
            if item.pair_key in seen:
                continue
            seen.add(item.pair_key)
            items.append(item)
    items.sort(key=lambda i: (i.sample, i.low_mag, i.high_mag, i.high_image))
    return items


def save_review(
    decisions_path: Path, item: ReviewItem, decision: str, notes: str | None = None,
    actor: str = DEFAULT_ACTOR,
) -> ReviewDecision:
    """Appends one JSONL line to decisions_path. Never overwrites -- see
    module docstring for why this is append-only and path-independent of
    output_root."""
    if decision not in VALID_DECISIONS and decision != RESET_DECISION:
        raise ValueError(f"decision must be one of {VALID_DECISIONS}, got {decision!r}")
    record = ReviewDecision(
        pair_key=item.pair_key,
        decision=decision,
        notes=notes,
        reviewed_at=datetime.now(timezone.utc).isoformat(),
        reviewed_low_image=item.low_image,
        reviewed_crop_box=item.crop_box,
        reviewed_confidence=item.confidence,
        reviewed_run_id=item.run_id,
        actor=actor,
    )
    decisions_path = Path(decisions_path)
    decisions_path.parent.mkdir(parents=True, exist_ok=True)
    with decisions_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(record)) + "\n")
    return record


def _decision_from_json_dict(data: dict) -> ReviewDecision:
    crop_box = data["reviewed_crop_box"]
    return ReviewDecision(
        pair_key=data["pair_key"],
        decision=data["decision"],
        notes=data["notes"],
        reviewed_at=data["reviewed_at"],
        reviewed_low_image=data["reviewed_low_image"],
        reviewed_crop_box=CropBox(**crop_box) if crop_box is not None else None,
        reviewed_confidence=data["reviewed_confidence"],
        reviewed_run_id=data["reviewed_run_id"],
        # .get(), not [] -- every real decision line written before this
        # field existed has no "actor" key at all; those must keep parsing
        # as "human", not get treated as a corrupt line.
        actor=data.get("actor", DEFAULT_ACTOR),
    )


def read_decision_history(decisions_path: Path, pair_key: str | None = None) -> list[ReviewDecision]:
    """Full append-only history, oldest first. Pass pair_key to filter to
    one review item -- this is what a Regenerate investigation reads to
    see every prior note on that pair, not just the latest one."""
    decisions_path = Path(decisions_path)
    if not decisions_path.is_file():
        return []
    history = []
    for line_num, line in enumerate(decisions_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        # A partial append from a killed process, a full disk, or a manual
        # edit can leave one malformed line -- never let one corrupt
        # record take down the whole read (every other decision in the
        # file is still good data). Reported to stderr, not silently
        # dropped, per this project's own "never silently swallow errors"
        # rule -- the operator running this locally sees it in their own
        # terminal.
        try:
            data = json.loads(line)
            record = _decision_from_json_dict(data)
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            print(f"[review_store] skipping corrupt line {line_num} in {decisions_path}: {e}", file=sys.stderr)
            continue
        if pair_key is not None and record.pair_key != pair_key:
            continue
        history.append(record)
    return history


def read_latest_decisions(decisions_path: Path, include_resets: bool = False) -> dict[str, ReviewDecision]:
    """Last-write-wins view (one entry per pair_key) for the queue UI's
    "current status" column -- built on top of the same append-only file
    read_decision_history exposes in full. A pair whose latest entry is a
    reset marker is pending, i.e. absent here (unless `include_resets`)."""
    latest: dict[str, ReviewDecision] = {}
    for record in read_decision_history(decisions_path):
        latest[record.pair_key] = record
    if include_resets:
        return latest
    return {key: d for key, d in latest.items() if d.decision != RESET_DECISION}


def reset_all_reviews(
    output_root: Path, decisions_path: Path, actor: str = DEFAULT_ACTOR, sample: str | None = None
) -> int:
    """Returns every reviewed pair to pending by appending a reset marker
    for it (history is never rewritten; manifests and crops are untouched).
    Returns how many pairs were reset; pairs already pending are skipped, so
    a repeat call resets 0. With `sample`, only that object's pairs are reset."""
    reviewed = read_latest_decisions(decisions_path)
    count = 0
    for item in load_review_queue(output_root):
        if sample is not None and item.sample != sample:
            continue
        if item.pair_key in reviewed:
            save_review(decisions_path, item, RESET_DECISION, notes="reset all reviews", actor=actor)
            count += 1
    return count
