"""Ground-truth labels for judging registration changes (Unit L, plan §13).

There is no validated way to tell a correct automatic match from a wrong
one (see config.py), so every proposed improvement needs something to be
measured against. The only ground truth this project produces is human
judgement, so labels are harvested from it:

- `manual_anchor`: the operator clicked the same point on both images and
  applied the anchor (strong evidence).
- `accepted`: the operator pressed Accept on an automatic crop (weaker: a
  quick Accept can be wrong, and the crop being judged is the matcher's own
  output, so scoring the *current* matcher against these is circular; they
  are useful for detecting regressions in a changed matcher).

A decision only counts while it still describes the manifest's record: an
Accept given to an earlier run, or to a box that has since changed, is
stale after a reprocess and is ignored.

The label position is the tile's origin in low-mag pixels. For a partial
manual anchor that is the *intended* (possibly negative) origin, not the
clipped crop's.
"""
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

from magniprep.geometry import CropBox
from magniprep.imaging import load_grayscale
from magniprep.manifest import read_manifest_json
from magniprep.registration import RegistrationConfig, register
from magniprep.review_actions import _safe_resolve_relative
from magniprep.review_store import RESET_DECISION, compute_pair_key, read_decision_history

LabelSource = Literal["manual_anchor", "accepted"]
Matcher = Callable[..., tuple[int, int]]  # (low_img, high_img, scale) -> (x_min, y_min)

DEFAULT_HIT_PX = 25.0  # same tolerance as the SIFT agreement check


@dataclass(frozen=True)
class LabelledPair:
    pair_key: str
    sample: str
    low_mag: int
    high_mag: int
    low_image: str
    high_image: str
    x_min: int
    y_min: int
    source: LabelSource


@dataclass(frozen=True)
class LabelResult:
    label: LabelledPair
    predicted_x: int | None
    predicted_y: int | None
    error_px: float | None
    hit: bool
    error: str | None


def _latest_decisions(decisions_path: Path) -> tuple[dict, dict]:
    """(latest counting resets, latest ignoring resets) per pair key."""
    with_resets: dict = {}
    without_resets: dict = {}
    for decision in read_decision_history(Path(decisions_path)):
        with_resets[decision.pair_key] = decision
        if decision.decision != RESET_DECISION:
            without_resets[decision.pair_key] = decision
    return with_resets, without_resets


def collect_labels(output_root: Path, decisions_path: Path) -> list[LabelledPair]:
    """A "reset all" returns Accepts to pending, which withdraws them as
    labels (they were only a quick judgement); a manual anchor is a
    deliberate human placement, so it stays a label through a reset and
    is dropped only by a later explicit rejection."""
    with_resets, without_resets = _latest_decisions(decisions_path)
    labels: list[LabelledPair] = []
    for manifest_path in sorted(Path(output_root).glob("**/manifest.json")):
        for record in read_manifest_json(manifest_path):
            if record.crop_box is None:
                continue
            key = compute_pair_key(record.sample, record.low_mag, record.high_mag, record.high_image)
            is_anchor = record.registration_method == "manual_anchor"
            if not is_anchor and record.intended_box is not None:
                # Unit U: an automatic out_of_frame/skipped_out_of_bounds
                # crop is a heuristic reconstruction (the box shifted by an
                # estimated overhang, or just the out-of-bounds box as-is)
                # with synthetic background fill standing in for part of
                # it, not a verified pixel match -- a human Accept on one
                # is not the same evidence as an Accept on a normal
                # in-bounds automatic crop, so it must not become a label
                # at all (same rationale as excluding no_plausible_match
                # from padding in the first place: a heuristic guess must
                # not masquerade as ground truth). A manual anchor's own
                # intended_box (Unit P's overhang case) is unaffected --
                # that's a deliberate human placement, handled below.
                continue
            decision = (without_resets if is_anchor else with_resets).get(key)
            if (
                decision is None or decision.decision != "accept"
                or decision.reviewed_run_id != record.run_id
                or decision.reviewed_crop_box != record.crop_box
            ):
                continue
            origin: CropBox = record.intended_box if (is_anchor and record.intended_box) else record.crop_box
            labels.append(LabelledPair(
                pair_key=key, sample=record.sample, low_mag=record.low_mag, high_mag=record.high_mag,
                low_image=record.low_image or "", high_image=record.high_image,
                x_min=origin.x_min, y_min=origin.y_min,
                source="manual_anchor" if is_anchor else "accepted",
            ))
    return labels


def baseline_matcher(low_img, high_img, scale: float, config: RegistrationConfig = RegistrationConfig()) -> tuple[int, int]:
    """The production matcher: direct pyramid NCC of the scaled tile."""
    result = register(low_img, high_img, scale, config)
    return result.x_min, result.y_min


def _score(label: LabelledPair, input_root: Path, matcher: Matcher, hit_px: float) -> LabelResult:
    try:
        low = load_grayscale(_safe_resolve_relative(input_root, label.low_image))
        high = load_grayscale(_safe_resolve_relative(input_root, label.high_image))
        x, y = matcher(low, high, label.low_mag / label.high_mag)
    except (ValueError, OSError) as e:
        return LabelResult(label, None, None, None, False, str(e))
    error_px = float(((x - label.x_min) ** 2 + (y - label.y_min) ** 2) ** 0.5)
    return LabelResult(label, x, y, error_px, error_px <= hit_px, None)


def evaluate_labels(
    labels: list[LabelledPair], input_root: Path, matcher: Matcher, hit_px: float = DEFAULT_HIT_PX,
) -> list[LabelResult]:
    """Scores `matcher` on every label. A matcher failure or unreadable
    image is a miss with the reason recorded, never an exception."""
    return [_score(label, Path(input_root), matcher, hit_px) for label in labels]


def _stats(results: list[LabelResult]) -> dict:
    errors = [r.error_px for r in results if r.error_px is not None]
    return {
        "n": len(results),
        "hit_rate": sum(r.hit for r in results) / len(results) if results else None,
        "median_error_px": statistics.median(errors) if errors else None,
    }


def summarise(results: list[LabelResult]) -> dict[str, dict]:
    """Per-source and overall hit rate / median error. Sources are kept
    apart because Accepts are weaker evidence than anchors."""
    summary = {"all": _stats(results)}
    for source in sorted({r.label.source for r in results}):
        summary[source] = _stats([r for r in results if r.label.source == source])
    return summary
