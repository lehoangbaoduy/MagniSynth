"""Leave-one-specimen-out folds, validation by spatial region, leakage checks
(GAN-FR6, GAN-NFR2, PRD R4; edge cases E3 and E13).

With two specimens, a random patch split would put neighbouring pixels of the
same specimen in train and test and overstate quality. Here the unit of
evaluation is the specimen. With fewer than two specimens there are no folds at
all -- the caller reports that instead of falling back to a random split.

Validation (checkpoint selection only, never reported as a result) is made of
*whole pairs*, chosen **per transition** within each training specimen at one
spatial edge (largest x, then y) -- crop positions live in each parent image's
own pixels, so they are only comparable within a transition (review M2). A
training pair that shares any image with a validation pair is moved to
``dropped`` (e.g. a 10x tile that is the HR of a 5x->10x training pair and the
LR of a 10x->20x validation pair). The specimen's lowest-magnification frame is
exempt: every pair of the specimen touches it.
"""
import math
from dataclasses import asdict, dataclass, field

NO_TEST = None


class LeakageError(AssertionError):
    """A pair from the held-out specimen was used to fit something (GAN-NFR2)."""


@dataclass(frozen=True)
class Fold:
    name: str
    test_specimen: str | None
    train: list[str]
    val: list[str]
    test: list[str]
    dropped: list[str] = field(default_factory=list)   # training pairs sharing an image with validation

    def to_dict(self) -> dict:
        return asdict(self)


def _by_specimen(pairs: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for pair in sorted(pairs, key=lambda p: (p["specimen"], p["id"])):
        grouped.setdefault(pair["specimen"], []).append(pair)
    return grouped


def _validation_ids(specimen_pairs: list[dict], val_fraction: float) -> list[str]:
    """The floor(fraction * n) pairs (at least 1, at most n - 1) at the largest-x (then y, then
    id) edge; none for n < 2, so every training specimen keeps at least one training pair."""
    n = len(specimen_pairs)
    if n < 2 or val_fraction <= 0:
        return []
    count = min(n - 1, max(1, math.floor(n * val_fraction)))
    edge_first = sorted(specimen_pairs, key=lambda p: (-p["position"][0], -p["position"][1], p["id"]))
    return sorted(p["id"] for p in edge_first[:count])


def _by_transition(pairs: list[dict]) -> dict[tuple, list[dict]]:
    grouped: dict[tuple, list[dict]] = {}
    for pair in pairs:
        grouped.setdefault(tuple(pair.get("transition") or ()), []).append(pair)
    return grouped


def _images_above(pair: dict, lowest_mag: int | None) -> set[str]:
    """The pair's source images, except those at the specimen's lowest magnification."""
    source = pair.get("source") or {}
    transition = pair.get("transition") or (None, None)
    named = ((source.get("low_image"), transition[0]), (source.get("high_image"), transition[1]))
    return {name for name, mag in named if name and mag != lowest_mag}


def _split_specimen(pairs: list[dict], val_fraction: float) -> tuple[list[str], list[str], list[str]]:
    val_ids = {pid for group in _by_transition(pairs).values() for pid in _validation_ids(group, val_fraction)}
    mags = [p["transition"][0] for p in pairs if p.get("transition")]
    lowest = min(mags) if mags else None
    val_images = {img for p in pairs if p["id"] in val_ids for img in _images_above(p, lowest)}
    train, dropped = [], []
    for pair in pairs:
        if pair["id"] in val_ids:
            continue
        (dropped if _images_above(pair, lowest) & val_images else train).append(pair["id"])
    return train, sorted(val_ids), dropped


def _split_training(training: dict[str, list[dict]],
                    val_fraction: float) -> tuple[list[str], list[str], list[str]]:
    train: list[str] = []
    val: list[str] = []
    dropped: list[str] = []
    for specimen_pairs in training.values():
        t, v, d = _split_specimen(specimen_pairs, val_fraction)
        train, val, dropped = train + t, val + v, dropped + d
    return sorted(train), sorted(val), sorted(dropped)


def loso_available(pairs: list[dict]) -> bool:
    return len({p["specimen"] for p in pairs}) >= 2


def make_folds(pairs: list[dict], val_fraction: float) -> list[Fold]:
    """One fold per specimen (sorted by name); [] when fewer than two specimens."""
    grouped = _by_specimen(pairs)
    if len(grouped) < 2:
        return []
    folds = []
    for test_specimen, test_pairs in grouped.items():
        training = {s: ps for s, ps in grouped.items() if s != test_specimen}
        train, val, dropped = _split_training(training, val_fraction)
        folds.append(Fold(f"test={test_specimen}", test_specimen, train, val,
                          sorted(p["id"] for p in test_pairs), dropped))
    return folds


def final_fold(pairs: list[dict], val_fraction: float) -> Fold:
    """Train on every specimen (after evaluation, GAN-FR6); validation by the same spatial rule."""
    train, val, dropped = _split_training(_by_specimen(pairs), val_fraction)
    return Fold("final", NO_TEST, train, val, [], dropped)


def assert_no_leakage(fold: Fold, specimen_of: dict[str, str], used: dict[str, list[str]]) -> None:
    """`used` maps a purpose (train, normalisation, calibration, ...) to the pair ids it read.
    Raises LeakageError if any of them belongs to the fold's held-out specimen."""
    for purpose, ids in used.items():
        for pair_id in ids:
            if pair_id not in specimen_of:
                raise LeakageError(f"{purpose}: unknown pair id {pair_id!r}")
            if fold.test_specimen is not None and specimen_of[pair_id] == fold.test_specimen:
                raise LeakageError(
                    f"{purpose} used pair {pair_id!r} from held-out specimen {fold.test_specimen!r} ({fold.name})")
