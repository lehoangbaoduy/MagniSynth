"""Skip-level magnification pair resolution via chaining (spec MAGNI-DOM-004).

Implements plan §5 step 2's pair-resolution policy for skip-level pairs
specifically (e.g. 5x->20x, 5x->40x, 10x->40x) — adjacent pairs (5->10,
10->20, 20->40) are registered directly via registration.register()
elsewhere (pipeline.py, Unit E) and never reach this module.

Policy, per the plan:
1. If every intermediate LEVELS entry between low_mag and high_mag has an
   available image for this sample, chain: register each adjacent hop
   (high_mag->intermediate, intermediate->...->low_mag) and COMPOSE the
   per-hop translations, accounting for each hop's own compounding scale
   factor, into a single low-frame position for the overall high image.
   ALSO run a direct registration at the full skip-level ratio as a
   cross-check, and flag disagreement beyond a configurable pixel
   tolerance as low confidence for manual review (forcing the reported
   confidence down rather than silently trusting either result).
2. If any intermediate level's image is missing for this sample, fall back
   to direct registration at the full skip-level ratio — no partial chain
   is ever produced.

Open design question the plan did not address, resolved here and flagged
for the record (per the task's instruction to log implementation details
the plan left open): a sample can have MULTIPLE images at an intermediate
level (e.g. several 10x captures), but this module accepts exactly ONE
image per level (`images_by_level: dict[int, np.ndarray]`) and does not
itself search across multiple candidate intermediate images to find which
one a specific high-mag image actually falls within. Selecting which
specific intermediate-level image to chain through, when a sample has
several, is deferred to the orchestration layer (pipeline.py, Unit E),
which will need its own per-candidate registration search strategy. This
module's responsibility is strictly the composition and cross-check math
given an already-selected image per level.

Composition math: given hops L0->L1->...->Lk (each hop i registering
L_{i-1} as the search image and L_i as the template, at scale
mag(L_{i-1})/mag(L_i) per registration.register()'s convention), the
position of L_i within L0's frame is:

    pos_in_L0(L_1) = hop_1.result position   (already in L0's frame)
    pos_in_L0(L_i) = pos_in_L0(L_{i-1}) + hop_i.result position * combined_scale(i-1)

where combined_scale(i-1) = product of hop_1..hop_{i-1}'s own scales =
mag(L0)/mag(L_{i-1}) — the factor converting L_{i-1}-native pixel
coordinates into L0-equivalent pixel size. This holds because every
level's image is captured at the same native sensor resolution regardless
of magnification (confirmed repository fact, plan §12): what a hop's
register() call finds as a position "within L_{i-1}" is a position in
L_{i-1}'s OWN full-resolution pixel grid, which must be scaled down by
combined_scale(i-1) before it can be added to an L0-frame position.
matlab_round is applied once, at the very end, to the final composed
position only (plan §5's "round once, at the end" rule) — every
intermediate addition is done in floating point.
"""
from dataclasses import dataclass

import numpy as np

from magniprep.geometry import CropBox, compute_crop_box, matlab_round
from magniprep.registration import RegistrationConfig, RegistrationResult, register

LEVELS: tuple[int, ...] = (5, 10, 20, 40)

_SUPPORTED_CONFIDENCE_COMBINATIONS = ("min",)


@dataclass(frozen=True)
class ChainConfig:
    # Plan §5 step 2: "flag a disagreement beyond a configurable pixel
    # tolerance" — no stakeholder-confirmed value exists yet (plan §12: only
    # confidence-threshold and pyramid-depth defaults are even mentioned as
    # placeholders; this one isn't mentioned at all). 20px is a placeholder
    # pending real-data tuning, not a validated default — flagged here per
    # NFR7 rather than silently treated as authoritative.
    disagreement_pixel_tolerance: int = 20
    # Plan §5 step 2's stated default; "alternatives (e.g. weighted product)
    # were not discussed with the stakeholder" (plan §12) — only "min" is
    # implemented, per YAGNI, rather than building unrequested generality
    # for an alternative nobody has asked for yet.
    confidence_combination: str = "min"


@dataclass(frozen=True)
class ChainHop:
    low_mag: int
    high_mag: int
    result: RegistrationResult


@dataclass(frozen=True)
class ChainResult:
    x_min: int
    y_min: int
    confidence: float
    hops: tuple[ChainHop, ...]


@dataclass(frozen=True)
class CrossCheckResult:
    agrees: bool
    pixel_disagreement: float
    tolerance_used: int
    # The direct registration's own position/confidence, preserved so a
    # manual reviewer adjudicating a disagreement can see BOTH candidates,
    # not just the chained one plus a distance number (plan §7: "the
    # manifest is the audit trail -- nothing about registration outcomes
    # lives only in a log line").
    direct_x_min: int
    direct_y_min: int
    direct_confidence: float


@dataclass(frozen=True)
class PairResolution:
    pair_kind: str  # "skip_level_chained" | "skip_level_direct"
    x_min: int
    y_min: int
    confidence: float
    raw_chain_confidence: float | None
    chain_hops: tuple[str, ...]
    cross_check: CrossCheckResult | None


def intermediate_levels(low_mag: int, high_mag: int) -> tuple[int, ...]:
    """LEVELS strictly between low_mag and high_mag, in ascending order.
    Empty for adjacent pairs. Raises ValueError if low_mag/high_mag aren't
    both members of LEVELS or aren't in increasing order (a programming/
    config error, not a routine per-pair outcome)."""
    if low_mag not in LEVELS or high_mag not in LEVELS:
        raise ValueError(f"both magnifications must be in {LEVELS}, got low_mag={low_mag}, high_mag={high_mag}")
    if low_mag >= high_mag:
        raise ValueError(f"low_mag must be less than high_mag, got low_mag={low_mag}, high_mag={high_mag}")
    lo_idx, hi_idx = LEVELS.index(low_mag), LEVELS.index(high_mag)
    return LEVELS[lo_idx + 1 : hi_idx]


def compose_chain(hops: tuple[ChainHop, ...], config: ChainConfig = ChainConfig()) -> ChainResult:
    """Composes a contiguous sequence of adjacent-level hops (ordered from
    the lowest magnification to the highest) into a single position in the
    chain's overall low-frame. See module docstring for the composition
    formula and why it's correct."""
    if not hops:
        raise ValueError("compose_chain requires at least one hop")
    if config.confidence_combination not in _SUPPORTED_CONFIDENCE_COMBINATIONS:
        raise ValueError(
            f"unsupported confidence_combination={config.confidence_combination!r}; "
            f"only {_SUPPORTED_CONFIDENCE_COMBINATIONS} implemented"
        )
    for hop in hops:
        if hop.low_mag >= hop.high_mag:
            raise ValueError(f"hop has low_mag >= high_mag (reversed): {hop.low_mag}x->{hop.high_mag}x")
    for prev_hop, next_hop in zip(hops, hops[1:]):
        if prev_hop.high_mag != next_hop.low_mag:
            raise ValueError(
                f"non-contiguous chain: hop {prev_hop.low_mag}x->{prev_hop.high_mag}x "
                f"followed by hop {next_hop.low_mag}x->{next_hop.high_mag}x"
            )

    x = float(hops[0].result.x_min)
    y = float(hops[0].result.y_min)
    combined_scale = hops[0].low_mag / hops[0].high_mag
    for hop in hops[1:]:
        x += hop.result.x_min * combined_scale
        y += hop.result.y_min * combined_scale
        combined_scale *= hop.low_mag / hop.high_mag

    confidence = min(hop.result.confidence for hop in hops)  # only "min" is implemented, see ChainConfig
    return ChainResult(x_min=matlab_round(x), y_min=matlab_round(y), confidence=confidence, hops=hops)


def chain_crop_box(result: ChainResult, high_w: int, high_h: int, low_mag: int, high_mag: int) -> CropBox:
    """Bridge a ChainResult into geometry.py's tested crop-box formula,
    using the FULL low_mag/high_mag skip-level ratio (not any individual
    hop's ratio) — this is what makes the resulting box the same size as
    what a direct registration at that same ratio would produce, which the
    cross-check depends on."""
    return compute_crop_box(
        scale=low_mag / high_mag,
        anchor_x_low=result.x_min,
        anchor_y_low=result.y_min,
        anchor_x_high=0,
        anchor_y_high=0,
        high_w=high_w,
        high_h=high_h,
    )


def cross_check(chained: ChainResult, direct: RegistrationResult, tolerance: int) -> CrossCheckResult:
    """Compares a chained position against an independently-computed direct
    registration at the same overall scale. Uses Chebyshev (max-of-axes)
    distance, consistent with the axis-aligned boundary checks used
    throughout this codebase (geometry.check_bounds) rather than a combined
    Euclidean radius."""
    pixel_disagreement = float(max(abs(chained.x_min - direct.x_min), abs(chained.y_min - direct.y_min)))
    return CrossCheckResult(
        agrees=pixel_disagreement <= tolerance,
        pixel_disagreement=pixel_disagreement,
        tolerance_used=tolerance,
        direct_x_min=direct.x_min,
        direct_y_min=direct.y_min,
        direct_confidence=direct.confidence,
    )


def resolve_skip_level_pair(
    images_by_level: dict[int, np.ndarray],
    low_mag: int,
    high_mag: int,
    registration_config: RegistrationConfig = RegistrationConfig(),
    chain_config: ChainConfig = ChainConfig(),
) -> PairResolution:
    """Implements plan §5 step 2's skip-level policy. `images_by_level` maps
    magnification -> a single already-loaded grayscale image for this
    sample (see module docstring for why "single" is a deliberate, flagged
    scope decision). Raises ValueError if (low_mag, high_mag) is adjacent —
    this module handles skip-level pairs only — or if either endpoint's
    image is missing from images_by_level (a missing INTERMEDIATE is not an
    error; it's the documented fallback-to-direct case below)."""
    intermediates = intermediate_levels(low_mag, high_mag)
    if not intermediates:
        raise ValueError(
            f"resolve_skip_level_pair only handles skip-level pairs; "
            f"({low_mag}, {high_mag}) is adjacent — register it directly instead"
        )
    for endpoint in (low_mag, high_mag):
        if endpoint not in images_by_level:
            raise ValueError(f"images_by_level is missing the required endpoint image for {endpoint}x")

    chain_levels = (low_mag, *intermediates, high_mag)
    can_chain = all(level in images_by_level for level in intermediates)

    if not can_chain:
        scale = low_mag / high_mag
        direct = register(images_by_level[low_mag], images_by_level[high_mag], scale, registration_config)
        return PairResolution(
            pair_kind="skip_level_direct",
            x_min=direct.x_min,
            y_min=direct.y_min,
            confidence=direct.confidence,
            raw_chain_confidence=None,
            chain_hops=(),
            cross_check=None,
        )

    hops = []
    for hop_low, hop_high in zip(chain_levels, chain_levels[1:]):
        hop_scale = hop_low / hop_high
        hop_result = register(images_by_level[hop_low], images_by_level[hop_high], hop_scale, registration_config)
        hops.append(ChainHop(low_mag=hop_low, high_mag=hop_high, result=hop_result))
    hops = tuple(hops)

    chained = compose_chain(hops, config=chain_config)

    direct = register(images_by_level[low_mag], images_by_level[high_mag], low_mag / high_mag, registration_config)
    check = cross_check(chained, direct, tolerance=chain_config.disagreement_pixel_tolerance)

    final_confidence = chained.confidence if check.agrees else 0.0

    return PairResolution(
        pair_kind="skip_level_chained",
        x_min=chained.x_min,
        y_min=chained.y_min,
        confidence=final_confidence,
        raw_chain_confidence=chained.confidence,
        chain_hops=tuple(f"{hop.low_mag}x->{hop.high_mag}x" for hop in hops),
        cross_check=check,
    )
