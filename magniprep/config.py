"""Typed pipeline configuration (spec MAGNI-DOM-005, NFR7).

Every tunable used by the orchestration layer (pipeline.py) is an
explicit, documented field here — never a magic number buried in code
(NFR7). RegistrationConfig and ChainConfig (registration.py, chaining.py)
already cover their own layers' tunables; PipelineConfig covers what's
specific to per-pair status determination and output.

Two defaults here are load-bearing design decisions, not arbitrary
placeholders picked for convenience — see the Unit C/D progress doc
entries for the full real-data evidence behind each:

- `default_to_manual_review=True`: real-data validation (Unit C, 8 real
  pairs; Unit D, cross-check disagreement) found that neither the
  confidence ratio nor absolute peak correlation reliably separates
  confirmed-correct from confirmed-wrong real registrations — confirmed-
  correct pairs scored confidence 1.03-1.20, confirmed-wrong pairs scored
  1.06-2.15, fully overlapping. There is currently no validated automatic-
  accept criterion. Defaulting to manual review for every pair (rather
  than silently trusting a numeric threshold nobody has validated) is the
  honest default; `confidence_threshold` still exists and is still used
  when this is explicitly set to False, per plan FR6's stated mechanism.

- `no_plausible_match_floor=0.0`: plan §6 calls for a distinct
  `no_plausible_match` status when best-peak absolute correlation is below
  a hard floor. The same real-data sample that broke the confidence
  threshold also breaks any floor invented from it: confirmed-wrong
  peak_at_final values (0.685, 0.224) span both sides of confirmed-correct
  values (0.351, 0.858) — a floor set from this sample could reject a
  correct match. 0.0 keeps the mechanism implemented and wired (so a real
  future floor can be set once real data justifies one) without asserting
  a number the evidence doesn't support.
"""
from dataclasses import dataclass, field

from magniprep.layout import LayoutConfig
from magniprep.verification import VerificationConfig


@dataclass(frozen=True)
class PipelineConfig:
    # Used only when default_to_manual_review is False (see module
    # docstring): a pair with confidence >= this value is status=matched,
    # below it is status=skipped_low_confidence. Unvalidated placeholder
    # (plan §12 names this class of default as pending real-data tuning).
    confidence_threshold: float = 1.5
    default_to_manual_review: bool = True
    no_plausible_match_floor: float = 0.0
    # Candidate-selection safeguard (chaining through a sample with
    # multiple images at an intermediate level, pipeline.py): the winning
    # candidate's peak_best must exceed the runner-up's, i.e. there must be
    # a genuine, non-tied best candidate. This is a structural minimum, not
    # a validated confidence-worthiness number — no real multi-candidate
    # data exists yet to tune it further (see pipeline.py).
    candidate_confidence_floor: float = 1.0
    pipeline_version: str = "0.1.0"
    # Unit K: thresholds for the out-of-frame and SIFT cross-checks.
    verification: VerificationConfig = field(default_factory=VerificationConfig)
    # Unit O: neighbour-tile layout suggestions.
    layout: LayoutConfig = field(default_factory=LayoutConfig)
    # Unit U: when a crop's correct position legitimately extends past the
    # low-mag frame (an out_of_frame/skipped_out_of_bounds automatic match,
    # or a manual anchor overhang), the written crop is padded out to the
    # full intended size with this fill value instead of being shrunk or
    # omitted, so it shares the same framing/background as the real
    # high-mag capture reviewed beside it. 255 = white, matching this
    # project's samples -- a dataset with a different background should
    # override it.
    background_fill_value: int = 255
