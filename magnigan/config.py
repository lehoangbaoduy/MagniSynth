"""MagniGAN configuration: magnification transitions and the bundle settings.

Every tunable is explicit (GAN-NFR6, plan NFR7 "no hidden defaults"). Config
files are TOML read with the standard-library ``tomllib`` (PRD R7). Unknown
keys are refused rather than ignored, so a typo cannot silently fall back to
a default.
"""
import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

INTENSITY_METHODS = ("meanstd", "histogram", "none")


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _require(ok: bool, key: str, expectation: str) -> None:
    if not ok:
        raise ValueError(f"{key} must be {expectation}")


def _require_int(value, key: str, minimum: int) -> None:
    _require(isinstance(value, int) and not isinstance(value, bool) and value >= minimum,
             key, f"an integer >= {minimum}")


@dataclass(frozen=True, order=True)
class Transition:
    """(from_mag, to_mag), e.g. 5x -> 10x. Its scale is the integer ratio (PRD §5.1)."""
    from_mag: int
    to_mag: int

    def __post_init__(self) -> None:
        if self.from_mag <= 0 or self.to_mag <= self.from_mag:
            raise ValueError(f"invalid transition {self.from_mag}x->{self.to_mag}x")
        if self.to_mag % self.from_mag:
            raise ValueError(f"{self.from_mag}x->{self.to_mag}x is not an integer scale")

    @property
    def scale(self) -> int:
        return self.to_mag // self.from_mag

    @property
    def label(self) -> str:
        return f"{self.from_mag}x->{self.to_mag}x"


DEFAULT_TRANSITIONS = (Transition(5, 10), Transition(10, 20), Transition(5, 20))


ALIGN_MOTIONS = ("translation", "affine")


@dataclass(frozen=True)
class AlignmentConfig:
    """GAN-FR3 limits, revised after the real-data check (decisions D2/D3,
    plan/GAN_plan/gan_progress.md). A reviewed pair is already registered to
    within a few pixels; refinement only removes the residual."""
    # Real reviewed pairs showed genuine residuals of ~10-14 LR px (a manual anchor that
    # was off) that clearly improved the structural match, so the limit is 16, not 8.
    max_shift_lr_px: float = 16.0
    max_scale_dev: float = 0.02       # |scale - 1| (affine mode only), PRD GAN-FR3
    max_rotation_deg: float = 1.0     # PROG:486, every sane SIFT fit was within +-0.5 deg
    # Structural agreement floor on the band-pass score: good real pairs scored 0.40-0.77,
    # mismatched ones -0.05..0.16 (2026-11-17 backup).
    min_ncc_after: float = 0.3
    # D3: score and register on a band-pass (Gaussian sigma_lo minus sigma_hi, LR px) applied
    # identically to LR and reduced HR. It keeps specimen structure, drops the finest detail
    # the softer low-mag optics cannot hold, and drops illumination gradients that let
    # wandering warps look better under plain or blurred NCC.
    score_band_lr_px: tuple[float, float] = (4.0, 32.0)
    # D2/D3: a correction is applied only if it raises the band-pass NCC by at least this
    # much; otherwise the human-reviewed placement is kept.
    min_ncc_gain: float = 0.01
    # D3: translation only by default; affine wandered on the real pairs and Unit M found no
    # gain from scale. "affine" adds an affine stage after translation.
    motion: str = "translation"
    ecc_iterations: int = 200
    ecc_epsilon: float = 1e-6
    ecc_gauss_filter: int = 1         # the band-pass already smooths

    def __post_init__(self) -> None:
        if self.motion not in ALIGN_MOTIONS:
            raise ValueError(f"motion must be one of {ALIGN_MOTIONS}")
        for key in ("max_shift_lr_px", "ecc_epsilon"):
            _require(_is_number(getattr(self, key)) and getattr(self, key) > 0, key, "a number > 0")
        for key in ("max_scale_dev", "max_rotation_deg", "min_ncc_gain"):
            _require(_is_number(getattr(self, key)) and getattr(self, key) >= 0, key, "a number >= 0")
        _require(_is_number(self.min_ncc_after) and -1.0 <= self.min_ncc_after <= 1.0,
                 "min_ncc_after", "a number in [-1, 1]")
        _require_int(self.ecc_iterations, "ecc_iterations", 1)
        _require_int(self.ecc_gauss_filter, "ecc_gauss_filter", 1)
        band = self.score_band_lr_px
        _require(len(band) == 2 and all(_is_number(v) for v in band) and 0 < band[0] < band[1],
                 "score_band_lr_px", "(low, high) numbers with 0 < low < high")


@dataclass(frozen=True)
class BundleConfig:
    transitions: tuple[Transition, ...] = DEFAULT_TRANSITIONS
    alignment: AlignmentConfig = field(default_factory=AlignmentConfig)
    intensity_method: str = "meanstd"                    # GAN-FR5
    exclude_quality_flags: tuple[str, ...] = ("low_correlation",)   # GAN-FR2
    include_padded: bool = False                         # GAN-FR4, stakeholder decision §13.1 item 21
    val_fraction: float = 0.2                            # GAN-FR6, share of each training specimen
    small_n_warning: int = 10                            # §10 E2

    def __post_init__(self) -> None:
        if self.intensity_method not in INTENSITY_METHODS:
            raise ValueError(f"intensity_method must be one of {INTENSITY_METHODS}")
        _require(_is_number(self.val_fraction) and 0.0 <= self.val_fraction < 1.0,
                 "val_fraction", "a number in [0, 1)")
        _require_int(self.small_n_warning, "small_n_warning", 1)
        _require(all(isinstance(flag, str) for flag in self.exclude_quality_flags),
                 "exclude_quality_flags", "a list of strings")
        if self.include_padded:
            raise ValueError("include_padded is not implemented yet (GAN-FR4 masked padding); keep it false")
        if len(set(self.transitions)) != len(self.transitions):
            raise ValueError("duplicate transitions")

    def transitions_for_scale(self, scale: int) -> tuple[Transition, ...]:
        return tuple(t for t in self.transitions if t.scale == scale)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["transitions"] = [[t.from_mag, t.to_mag] for t in self.transitions]
        return data


def _check_keys(data: dict, cls, where: str) -> None:
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ValueError(f"unknown {where} key(s): {', '.join(unknown)}")


def bundle_config_from_dict(data: dict) -> BundleConfig:
    data = dict(data)
    _check_keys(data, BundleConfig, "bundle config")
    alignment = dict(data.pop("alignment", {}))
    _check_keys(alignment, AlignmentConfig, "[alignment]")
    if "score_band_lr_px" in alignment:
        alignment["score_band_lr_px"] = tuple(alignment["score_band_lr_px"])
    if "transitions" in data:
        pairs = data["transitions"]
        _require(isinstance(pairs, list) and all(
            isinstance(p, list) and len(p) == 2 and all(isinstance(v, int) for v in p) for p in pairs),
            "transitions", "a list of [from_mag, to_mag] integer pairs")
        data["transitions"] = tuple(Transition(a, b) for a, b in pairs)
    if "exclude_quality_flags" in data:
        flags = data["exclude_quality_flags"]
        # a bare string would otherwise become a tuple of characters and exclude nothing (review M3)
        _require(isinstance(flags, list), "exclude_quality_flags", "a list of strings")
        data["exclude_quality_flags"] = tuple(flags)
    return BundleConfig(alignment=AlignmentConfig(**alignment), **data)


def load_bundle_config(path: Path | None = None) -> BundleConfig:
    """Defaults when path is None; otherwise the TOML file, strictly."""
    if path is None:
        return BundleConfig()
    with open(path, "rb") as handle:
        return bundle_config_from_dict(tomllib.load(handle))
