"""Every tunable of the upload feature in one typed config (spec MAGNI-DOM-009,
upload_features_PRD UP-NFR7: no hidden defaults).

Defaults are the values the stakeholder approved in the PRD (§7, §13.1):
64 MB / 50 MP per upload, a 1 GB free-space reserve, two concurrent full
decodes, a 20 s decode wait (kept under the Fly proxy's idle timeout, §9.3),
30-day trash retention, 320 px thumbnails. 40x is never an overview level
(§13.1 #14): an object whose lowest level is 40x has nothing to pair with.
"""
from dataclasses import dataclass, fields
from pathlib import Path

from magniprep.discovery import SUPPORTED_MAGNIFICATIONS

MEBIBYTE = 1024 * 1024
GIBIBYTE = 1024 ** 3
_HIGHEST_MAGNIFICATION = max(SUPPORTED_MAGNIFICATIONS)

# Fields that must be strictly positive; storage_reserve_bytes may be 0.
_POSITIVE_FIELDS = (
    "max_upload_bytes", "max_upload_pixels", "max_concurrent_decodes", "trash_retention_days",
    "thumbnail_long_side", "incoming_max_age_seconds", "max_object_name_length", "max_file_name_length",
    "decode_wait_seconds", "thumbnail_retention_days", "upload_read_timeout_seconds", "audit_log_max_bytes",
    "maintenance_interval_seconds", "upload_min_rate_bytes_per_second", "max_concurrent_uploads",
    "max_changes_per_hour", "max_upload_bytes_per_hour", "trash_max_bytes",
)


@dataclass(frozen=True)
class UploadConfig:
    max_upload_bytes: int = 64 * MEBIBYTE
    max_upload_pixels: int = 50_000_000
    storage_reserve_bytes: int = GIBIBYTE
    max_concurrent_decodes: int = 2
    decode_wait_seconds: float = 20.0
    trash_retention_days: int = 30
    thumbnail_long_side: int = 320
    thumbnail_jpeg_quality: int = 85
    # Cached thumbnails unused for this long are pruned; edited/deleted sources leave orphans otherwise.
    thumbnail_retention_days: int = 30
    incoming_max_age_seconds: int = 3600
    overview_magnifications: tuple[int, ...] = (5, 10, 20)
    max_object_name_length: int = 80
    max_file_name_length: int = 120
    # A socket that sends nothing for this long mid-upload is dropped (UP-NFR3a);
    # kept below the Fly proxy's idle timeout so the server, not the proxy, decides.
    upload_read_timeout_seconds: float = 30.0
    # Mutations are refused once the change log reaches this size (a guest
    # must not be able to grow it without bound); the owner archives it.
    audit_log_max_bytes: int = 50 * MEBIBYTE
    # Trash purge, stale-upload sweep and thumbnail pruning run at start-up
    # and then every this-many seconds.
    maintenance_interval_seconds: int = 3600
    # Security review UP-3. An upload slower than this on average is dropped
    # (408), so a trickling client cannot hold a thread and a space reservation
    # for hours; 64 MB at 16 KiB/s still gets ~68 minutes.
    upload_min_rate_bytes_per_second: int = 16 * 1024
    max_concurrent_uploads: int = 4
    # Hosted mode, per client address, sliding hour (rate_limit.WriteBudget).
    max_changes_per_hour: int = 300
    max_upload_bytes_per_hour: int = 2 * GIBIBYTE
    # Deletes are refused once the trash holds this much (until the purge).
    trash_max_bytes: int = 2 * GIBIBYTE

    def __post_init__(self) -> None:
        values = {f.name: getattr(self, f.name) for f in fields(self)}
        for name in _POSITIVE_FIELDS:
            if values[name] <= 0:
                raise ValueError(f"{name} must be positive, got {values[name]}")
        if self.storage_reserve_bytes < 0:
            raise ValueError(f"storage_reserve_bytes must not be negative, got {self.storage_reserve_bytes}")
        if not 1 <= self.thumbnail_jpeg_quality <= 100:
            raise ValueError(f"thumbnail_jpeg_quality must be within 1..100, got {self.thumbnail_jpeg_quality}")
        _validate_overview_levels(self.overview_magnifications)


def ensure_outside_data_root(input_root, **roots) -> None:
    """Refuse a side folder (cache, trash) inside the data root: discovery would
    treat its contents as objects or images (upload_features_PRD §9.1)."""
    data_root = Path(input_root).resolve()
    for kind, root in roots.items():
        if root is None:
            continue
        resolved = Path(root).resolve()
        if resolved == data_root or resolved.is_relative_to(data_root):
            raise ValueError(f"{kind} ({resolved}) must not be inside the data root ({data_root})")


def _validate_overview_levels(levels: tuple[int, ...]) -> None:
    if not levels:
        raise ValueError("overview_magnifications must name at least one level")
    for level in levels:
        if level not in SUPPORTED_MAGNIFICATIONS:
            raise ValueError(f"overview magnification {level}x is not one of {SUPPORTED_MAGNIFICATIONS}")
        if level == _HIGHEST_MAGNIFICATION:
            raise ValueError(
                f"{level}x cannot be an overview magnification: no higher level would be left to pair with"
            )
