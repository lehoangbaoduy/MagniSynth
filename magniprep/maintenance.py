"""Housekeeping the review app runs at start-up and then on an interval
(upload_features_PRD UP-FR23a trash purge, §10 interrupted uploads, §9.2
thumbnail pruning). The hosted machine auto-stops when idle, so the start-up
run is what guarantees the sweep actually happens; the interval covers long
sessions. A failing sweep is reported and retried next time, never fatal.
"""
import sys
import threading
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from magniprep.file_lock import LockTimeoutError, output_write_lock
from magniprep.object_trash import purge_trash
from magniprep.thumbnails import prune_thumbnails
from magniprep.upload_config import UploadConfig
from magniprep.uploads import INCOMING_DIR, sweep_incoming

LOCK_WAIT_SECONDS = 10.0


def _purge(trash_root, audit_path, config, now, output_root, lock_timeout) -> int:
    """The purge appends to the change log, so it takes the same write lock as every
    other change; a busy lock just skips this round (the next sweep catches up)."""
    if output_root is None:
        return len(purge_trash(trash_root, config.trash_retention_days, now, audit_path))
    try:
        with output_write_lock(output_root, lock_timeout):
            return len(purge_trash(trash_root, config.trash_retention_days, now, audit_path))
    except LockTimeoutError:
        return 0


def run_maintenance(
    trash_root: Path, cache_root: Path, audit_path: Path, config: UploadConfig, now: datetime,
    output_root: Path | None = None, lock_timeout: float = LOCK_WAIT_SECONDS,
) -> dict:
    stamp = now.timestamp()
    return {
        "trash_purged": _purge(trash_root, audit_path, config, now, output_root, lock_timeout),
        "incoming_removed": sweep_incoming(Path(cache_root) / INCOMING_DIR, config.incoming_max_age_seconds, stamp),
        "thumbnails_removed": prune_thumbnails(cache_root, config.thumbnail_retention_days, stamp),
    }


def start_maintenance(sweep: Callable[[], object], interval_seconds: float, stop: threading.Event) -> threading.Thread:
    """Run `sweep` now and then every `interval_seconds` until `stop` is set."""
    def loop() -> None:
        while not stop.is_set():
            try:
                sweep()
            except Exception as exc:  # noqa: BLE001 - housekeeping must never take the server down
                print(f"[maintenance] sweep failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            stop.wait(interval_seconds)

    thread = threading.Thread(target=loop, name="magniprep-maintenance", daemon=True)
    thread.start()
    return thread
