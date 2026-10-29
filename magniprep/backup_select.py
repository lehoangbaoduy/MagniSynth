"""Which objects a raw-image backup copies (spec MAGNI-DOM-013;
upload_features_PRD UP-FR40).

    python -m magniprep.backup_select UPLOAD_LOG --marker-file BACKUP_DIR/.last_raw_backup

Raw captures uploaded through the app exist only on the volume, so
plan/backup_fly.sh copies the current folder of every object with a successful
change after the last complete backup. The marker holds the newest change-log
timestamp a complete backup has covered; times are compared as times (the log
is written in UTC, but a hand edit may use another offset), never as text.
Using the log's own timestamps rather than the owner's clock keeps clock skew
between the machine and the volume out of the selection.

Output, one tab-separated line each: `copy\\t<object>`, `deleted\\t<object>`
(its latest change deleted it to the trash: skipped, named in the summary) and
finally `marker\\t<timestamp>` for the backup script to store once every copy
succeeded.
"""
import argparse
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from magniprep.sync_apply import safe_object_name
from magniprep.upload_audit import RESULT_OK, AuditEntry, read_audit

MUTATIONS = frozenset({"create_object", "upload", "delete_image", "exclude", "unexclude"})
DELETE = "delete_object"
FUTURE_SLACK = timedelta(days=1)


@dataclass(frozen=True)
class BackupSelection:
    copy: list[str]
    deleted: list[str]
    marker: str | None


def parse_marker(text: str) -> datetime:
    """A timezone-aware ISO timestamp; raises ValueError otherwise."""
    value = datetime.fromisoformat(text.strip())
    if value.tzinfo is None:
        raise ValueError(f"timestamp without a time zone: {text.strip()!r}")
    return value


def select_objects(
    entries: Iterable[AuditEntry], marker: datetime | None, now: datetime | None = None,
) -> BackupSelection:
    """Entries dated more than a day in the future (a hand edit or a bad clock)
    are skipped, so they cannot move the marker past every later change."""
    latest_allowed = (now or datetime.now(timezone.utc)) + FUTURE_SLACK
    newest: tuple[datetime, str] | None = None
    latest_action: dict[str, tuple[datetime, str]] = {}
    changed: set[str] = set()
    for entry in entries:
        try:
            at = parse_marker(entry.at)
        except (ValueError, TypeError, AttributeError):
            print(f"[backup_select] skipping entry with a bad time: {entry.at!r}", file=sys.stderr)
            continue
        if at > latest_allowed:
            print(f"[backup_select] skipping entry dated in the future: {entry.at!r}", file=sys.stderr)
            continue
        if newest is None or at > newest[0]:
            newest = (at, entry.at)
        if entry.result != RESULT_OK or entry.action not in MUTATIONS | {DELETE}:
            continue
        if not safe_object_name(entry.object):
            print(f"[backup_select] skipping unusable object name {entry.object!r}", file=sys.stderr)
            continue
        previous = latest_action.get(entry.object)
        if previous is None or at >= previous[0]:
            latest_action[entry.object] = (at, entry.action)
        if marker is None or at > marker:
            changed.add(entry.object)
    copy = sorted(name for name in changed if latest_action[name][1] != DELETE)
    deleted = sorted(name for name in changed if latest_action[name][1] == DELETE)
    if newest is not None and (marker is None or newest[0] > marker):
        new_marker = newest[1]
    else:
        new_marker = marker.isoformat() if marker is not None else None
    return BackupSelection(copy=copy, deleted=deleted, marker=new_marker)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Objects to include in the raw-image backup")
    parser.add_argument("upload_log", type=Path)
    parser.add_argument("--marker-file", type=Path, required=True)
    args = parser.parse_args(argv)
    marker = None
    if args.marker_file.is_file():
        try:
            marker = parse_marker(args.marker_file.read_text())
        except ValueError as exc:
            print(f"unreadable backup marker {args.marker_file}: {exc}", file=sys.stderr)
            return 2
    selection = select_objects(read_audit(args.upload_log), marker)
    for name in selection.copy:
        print(f"copy\t{name}")
    for name in selection.deleted:
        print(f"deleted\t{name}")
    if selection.marker is not None:
        print(f"marker\t{selection.marker}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
