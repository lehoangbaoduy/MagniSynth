"""Append-only change log for object/upload actions (spec MAGNI-DOM-009,
upload_features_PRD UP-FR24).

One JSON object per line in `reviews/upload_log.jsonl`, next to the review
decisions and written the same way (append, never rewrite), so it survives an
output/ regeneration and records who did what -- `human` locally,
`guest:<name>` on the hosted app, `system` for the timed trash purge.
`json.dumps` escapes newlines, so a hostile value cannot forge extra lines.
"""
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

ACTIONS = frozenset({
    "create_object", "upload", "delete_image", "delete_object", "exclude", "unexclude", "purge_trash",
})
RESULT_OK = "ok"
SYSTEM_ACTOR = "system"


@dataclass(frozen=True)
class AuditEntry:
    at: str
    actor: str
    action: str
    object: str
    path: str | None
    bytes: int | None
    sha256: str | None
    trash_path: str | None
    result: str


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_audit(log_path: Path, entry: AuditEntry) -> None:
    if entry.action not in ACTIONS:
        raise ValueError(f"unknown audit action {entry.action!r}; expected one of {sorted(ACTIONS)}")
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(asdict(entry)) + "\n"
    with log_path.open("a+b") as f:
        # A killed writer can leave a torn last line with no newline; start on a
        # fresh line so this entry is not glued onto (and lost with) the fragment.
        if f.tell() > 0:
            f.seek(-1, 2)
            if f.read(1) != b"\n":
                line = "\n" + line
        f.write(line.encode("utf-8"))


def read_audit(log_path: Path) -> list[AuditEntry]:
    """Every entry, oldest first. A corrupt line (a killed process, a full
    disk, a hand edit) is reported to stderr and skipped, never fatal."""
    log_path = Path(log_path)
    if not log_path.is_file():
        return []
    entries = []
    text = log_path.read_text(encoding="utf-8", errors="replace")  # a hand edit must not make the log unreadable
    for line_num, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            entries.append(AuditEntry(**json.loads(line)))
        except (json.JSONDecodeError, TypeError) as e:
            print(f"[upload_audit] skipping corrupt line {line_num} in {log_path}: {e}", file=sys.stderr)
    return entries


def latest_uploads(log_path: Path) -> dict[str, AuditEntry]:
    """Latest successful upload entry per image path (for "uploaded by")."""
    latest: dict[str, AuditEntry] = {}
    for entry in read_audit(log_path):
        if entry.action == "upload" and entry.result == RESULT_OK and entry.path:
            latest[entry.path] = entry
    return latest
