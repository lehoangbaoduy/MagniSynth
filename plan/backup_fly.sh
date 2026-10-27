#!/usr/bin/env bash
# Pull the review decisions, pipeline output and uploaded raw images off the Fly
# volume into a dated local folder.
#
#   plan/backup_fly.sh [app-name]      # default app: magnisynth-review
#
# Visitors write decisions and manual anchors on the volume, and none of it is in git.
# Backups go to $BACKUP_DIR (default ~/magnisynth-backups/<timestamp>). The machine is
# started by the connection if it was stopped.
#
# Raw images uploaded through the app exist ONLY on the volume (upload_features_PRD
# UP-FR40). Each run also copies the current folder of every object changed through
# the app since the last complete backup, chosen from reviews/upload_log.jsonl by
# magniprep.backup_select. $BACKUP_DIR/.last_raw_backup moves forward only when every
# one of those copies arrived and is non-empty, so an interrupted run is redone in
# full next time. Hand-placed objects are never copied: they are on your machine.
# Restoring an object means taking its NEWEST copy across the dated folders (see
# hosting_runbook.md §4). Settings: see plan/fly_sync_common.sh.
set -uo pipefail

APP="${1:-magnisynth-review}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$REPO/plan/fly_sync_common.sh"

BACKUP_ROOT="${BACKUP_DIR:-$HOME/magnisynth-backups}"
DEST="$BACKUP_ROOT/$(date +%Y%m%d-%H%M%S)"
MARKER="$BACKUP_ROOT/.last_raw_backup"
mkdir -p "$DEST"
start_keepalive

# reviews/ first: it is small and the part that cannot be regenerated. Each transfer
# is checked for completeness and for unsafe entries (magniprep.sync_apply).
if ! remote pack-part --part reviews < /dev/null | local_py unpack-part --dest "$DEST" --part reviews \
    || [ ! -s "$DEST/reviews/review_decisions.jsonl" ]; then
  echo "backup of reviews/ failed, is incomplete or empty; keeping $DEST for inspection"
  exit 1
fi
if ! remote pack-part --part output < /dev/null | local_py unpack-part --dest "$DEST" --part output; then
  echo "backup of output/ failed or is incomplete; keeping $DEST for inspection"
  exit 1
fi
echo "decisions: $(wc -l < "$DEST/reviews/review_decisions.jsonl") lines; manifests: $(find "$DEST/output" -name manifest.json | wc -l)"

# Raw images of objects changed through the app since the last complete backup.
if ! selection="$("$PY" -m magniprep.backup_select "$DEST/reviews/upload_log.jsonl" --marker-file "$MARKER")"; then
  echo "could not select objects from the change log; raw images not backed up, marker unchanged"
  exit 1
fi
images="$DEST/magnification images"
new_marker=""
copied=()
failed=()
deleted=()
while IFS=$'\t' read -r kind name <&3; do
  [ -n "${name:-}" ] || continue
  case "$kind" in
    copy)
      if remote pack-raw --name-b64 "$(b64 "$name")" < /dev/null \
          | local_py unpack-raw --dest "$images" --sync-dir "$DEST/.staging" --name-b64 "$(b64 "$name")" > /dev/null \
          && [ -n "$(find "$images/$name" -type f -print -quit 2>/dev/null)" ]; then
        echo "copied raw: $name"
        copied+=("$name")
      else
        echo "FAILED raw: $name"
        failed+=("$name")
      fi ;;
    deleted)
      echo "skipped (deleted to trash on the volume): $name"
      echo "  WARNING: anything of '$name' not in an earlier backup now exists only in /data/trash, purged after 30 days"
      deleted+=("$name") ;;
    marker)
      new_marker="$name" ;;
  esac
done 3<<< "$selection"
rmdir "$DEST/.staging" 2>/dev/null || true

echo "Backed up to $DEST"
echo "raw images: copied ${#copied[@]} object(s), skipped ${#deleted[@]} deleted, failed ${#failed[@]}"
if [ "${#failed[@]}" -gt 0 ]; then
  echo "raw-image backup incomplete: $MARKER not moved; the next run copies these objects again"
  exit 1
fi
if [ -n "$new_marker" ]; then
  printf '%s\n' "$new_marker" > "$MARKER.tmp" && mv "$MARKER.tmp" "$MARKER"
fi
