#!/usr/bin/env bash
# Pull the review decisions and pipeline output off the Fly volume into a dated local folder.
#
#   plan/backup_fly.sh [app-name]      # default app: magnisynth-review
#
# Visitors write decisions and manual anchors on the volume, and none of it is in git.
# Backups go to $BACKUP_DIR (default ~/magnisynth-backups/<timestamp>). The machine is
# started by the connection if it was stopped.
set -euo pipefail

APP="${1:-magnisynth-review}"
FLYCTL="${FLYCTL:-$HOME/.fly/bin/flyctl}"
DEST="${BACKUP_DIR:-$HOME/magnisynth-backups}/$(date +%Y%m%d-%H%M%S)"

[ -x "$FLYCTL" ] || { echo "flyctl not found at $FLYCTL"; exit 1; }
mkdir -p "$DEST"

# reviews/ first: it is small and the part that cannot be regenerated.
"$FLYCTL" ssh console -a "$APP" -C "tar cf - -C /data reviews" | tar xf - -C "$DEST"
[ -s "$DEST/reviews/review_decisions.jsonl" ] || { echo "backup of reviews/ is empty; keeping $DEST for inspection"; exit 1; }
"$FLYCTL" ssh console -a "$APP" -C "tar cf - -C /data output" | tar xf - -C "$DEST"

echo "Backed up to $DEST"
echo "decisions: $(wc -l < "$DEST/reviews/review_decisions.jsonl") lines; manifests: $(find "$DEST/output" -name manifest.json | wc -l)"
