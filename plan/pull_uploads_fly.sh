#!/usr/bin/env bash
# Pull objects uploaded on the hosted app so they can be analysed locally
# (upload_features_PRD UP-FR35, UP-FR39).
#
#   plan/pull_uploads_fly.sh [app-name]      # default app: magnisynth-review
#
# For every object the volume reports as "awaiting analysis" or "new images":
#   - its raw images are merged into the local "magnification images/" folder
#     (only new or changed files are written; nothing local is ever deleted, and a
#     local file that is replaced is kept under .sync/replaced/);
#   - for "new images", its current results (including manual anchors made on
#     the hosted app) replace the local output/<object>/, whose old copy is kept
#     under .sync/replaced/;
#   - a sync snapshot of its manifests goes to .sync/snapshots/, which
#     push_results_fly.sh uses to refuse overwriting anything changed meanwhile.
# Nothing is written on the volume. Then analyse locally:
#   python -m magniprep.cli "magnification images" output --sample "<object>" [--incremental]
# (or Run in the local app) and push with plan/push_results_fly.sh.
# Settings: see plan/fly_sync_common.sh.
set -uo pipefail

APP="${1:-magnisynth-review}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$REPO/plan/fly_sync_common.sh"

start_keepalive
mkdir -p "$SYNC_DIR" "$LOCAL_DIR/magnification images" "$LOCAL_DIR/output"

status_file="$SYNC_DIR/last_status.json"
if ! remote status < /dev/null > "$status_file"; then
  echo "could not read object states from the volume (see $status_file)"
  exit 1
fi
if ! plan="$(local_py plan-pull < "$status_file")"; then
  echo "could not understand the volume's object list (see $status_file)"
  exit 1
fi

pulled=()
failed=()
while IFS=$'\t' read -r state name <&3; do
  [ -n "${name:-}" ] || continue
  n64="$(b64 "$name")"
  if ! remote pack-raw --name-b64 "$n64" < /dev/null \
      | local_py unpack-raw --dest "$LOCAL_DIR/magnification images" --sync-dir "$SYNC_DIR" \
          --name-b64 "$n64" --lock-root "$LOCAL_DIR/output"; then
    echo "FAILED  $name (raw images; nothing merged for it)"
    failed+=("$name")
    continue
  fi
  if [ "$state" = "new_images" ]; then
    if ! remote pack-output --name-b64 "$n64" < /dev/null \
        | local_py unpack-output --dest "$LOCAL_DIR/output" --sync-dir "$SYNC_DIR" --name-b64 "$n64"; then
      echo "FAILED  $name (results; no snapshot recorded, local results unchanged)"
      failed+=("$name")
      continue
    fi
  elif ! local_py record-empty --sync-dir "$SYNC_DIR" --name-b64 "$n64" < /dev/null; then
    echo "FAILED  $name (could not record its snapshot)"
    failed+=("$name")
    continue
  fi
  echo "pulled  $name ($state)"
  pulled+=("$name")
done 3<<< "$plan"

echo "Summary: pulled ${#pulled[@]}, failed ${#failed[@]}"
[ "${#failed[@]}" -eq 0 ] || { echo "Re-run this script to retry the failed objects."; exit 1; }
