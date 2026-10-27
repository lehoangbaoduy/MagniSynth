#!/usr/bin/env bash
# Push locally analysed results of pulled objects back to the volume
# (upload_features_PRD UP-FR37, UP-FR38).
#
#   plan/push_results_fly.sh [app-name]      # default app: magnisynth-review
#
# Only objects pulled with pull_uploads_fly.sh (they have a sync snapshot) and
# analysed locally are pushed; only output/<object>/ is sent, never reviews/.
# On the machine, sync_apply replaces that object's results only if its
# manifests still match the snapshot, holding the write lock. An object whose
# results changed on the volume after the pull (e.g. a visitor's manual anchor)
# is REFUSED and left untouched: pull it again, re-run it, then push.
# Settings: see plan/fly_sync_common.sh.
set -uo pipefail

APP="${1:-magnisynth-review}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$REPO/plan/fly_sync_common.sh"

if ! plan="$(local_py plan-push --sync-dir "$SYNC_DIR" --output-root "$LOCAL_DIR/output")"; then
  echo "could not read the sync snapshots in $SYNC_DIR"
  exit 1
fi
if [ -z "$plan" ]; then
  echo "nothing to push (pull objects with plan/pull_uploads_fly.sh first)"
  exit 0
fi

start_keepalive
pushed=()
refused=()
skipped=()
failed=()
while IFS=$'\t' read -r kind name snapshot <&3; do
  [ -n "${name:-}" ] || continue
  if [ "$kind" = "skip" ]; then
    echo "skipped $name: not analysed locally yet"
    skipped+=("$name")
    continue
  fi
  n64="$(b64 "$name")"
  if ! problem="$(local_py check-local --output-root "$LOCAL_DIR/output" --name-b64 "$n64" 2>&1 < /dev/null)"; then
    echo "refused $name (not sent): $problem"
    refused+=("$name")
    continue
  fi
  answer="$(local_py pack-local --output-root "$LOCAL_DIR/output" --name-b64 "$n64" \
    | remote apply --name-b64 "$n64" --snapshot-b64 "$snapshot" | grep '^RESULT ' | tail -n 1)"
  case "$answer" in
    "RESULT applied"*)
      local_py done-push --sync-dir "$SYNC_DIR" --name-b64 "$n64" < /dev/null
      echo "pushed  $name"
      pushed+=("$name") ;;
    "RESULT refused"* | "RESULT busy"*)
      echo "refused $name: ${answer#RESULT }"
      refused+=("$name") ;;
    *)
      echo "FAILED  $name: no answer from the volume (connection lost?); nothing was changed for it"
      failed+=("$name") ;;
  esac
done 3<<< "$plan"

echo "Summary: pushed ${#pushed[@]}, refused ${#refused[@]}, skipped ${#skipped[@]}, failed ${#failed[@]}"
[ $(( ${#refused[@]} + ${#failed[@]} )) -eq 0 ] || exit 1
