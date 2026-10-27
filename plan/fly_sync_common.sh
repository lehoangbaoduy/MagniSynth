# Shared settings for pull_uploads_fly.sh, push_results_fly.sh and backup_fly.sh.
# Sourced, not run. Expects APP and REPO to be set by the calling script.
#
# Every setting can be overridden from the environment:
#   FLYCTL       flyctl binary                    (default ~/.fly/bin/flyctl)
#   LOCAL_DIR    folder holding output/ and "magnification images/" locally (default: the repo)
#   PY           local Python with magniprep       (default: the repo's .venv)
#   SYNC_DIR     local sync snapshots              (default: $LOCAL_DIR/.sync, git-ignored)
#   REMOTE_DATA  data folder on the volume         (default /data; no spaces)
#   REMOTE_PY    Python command on the machine     (default: env PYTHONPATH=/app python)
#   KEEPALIVE    1 = ping the app URL every 20 s while running (default 1), see below
#
# Fly auto-stops an idle machine, and an SSH session does not count as traffic,
# so a long transfer can be cut off (hosting_runbook.md §2, step 4). The
# keepalive sends a plain HTTPS request to https://<app>.fly.dev/ before
# starting (which also starts a stopped machine) and then every 20 seconds,
# which Fly's proxy does count, until the script exits.

FLYCTL="${FLYCTL:-$HOME/.fly/bin/flyctl}"
LOCAL_DIR="${LOCAL_DIR:-$REPO}"
PY="${PY:-$REPO/.venv/bin/python}"
SYNC_DIR="${SYNC_DIR:-$LOCAL_DIR/.sync}"
REMOTE_DATA="${REMOTE_DATA:-/data}"
REMOTE_PY="${REMOTE_PY:-env PYTHONPATH=/app python}"
KEEPALIVE="${KEEPALIVE:-1}"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

[ -x "$FLYCTL" ] || { echo "flyctl not found at $FLYCTL"; exit 1; }
command -v "$PY" >/dev/null 2>&1 || { echo "Python not found at $PY (set PY=...)"; exit 1; }

# Run `python -m magniprep.sync_apply` on the machine. `ssh console -C` is not a
# shell: arguments must be plain words, so object names travel as base64.
remote() {
  "$FLYCTL" ssh console -a "$APP" -C "$REMOTE_PY -m magniprep.sync_apply --data-dir $REMOTE_DATA $*"
}

local_py() {
  "$PY" -m magniprep.sync_apply "$@"
}

b64() {
  printf '%s' "$1" | base64 | tr -d '\n'
}

start_keepalive() {
  [ "$KEEPALIVE" = "1" ] || return 0
  local url="https://$APP.fly.dev/"
  curl -fsS -o /dev/null --max-time 30 "$url" >/dev/null 2>&1 || true
  # The loop's own trap stops its pending sleep too, so nothing outlives the script.
  ( trap 'kill "$nap" 2>/dev/null; exit 0' TERM
    while :; do
      sleep 20 & nap=$!; wait "$nap"
      curl -fsS -o /dev/null --max-time 15 "$url" >/dev/null 2>&1 || true
    done ) >/dev/null 2>&1 &
  KEEPALIVE_PID=$!
  trap 'kill "$KEEPALIVE_PID" 2>/dev/null' EXIT
}
