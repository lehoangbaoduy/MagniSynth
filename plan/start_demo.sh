#!/usr/bin/env bash
# Temporary public demo of the review app through a free Cloudflare quick tunnel.
#
#   plan/start_demo.sh            # prompts for the passphrase, prints a public URL
#
# Live only while this script runs: Ctrl+C (or closing the terminal) stops both the
# app and the tunnel, and the URL changes on every run. Quick tunnels are for testing
# (Cloudflare: no uptime guarantee, 200 in-flight requests).
#
# The demo runs against a COPY of output/ and reviews/ (kept in $DEMO_DIR, reused on
# later runs), so visitors can never change the real ones. Raw images are only read,
# so they are linked rather than copied. Delete $DEMO_DIR to start from a fresh copy.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
DEMO_DIR="${DEMO_DIR:-$HOME/magnisynth-demo}"
PORT="${PORT:-8010}"
CLOUDFLARED="${CLOUDFLARED:-$HOME/.local/bin/cloudflared}"

[ -x "$CLOUDFLARED" ] || { echo "cloudflared not found at $CLOUDFLARED"; exit 1; }
[ -x "$REPO/.venv/bin/python" ] || { echo "no virtualenv at $REPO/.venv"; exit 1; }

# Read the passphrase from the terminal so it never lands in shell history or a file.
read -r -s -p "Demo passphrase (12+ characters): " MAGNIPREP_PASSPHRASE
echo
[ "${#MAGNIPREP_PASSPHRASE}" -ge 12 ] || { echo "passphrase must be at least 12 characters"; exit 1; }
export MAGNIPREP_PASSPHRASE

mkdir -p "$DEMO_DIR"
[ -d "$DEMO_DIR/output" ] || cp -r "$REPO/output" "$DEMO_DIR/output"
[ -d "$DEMO_DIR/reviews" ] || cp -r "$REPO/reviews" "$DEMO_DIR/reviews"
[ -e "$DEMO_DIR/magnification images" ] || ln -s "$REPO/magnification images" "$DEMO_DIR/magnification images"
cd "$DEMO_DIR"

"$CLOUDFLARED" tunnel --url "http://127.0.0.1:$PORT" --no-autoupdate > tunnel.log 2>&1 &
TUNNEL_PID=$!
trap 'kill "$TUNNEL_PID" 2>/dev/null || true' EXIT

URL=""
for _ in $(seq 1 40); do
  URL="$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' tunnel.log | head -1 || true)"
  [ -n "$URL" ] && break
  sleep 1
done
[ -n "$URL" ] || { echo "the tunnel did not start; see $DEMO_DIR/tunnel.log"; exit 1; }

echo "Public URL: $URL"
echo "Visitors enter a name and the passphrase. Press Ctrl+C to stop."
PYTHONPATH="$REPO" "$REPO/.venv/bin/python" -m magniprep.review_app output "magnification images" \
  --port "$PORT" --hosted-host "${URL#https://}" --client-ip-header CF-Connecting-IP
