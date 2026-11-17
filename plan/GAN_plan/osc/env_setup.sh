#!/usr/bin/env bash
# Build the MagniGAN Python environment on OSC and report versions and storage (GAN-FR55).
# Run on a login node from the repo root:   bash plan/GAN_plan/osc/env_setup.sh
# Then once on a GPU node to confirm CUDA:  sbatch plan/GAN_plan/osc/gpu_check.sbatch
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=settings.sh
. "$HERE/settings.sh"
REPO="$(cd "$HERE/../../.." && pwd)"

echo "== MagniGAN environment setup (account $OSC_ACCOUNT, cluster $CLUSTER)"
if command -v module >/dev/null 2>&1; then
  if ! module load "$PYTHON_MODULE" 2>/dev/null; then
    echo "WARNING: 'module load $PYTHON_MODULE' failed; available python modules:"
    module avail python 2>&1 | tail -n 20
  fi
  if [ -n "$CUDA_MODULE" ]; then module load "$CUDA_MODULE"; fi
fi
PY="$(command -v python3)"
echo "python: $PY ($($PY --version 2>&1))"

mkdir -p "$GAN_HOME" "$GAN_DATA" "$GAN_RUNS"
if [ ! -x "$GAN_VENV/bin/python" ]; then
  "$PY" -m venv "$GAN_VENV" || { echo "venv creation failed"; exit 1; }
fi
"$GAN_VENV/bin/python" -m pip install --upgrade pip >/dev/null
"$GAN_VENV/bin/python" -m pip install -r "$REPO/requirements-gan.txt" --extra-index-url "$CUDA_WHEEL_INDEX" \
  || { echo "pip install failed"; exit 1; }
"$GAN_VENV/bin/python" -m pip install -e "$REPO" >/dev/null

echo "== versions"
"$GAN_VENV/bin/python" - <<'PYEOF'
import torch, torchvision
print("torch", torch.__version__, "| torchvision", torchvision.__version__)
print("CUDA build:", torch.version.cuda, "| CUDA available here:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1), "GiB")
PYEOF

echo "== storage (GAN-FR59: the default plan needs <= 200 GB)"
quota -s 2>/dev/null || echo "(quota command not available here)"
for d in "$OSC_PROJECT_DIR" "$OSC_SCRATCH_DIR"; do
  if [ -d "$d" ]; then echo "exists: $d"; df -h "$d" | tail -n 1; else echo "absent: $d"; fi
done
command -v OSCusage >/dev/null 2>&1 && OSCusage 2>/dev/null | head -n 20
echo "GAN_DATA=$GAN_DATA  GAN_RUNS=$GAN_RUNS"
if [ -d "$OSC_PROJECT_DIR" ]; then
  echo "SUGGESTION: project space exists; set GAN_DATA=$OSC_PROJECT_DIR/magnisynth-gan/data in settings.sh"
fi
echo "Done. Record the printed versions and storage in plan/GAN_plan/gan_progress.md (phase 0)."
