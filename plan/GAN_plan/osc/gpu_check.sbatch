#!/usr/bin/env bash
# Confirms the venv sees the GPU (run once after env_setup.sh).
set -euo pipefail
. "${SLURM_SUBMIT_DIR:-$(pwd)}/plan/GAN_plan/osc/_job_env.sh"
nvidia-smi || true
python - <<'PY'
import torch
print("torch", torch.__version__, "CUDA", torch.version.cuda, "available", torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1), "GiB")
    print("bf16 supported:", torch.cuda.is_bf16_supported())
PY
