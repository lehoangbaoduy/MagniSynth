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
    # is_available() only proves the driver loads; run real kernels (conv + backward, cuDNN, bf16
    # autocast) because the PyTorch CUDA build (13.2) is newer than the driver's (13.0 on Ascend).
    x = torch.randn(4, 1, 64, 64, device="cuda", requires_grad=True)
    conv = torch.nn.Conv2d(1, 16, 3, padding=1).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = conv(x).relu().mean()
    y.backward()
    torch.cuda.synchronize()
    print("GPU kernels OK: conv forward/backward with bf16 autocast, grad norm", round(float(x.grad.norm()), 6))
else:
    raise SystemExit("GPU check FAILED: CUDA not available")
PY
