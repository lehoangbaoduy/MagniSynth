# Shared OSC settings for every MagniGAN job script (GAN-FR56). Sourced, not run.
# Every value can be overridden from the environment before sourcing, e.g.
#   CLUSTER=ascend source plan/GAN_plan/osc/settings.sh
#
# Confirmed on OSC 2026-11-19 (env_setup.sh): python/3.12 loads (Python 3.12.4), torch 2.15.0+cu132
# sees an A100-SXM4-80GB on Ascend, project space exists. Still VERIFY: per-cluster CPU counts.

OSC_ACCOUNT="${OSC_ACCOUNT:-PJS0401}"          # PRD §13.1 item 22
# cardinal (H100 94 GB) | ascend (A100 40/80 GB). Jobs run on the cluster you submit FROM, so by
# default this is detected (inside a job: SLURM_CLUSTER_NAME; on a login node: Slurm's ClusterName).
# The 2026-11-19 gpu_check submitted from Ascend with the old fixed default "cardinal" and landed on
# an A100 40 GB, where Cardinal's batch 32 could run out of memory.
if [ -z "${CLUSTER:-}" ]; then
  CLUSTER="${SLURM_CLUSTER_NAME:-}"
  if [ -z "$CLUSTER" ] && command -v scontrol >/dev/null 2>&1; then
    CLUSTER="$(scontrol show config 2>/dev/null | awk '$1 == "ClusterName" {print $3; exit}')"
  fi
  CLUSTER="$(printf '%s' "$CLUSTER" | tr '[:upper:]' '[:lower:]')"
  case "$CLUSTER" in
    cardinal|ascend) ;;
    *) [ -n "$CLUSTER" ] && echo "settings.sh: Slurm cluster '$CLUSTER' not recognised; assuming cardinal (set CLUSTER to override)" >&2
       CLUSTER=cardinal ;;
  esac
fi

# Where things live on OSC. The default plan fits in <= 200 GB (GAN-FR59).
# Confirmed 2026-11-19 (env_setup.sh): project space /fs/ess/PJS0401 exists with a 500 GB quota
# shared by the whole project (about 8 GB used then), so data and runs go there, under a
# per-user folder so teammates never collide. The venv and the repo clone stay in home.
OSC_PROJECT_DIR="${OSC_PROJECT_DIR:-/fs/ess/${OSC_ACCOUNT}}"       # project space (backed up, shared quota)
OSC_SCRATCH_DIR="${OSC_SCRATCH_DIR:-/fs/scratch/${OSC_ACCOUNT}}"   # large, but purged; never the only copy
GAN_HOME="${GAN_HOME:-$HOME/magnisynth-gan}"
# the clone this file lives in, wherever it was cloned (e.g. ~/hle5/MagniSynth on 2026-11-19)
GAN_REPO="${GAN_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
GAN_VENV="${GAN_VENV:-$GAN_HOME/venv}"
if [ -d "$OSC_PROJECT_DIR" ]; then
  GAN_STORE="${GAN_STORE:-$OSC_PROJECT_DIR/${USER:-$(id -un)}/magnisynth-gan}"
else
  GAN_STORE="${GAN_STORE:-$GAN_HOME}"
fi
GAN_DATA="${GAN_DATA:-$GAN_STORE/data}"        # bundles, L1 shards, downloaded weights
GAN_RUNS="${GAN_RUNS:-$GAN_STORE/runs}"        # checkpoints, logs, model cards

case "$CLUSTER" in
  cardinal)
    GPU_PER_NODE_FLAG="--gpus-per-node=1"
    CPUS_PER_GPU=24                            # Cardinal GPU nodes: 96 cores / 4 GPUs
    DEFAULT_BATCH=32                           # 94 GB card
    CUDA_WHEEL_INDEX="https://download.pytorch.org/whl/cu128"
    ;;
  ascend)
    GPU_PER_NODE_FLAG="--gpus-per-node=1"
    CPUS_PER_GPU=16
    DEFAULT_BATCH=16                           # safe on the 40 GB nodes too
    CUDA_WHEEL_INDEX="https://download.pytorch.org/whl/cu128"
    ;;
  *)
    echo "settings.sh: unknown CLUSTER '$CLUSTER' (use cardinal or ascend)" >&2
    return 1 2>/dev/null || exit 1
    ;;
esac

# Module names (python/3.12 confirmed 2026-11-19). env_setup.sh falls back to the system python3 if loading fails.
PYTHON_MODULE="${PYTHON_MODULE:-python/3.12}"
CUDA_MODULE="${CUDA_MODULE:-}"                 # the pip CUDA wheels bundle their runtime; usually empty

# Patience before Slurm's time limit: jobs ask Slurm for SIGUSR1 this many seconds early and
# checkpoint on it (GAN-FR26).
SIGNAL_LEAD_SECONDS="${SIGNAL_LEAD_SECONDS:-600}"

export OSC_ACCOUNT CLUSTER GAN_HOME GAN_STORE GAN_REPO GAN_VENV GAN_DATA GAN_RUNS \
       GPU_PER_NODE_FLAG CPUS_PER_GPU DEFAULT_BATCH CUDA_WHEEL_INDEX PYTHON_MODULE CUDA_MODULE \
       SIGNAL_LEAD_SECONDS OSC_PROJECT_DIR OSC_SCRATCH_DIR
