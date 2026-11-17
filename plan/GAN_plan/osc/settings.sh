# Shared OSC settings for every MagniGAN job script (GAN-FR56). Sourced, not run.
# Every value can be overridden from the environment before sourcing, e.g.
#   CLUSTER=ascend source plan/GAN_plan/osc/settings.sh
#
# VERIFY on first use (osc_runbook.md §1): module names and partitions change between OSC
# software stacks. env_setup.sh prints what `module avail` offers so you can correct them here.

OSC_ACCOUNT="${OSC_ACCOUNT:-PJS0401}"          # PRD §13.1 item 22
CLUSTER="${CLUSTER:-cardinal}"                 # cardinal (H100 94 GB) | ascend (A100 40/80 GB)

# Where things live on OSC. Home is fixed at 500 GB / 1,000,000 files per user; the default
# plan fits in <= 200 GB (GAN-FR59). env_setup.sh reports whether project/scratch space exists
# and suggests moving GAN_DATA there if it does.
GAN_HOME="${GAN_HOME:-$HOME/magnisynth-gan}"
GAN_REPO="${GAN_REPO:-$GAN_HOME/MagniSynth}"
GAN_VENV="${GAN_VENV:-$GAN_HOME/venv}"
GAN_DATA="${GAN_DATA:-$GAN_HOME/data}"         # bundles, L1 shards, downloaded weights
GAN_RUNS="${GAN_RUNS:-$GAN_HOME/runs}"         # checkpoints, logs, model cards
OSC_PROJECT_DIR="/fs/ess/${OSC_ACCOUNT}"       # exists only if project space was requested
OSC_SCRATCH_DIR="/fs/scratch/${OSC_ACCOUNT}"   # large, but purged; never the only copy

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

# Module names (VERIFY). env_setup.sh falls back to the system python3 if loading fails.
PYTHON_MODULE="${PYTHON_MODULE:-python/3.12}"
CUDA_MODULE="${CUDA_MODULE:-}"                 # the pip CUDA wheels bundle their runtime; usually empty

# Patience before Slurm's time limit: jobs ask Slurm for SIGUSR1 this many seconds early and
# checkpoint on it (GAN-FR26).
SIGNAL_LEAD_SECONDS="${SIGNAL_LEAD_SECONDS:-600}"

export OSC_ACCOUNT CLUSTER GAN_HOME GAN_REPO GAN_VENV GAN_DATA GAN_RUNS \
       GPU_PER_NODE_FLAG CPUS_PER_GPU DEFAULT_BATCH CUDA_WHEEL_INDEX PYTHON_MODULE CUDA_MODULE \
       SIGNAL_LEAD_SECONDS OSC_PROJECT_DIR OSC_SCRATCH_DIR
