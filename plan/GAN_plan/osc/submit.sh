#!/usr/bin/env bash
# Submit a MagniGAN job with the account / cluster settings from settings.sh (GAN-FR56).
#   bash plan/GAN_plan/osc/submit.sh gpu_check
#   bash plan/GAN_plan/osc/submit.sh pretrain_data OUT_DIR
#   bash plan/GAN_plan/osc/submit.sh train CONFIG RUN_DIR [--set KEY=VALUE ...]
#   bash plan/GAN_plan/osc/submit.sh evaluate BUNDLE OUT [evaluate args...]
# Environment: CLUSTER=cardinal|ascend, TIME (default 24:00:00), CHAIN_LEFT (train only, default 10),
# DEPENDENCY (optional sbatch --dependency value). Settings marked VERIFY in settings.sh apply.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=settings.sh
. "$HERE/settings.sh"
JOB="${1:?job name: gpu_check | pretrain_data | train | evaluate}"; shift
if [ "$JOB" = gpu_check ]; then TIME="${TIME:-00:15:00}"; else TIME="${TIME:-24:00:00}"; fi
echo "submit.sh: cluster $CLUSTER (batch $DEFAULT_BATCH), account $OSC_ACCOUNT, time $TIME, logs in $GAN_RUNS" >&2
COMMON=(--account="$OSC_ACCOUNT" --time="$TIME" --output="$GAN_RUNS/slurm-%x-%j.out")
[ -n "${DEPENDENCY:-}" ] && COMMON+=(--dependency="$DEPENDENCY")
mkdir -p "$GAN_RUNS"
case "$JOB" in
  gpu_check|train|evaluate)
    GPU=("$GPU_PER_NODE_FLAG" --cpus-per-task="$CPUS_PER_GPU")
    [ "$JOB" = train ] && GPU+=(--signal="B:USR1@$SIGNAL_LEAD_SECONDS")
    exec sbatch "${COMMON[@]}" "${GPU[@]}" --job-name="magnigan-$JOB" \
         --export=ALL,CHAIN_LEFT="${CHAIN_LEFT:-10}" "$HERE/$JOB.sbatch" "$@" ;;
  pretrain_data)
    exec sbatch "${COMMON[@]}" --cpus-per-task=4 --mem=32G --job-name="magnigan-$JOB" "$HERE/$JOB.sbatch" "$@" ;;
  *) echo "unknown job $JOB" >&2; exit 2 ;;
esac
