#!/usr/bin/env bash
# Builds the layer-L1 CAMELYON17 shards (CPU; downloads one slide at a time, GAN-FR59). Resumable.
#   submit.sh pretrain_data $GAN_DATA/l1_shards
set -euo pipefail
. "${SLURM_SUBMIT_DIR:-$(pwd)}/plan/GAN_plan/osc/_job_env.sh"
python -m magnigan.pretrain_data build "${1:?OUT_DIR}"
