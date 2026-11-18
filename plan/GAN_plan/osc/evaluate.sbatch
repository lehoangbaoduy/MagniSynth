#!/usr/bin/env bash
# Scores methods on held-out specimens:  submit.sh evaluate BUNDLE OUT --methods ... --model NAME=DIR
set -euo pipefail
. "${SLURM_SUBMIT_DIR:-$(pwd)}/plan/GAN_plan/osc/_job_env.sh"
python -m magnigan.evaluate "$@"
