#!/usr/bin/env bash
# One training job:  submit.sh train CONFIG RUN_DIR [--set KEY=VALUE ...]
# SLURM sends USR1 SIGNAL_LEAD_SECONDS before the time limit; it is forwarded to Python, which
# checkpoints and exits (GAN-FR26). Without RUN_DIR/DONE the job resubmits itself, after this one
# ends, while CHAIN_LEFT > 0, so a run continues across job time limits (GAN-FR56) but a failing
# run cannot loop forever.
set -uo pipefail
. "${SLURM_SUBMIT_DIR:-$(pwd)}/plan/GAN_plan/osc/_job_env.sh"
CONFIG="${1:?CONFIG}"; RUN_DIR="${2:?RUN_DIR}"
python -m magnigan.train run "$@" &
PID=$!
trap 'echo "[train.sbatch] USR1: asking the run to checkpoint"; kill -USR1 "$PID" 2>/dev/null' USR1
CANCELLED=0   # a TERM is a cancel (scancel / preemption): checkpoint, but do not resubmit (review M2)
trap 'CANCELLED=1; kill -TERM "$PID" 2>/dev/null' TERM
wait "$PID"; STATUS=$?
while kill -0 "$PID" 2>/dev/null; do wait "$PID"; STATUS=$?; done   # wait again after a trapped signal
echo "[train.sbatch] python exited with $STATUS"
if [ ! -f "$RUN_DIR/DONE" ]; then
  if [ "$CANCELLED" -eq 0 ] && [ "${CHAIN_LEFT:-0}" -gt 0 ] && [ "$STATUS" -eq 0 ]; then
    echo "[train.sbatch] not finished; resubmitting (CHAIN_LEFT=$((CHAIN_LEFT - 1)))"
    CHAIN_LEFT=$((CHAIN_LEFT - 1)) DEPENDENCY="afterany:${SLURM_JOB_ID}" \
      bash "$HERE/submit.sh" train "$@"
  else
    echo "[train.sbatch] not finished and not resubmitting (status $STATUS, CHAIN_LEFT ${CHAIN_LEFT:-0}, cancelled $CANCELLED)"
  fi
fi
exit "$STATUS"
