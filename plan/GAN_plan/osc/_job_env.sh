# Common job environment (sourced by the .sbatch scripts).
HERE="${SLURM_SUBMIT_DIR:-$(pwd)}/plan/GAN_plan/osc"
# shellcheck source=settings.sh
. "$HERE/settings.sh"
if command -v module >/dev/null 2>&1; then module load "$PYTHON_MODULE" 2>/dev/null || true; fi
# shellcheck disable=SC1091
. "$GAN_VENV/bin/activate"
cd "$GAN_REPO"
echo "[$(date -u +%FT%TZ)] job ${SLURM_JOB_ID:-local} on $(hostname); repo $(git rev-parse --short HEAD 2>/dev/null)"
