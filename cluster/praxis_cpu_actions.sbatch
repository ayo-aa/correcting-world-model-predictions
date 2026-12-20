#!/usr/bin/env bash
#SBATCH --job-name=nndl-praxis-actions
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
set -euo pipefail
umask 077
: "${NNDL_ROOT:?Specify the project directory}"
: "${NNDL_SOURCE:?Specify the staged release}"
split=${1:-all}
out="$NNDL_ROOT/runs/praxis-cpu-actions-v1"
options=()
case "$split" in
    boundary)
        split=train
        options=(--boundary --limit 8)
        out="$NNDL_ROOT/runs/praxis-cpu-boundary-v1" ;;
    train|eval|all) ;;
    *) exit 2 ;;
esac
export MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
vendor="$NNDL_SOURCE/vendor/praxis-1-oss"
export PYTHONPATH="$vendor/packages/praxis-sim/src"
mkdir -p "$out"
# A separate split can run in parallel. Prevent any overlap with an all-splits run.
if [[ $split != eval ]]; then exec 8>"$out/.train.lock"; flock -n 8; fi
if [[ $split != train ]]; then exec 9>"$out/.eval.lock"; flock -n 9; fi
exec "$NNDL_ROOT/envs/sim/bin/python" -B -u "$NNDL_SOURCE/scripts/praxis_cpu_actions.py" \
    --config "$vendor/configs/sim_droid.yaml" --assets "$NNDL_ROOT/source/assets" \
    --output "$out" --split "$split" "${options[@]}"
