#!/usr/bin/env bash
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --ntasks=1
set -euo pipefail
umask 077
: "${NNDL_ROOT:?}" "${NNDL_SOURCE:?}" "${SLURM_JOB_ID:?}"
base="$NNDL_ROOT/releases/option-b-20261214-r2"
vendor="$base/vendor/praxis-1-oss"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=disable
export PRAXIS_SIM_CACHE="$NNDL_ROOT/source/assets"
export PYTHONPATH="$NNDL_SOURCE:$base:$vendor/packages/praxis-sim/src:$vendor"
export PYTHONDONTWRITEBYTECODE=1
cd "$NNDL_SOURCE"
[[ "$(df -Pk "$NNDL_ROOT" | awk 'NR==2{print $4}')" -gt 2097152 ]]
case "${1:?mode}" in
    replay)
        exec "$NNDL_ROOT/envs/sim/bin/python" -B -u replay.py "$NNDL_ROOT/runs/${2:?cohort}" \
          "$NNDL_ROOT/runs/praxis-audit-$SLURM_JOB_ID" --workers "$SLURM_CPUS_PER_TASK" "${@:3}" ;;
    run)
        script="${2:?script}"
        test -f "$script" && [[ "$script" == *.py ]]
        exec "$NNDL_ROOT/envs/sim/bin/python" -B -u "$script" "${@:3}" ;;
    *) exit 2 ;;
esac
