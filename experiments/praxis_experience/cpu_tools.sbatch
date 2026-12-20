#!/usr/bin/env bash
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --ntasks=1
set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?}" "${NNDL_ROOT:?}" "${NNDL_SOURCE:?}"
cd "$NNDL_SOURCE"
script="${1:?script}"
shift
[[ "$script" =~ ^[a-z_0-9]+\.py$ && -s "$script" ]]
[[ "$(df -Pk "$NNDL_ROOT" | awk 'NR==2{print $4}')" -gt 2097152 ]]
base="$NNDL_ROOT/releases/option-b-20261214-r2"
vendor="$base/vendor/praxis-1-oss"
export PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PRAXIS_SIM_CACHE="$NNDL_ROOT/source/assets"
export PYTHONPATH="$NNDL_SOURCE:$base:$vendor/packages/praxis-sim/src:$vendor"
exec "$NNDL_ROOT/envs/praxis-cu130/bin/python" -B -u "$script" "$@"
