#!/usr/bin/env bash
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --ntasks=1
set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?}" "${NNDL_ROOT:?}" "${NNDL_SOURCE:?}"
cd "$NNDL_SOURCE"
base="$NNDL_ROOT/releases/option-b-20261214-r2"
vendor="$base/vendor/praxis-1-oss"
if ! command -v apptainer >/dev/null; then
    set +u
    if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
    module load apptainer
    set -u
fi
p="$NNDL_ROOT/runs/${1:?dataset}"
source_path=$(realpath "$p")
args=(--cleanenv --bind "$NNDL_ROOT:$NNDL_ROOT" --pwd "$NNDL_SOURCE"
      --env "PYTHONPATH=$NNDL_SOURCE:$base:$vendor/packages/praxis-sim/src:$vendor"
      --env "PRAXIS_SIM_CACHE=$NNDL_ROOT/source/assets,MUJOCO_GL=disable,OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1,PYTHONDONTWRITEBYTECODE=1")
if [[ "$source_path" != "$NNDL_ROOT/"* ]]; then args+=(--bind "$source_path:$source_path:ro"); fi
if (( $(df -Pk /tmp | awk 'NR==2{print $4}') >= 16000000 )); then
    export APPTAINER_TMPDIR=/tmp TMPDIR=/tmp
fi
[[ "$(df -Pk "$NNDL_ROOT" | awk 'NR==2{print $4}')" -gt 2097152 ]]
if [[ "${2:-}" == experiment ]]; then
    script="${3:?script}"
    [[ "$script" == *.py && -f "$script" ]]
    task=("$script" "${@:4}")
else
    task=(replay.py "$p" "$NNDL_ROOT/runs/praxis-audit-$SLURM_JOB_ID" --workers "$SLURM_CPUS_PER_TASK" "${@:2}")
fi
exec apptainer exec "${args[@]}" "$NNDL_ROOT/envs/cuda-13.0.2-devel-ubuntu24.04.sif" \
    "$NNDL_ROOT/envs/praxis-cu130/bin/python" -u -B "${task[@]}"
