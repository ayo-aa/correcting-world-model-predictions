#!/usr/bin/env bash
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=7G
#SBATCH --time=00:08:00
#SBATCH --gres=gpu:1
set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?}" "${NNDL_ROOT:?}" "${NNDL_SOURCE:?}" "${CUDA_VISIBLE_DEVICES:?}"
cd "$NNDL_SOURCE"
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV CONDA_PREFIX
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
run="$NNDL_ROOT/runs"
test -s "$run/contact-fit-v1/complete.json"
mode="${1:-live}"
[[ "$mode" == "live" || "$mode" == "tape" ]]
forecast="$run/${2:-adversarial-fit-14538105}"
test -s "$forecast/complete.json"
if [[ "$mode" == "live" ]]; then
    for i in {0..5}; do
        test -s "$run/critic-fit-$i-audit-v1/complete.json"
    done
else
    test -s "$run/critic-tape-fit-v1/complete.json"
fi
[[ "$(df -Pk "$run" | awk 'NR==2{print $4}')" -gt 1048576 ]]
scratch=$(mktemp -d "/tmp/grip-fit-$SLURM_JOB_ID.XXXXXXXX")
trap 'rm -f -- "$scratch/geometry.npz"; rmdir "$scratch"' EXIT
base="$NNDL_ROOT/releases/option-b-20261214-r2"
vendor="$base/vendor/praxis-1-oss"
export PRAXIS_SIM_CACHE="$NNDL_ROOT/source/assets"
nvidia-smi --query-gpu=name,memory.free,driver_version --format=csv
MUJOCO_GL=disable PYTHONPATH="$NNDL_SOURCE:$base:$vendor/packages/praxis-sim/src:$vendor" \
    "$NNDL_ROOT/envs/praxis-cu130/bin/python" -B -u cache_grip_goals.py "$NNDL_ROOT" "$run" "$scratch/geometry.npz"
"$NNDL_ROOT/envs/cosmos-cu128/bin/python" -B -u fit_grip.py "$NNDL_ROOT" "$run" \
    "$run/critic-$mode-fit-$SLURM_JOB_ID" "$forecast" \
    --continuation "$mode" --device cuda --cache "$scratch/geometry.npz"
