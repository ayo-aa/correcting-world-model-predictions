#!/usr/bin/env bash
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:11:00
#SBATCH --gres=gpu:1
set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?}" "${NNDL_ROOT:?}" "${NNDL_SOURCE:?}" "${CUDA_VISIBLE_DEVICES:?}"
cd "$NNDL_SOURCE"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV CONDA_PREFIX
run="$NNDL_ROOT/runs"
test -s "$run/response-fit-v2/complete.json"
test -s "$run/response-aug-v3/complete.json"
[[ "$(df -Pk "$NNDL_ROOT" | awk 'NR==2 {print $4}')" -gt 1048576 ]]
nvidia-smi --query-gpu=name,memory.free,driver_version --format=csv
export PYTHONHASHSEED=0
for seed in 1729 2718 3141
do
    for variant in "$@"
    do
        [[ "$variant" =~ ^(balanced|known_delay|known_both)$ ]]
        "$NNDL_ROOT/envs/cosmos-cu128/bin/python" -u -B balanced_response.py \
          "$run/response-fit-v2" "$run/physical-$variant-$SLURM_JOB_ID-$seed" --device cuda \
          --extra "$run/response-aug-v3" --steps 1800 --seed "$seed" --batch 24 --variant "$variant"
    done
done
