#!/usr/bin/env bash
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:09:00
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
ref="$run/${1:?}"
shift
test -s "$ref/complete.json"
test -s "$run/response-support-v1/complete.json"
test -s "$run/response-held-v2/complete.json"
out="$run/response-test-$SLURM_JOB_ID"
mkdir "$out"
models=(direct)
for m in "$@"
do
    [[ "$m" =~ ^physical-[a-z0-9_-]+$ ]]
    test -s "$run/$m/complete.json"
    models+=("$run/$m")
done
for part in all extra
do
    "$NNDL_ROOT/envs/cosmos-cu128/bin/python" -u -B compare_feedback.py "$run" "$out" "$ref" \
        "${models[@]}" --device cuda --part "$part" --batch 160 --threads 2
done
cd "$out"
sha256sum -- *.npz > results.sha256
printf '{"models":%d,"complete":true}\n' "${#models[@]}" > complete.json
