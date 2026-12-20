#!/usr/bin/env bash
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=5G
#SBATCH --time=00:16:00
#SBATCH --gres=gpu:1
set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?}" "${NNDL_ROOT:?}" "${NNDL_SOURCE:?}" "${CUDA_VISIBLE_DEVICES:?}"
cd "$NNDL_SOURCE"
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV CONDA_PREFIX
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
run="$NNDL_ROOT/runs"
test -s "$run/contact-fit-v1/complete.json"
test -s "$run/contact-training-v1/complete.json"
[[ "$(df -Pk "$run" | awk 'NR==2{print $4}')" -gt 1048576 ]]
nvidia-smi --query-gpu=name,memory.free,driver_version --format=csv
exec "$NNDL_ROOT/envs/cosmos-cu128/bin/python" -B -u fit_adversarial.py "$run/adversarial-fit-$SLURM_JOB_ID" \
  "$run/contact-training-v1" "$run/contact-fit-v1" --steps 1800 --batch 96 --device cuda --interval 100
