#!/usr/bin/env bash
# These scheduler defaults target Columbia Insomnia.
# Override account, partition, and qos for another Slurm cluster.
#SBATCH --job-name=nndl-sim-smoke
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00

set -euo pipefail
NNDL_SUBMIT_DIR="${NNDL_SOURCE_DIR:-${SLURM_SUBMIT_DIR:?Submit this job from the repository root.}}"
source "$NNDL_SUBMIT_DIR/cluster/environment.sh"
export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID="${CUDA_VISIBLE_DEVICES%%,*}"
cd "$NNDL_SOURCE_DIR"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
"$NNDL_ROOT/envs/sim/bin/python" -B -u scripts/simulator_smoke.py \
  --seed 0 --steps 117 --output "$NNDL_ROOT/runs/smoke-$SLURM_JOB_ID"
