#!/usr/bin/env bash
# These scheduler defaults target Columbia Insomnia.
# Override account, partition, and qos for another Slurm cluster.
#SBATCH --job-name=nndl-physics-check
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:05:00

set -euo pipefail
NNDL_SUBMIT_DIR="${NNDL_SOURCE_DIR:-${SLURM_SUBMIT_DIR:?Submit this job from the repository root.}}"
source "$NNDL_SUBMIT_DIR/cluster/environment.sh"
export MUJOCO_GL=disable
cd "$NNDL_SOURCE_DIR"
"$NNDL_ROOT/envs/sim/bin/python" -B -u scripts/simulator_smoke.py \
  --seed 0 --steps 117 --no-render --output "$NNDL_ROOT/runs/physics-$SLURM_JOB_ID"
