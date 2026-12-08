#!/usr/bin/env bash
# These scheduler defaults target Columbia Insomnia.
# Override account, partition, and qos for another Slurm cluster.
#SBATCH --job-name=nndl-sim-setup
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:15:00

set -euo pipefail
NNDL_SUBMIT_DIR="${NNDL_SOURCE_DIR:-${SLURM_SUBMIT_DIR:?Submit this job from the repository root.}}"
exec bash "$NNDL_SUBMIT_DIR/cluster/setup_sim.sh"
