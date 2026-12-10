#!/usr/bin/env bash
# Run the shared research schedule in an existing Slurm allocation.
set -euo pipefail
: "${SLURM_JOB_ID:?Run within the authorized GPU allocation.}"
export NNDL_ROOT="${NNDL_ROOT:-/insomnia001/depts/edu/users/aa5886/nndl-world-models}"
export NNDL_SOURCE
NNDL_SOURCE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
case "$SLURM_JOB_ID" in
    14280696) role=h100-burst ;;
    14285306) role=h100-short ;;
    14333782) role=two-a6000 ;;
    *) echo "This launcher is assigned to jobs 14280696, 14285306 and 14333782." >&2; exit 2 ;;
esac
run_dir="$NNDL_ROOT/runs/native-autonomous-20261209"
mkdir -p "$NNDL_ROOT/logs" "$run_dir"
exec > >(tee -a "$NNDL_ROOT/logs/native-study-$SLURM_JOB_ID.log") 2>&1
date --iso-8601=seconds
printf 'NNDL allocation: job=%s role=%s shared-study=%s\n' "$SLURM_JOB_ID" "$role" "$run_dir"
scontrol show job -o "$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv
# The elapsed-time margin supplements Slurm signals and works inside --cleanenv.
end_time=$(scontrol show job -o "$SLURM_JOB_ID" | sed -n 's/.* EndTime=\([^ ]*\).*/\1/p')
end_epoch=$(date -d "$end_time" +%s)
remaining=$((end_epoch - $(date +%s)))
(( remaining > 180 )) || { echo 'Allocation has less than three minutes remaining.'; exit 75; }
exec bash "$NNDL_SOURCE/cluster/run_research_gpu.sbatch" study \
    --config "$NNDL_SOURCE/configs/study.json" --run-dir "$run_dir" \
    --checkpoint "$NNDL_ROOT/models/praxis-1-droid" \
    --vae "$NNDL_ROOT/models/wan/Wan2.2_VAE.pth" \
    --text-encoder "$NNDL_ROOT/models/Qwen3.5-2B" \
    --sim-config "$NNDL_SOURCE/vendor/praxis-1-oss/configs/sim_droid.yaml" \
    --tracker-source "$NNDL_ROOT/models/cotracker3/source" \
    --tracker-checkpoint "$NNDL_ROOT/models/cotracker3/scaled_offline.pth" \
    --wall-seconds "$remaining" --stop-before-end-s 180 \
    --set "scene.assets_dir=$NNDL_ROOT/source/assets"
