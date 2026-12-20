#!/usr/bin/env bash
#SBATCH --job-name=nndl-cosmos-l40s
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --qos=burst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --time-min=01:00:00
set -euo pipefail
: "${SLURM_JOB_ID:?Submit this launcher through Slurm.}"
export NNDL_ROOT="${NNDL_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export COSMOS_ROOT="${COSMOS_ROOT:-$NNDL_ROOT/cosmos}"
export COSMOS_SOURCE="${COSMOS_SOURCE:-$COSMOS_ROOT/source}"
export COSMOS_GPU="${COSMOS_GPU:-l40s}"
case "$COSMOS_GPU" in
    l40s) gres=l40s; run=mvp-v1 ;;
    a6000) gres=A6000; run=mvp-v1-a6000 ;;
    *) echo 'COSMOS_GPU must be l40s or a6000.' >&2; exit 2 ;;
esac
export COSMOS_OUTPUT="${COSMOS_OUTPUT:-$COSMOS_ROOT/runs/$run}"
[[ $COSMOS_SOURCE == /* && $COSMOS_OUTPUT == /* ]] || { echo 'Use absolute source and run paths.' >&2; exit 2; }
# Slurm runs the submitted file from its spool directory.
source "$COSMOS_SOURCE/cluster/cosmos_environment.sh"
if [[ ${NNDL_IN_COSMOS_IMAGE:-0} != 1 ]]; then
    # Resolve aliases before creating any run-specific files, including the probe reports.
    COSMOS_OUTPUT=$(python3 - "$COSMOS_ROOT" "$COSMOS_GPU" "$COSMOS_OUTPUT" <<'PYTHON'
import sys
from pathlib import Path
root, gpu, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]).resolve()
other = (root / 'runs' / ('mvp-v1' if gpu == 'a6000' else 'mvp-v1-a6000')).resolve()
if other == out or other in out.parents or out in other.parents:
    raise SystemExit('The requested run overlaps the other GPU output directory.')
print(out)
PYTHON
)
    export COSMOS_OUTPUT
    image="$NNDL_ROOT/envs/cuda-13.0.2-devel-ubuntu24.04.sif"
    [[ -s $image ]] || { echo 'The verified CUDA image is missing.' >&2; exit 1; }
    command -v apptainer >/dev/null || module load apptainer
    end_time=$(scontrol show job -o "$SLURM_JOB_ID" | awk '{for(i=1;i<=NF;i++) if ($i ~ /^EndTime=/) print substr($i,9)}')
    [[ -n $end_time && $end_time != Unknown ]] || { echo 'Slurm has no finite EndTime.' >&2; exit 1; }
    end_epoch=$(date -d "$end_time" +%s)
    [[ $end_epoch =~ ^[0-9]+$ ]] || { echo 'Unable to parse Slurm EndTime.' >&2; exit 1; }
    export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?Slurm did not expose the assigned GPU.}"
    args=(--cleanenv --nv --bind "$NNDL_ROOT:$NNDL_ROOT" --pwd "$COSMOS_VENDOR"
          --env "NNDL_ROOT=$NNDL_ROOT,COSMOS_ROOT=$COSMOS_ROOT,COSMOS_SOURCE=$COSMOS_SOURCE,COSMOS_OUTPUT=$COSMOS_OUTPUT,COSMOS_GPU=$COSMOS_GPU"
          --env "NNDL_IN_COSMOS_IMAGE=1,SLURM_JOB_ID=$SLURM_JOB_ID,SLURM_JOB_END_TIME=$end_epoch,SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-8}")
    if [[ -d /usr/share/glvnd/egl_vendor.d ]]; then
        args+=(--bind /usr/share/glvnd/egl_vendor.d:/usr/share/glvnd/egl_vendor.d:ro)
    fi
    # The minimal CUDA image lacks GL dispatch and OpenCV's X11 and GLib dependencies.
    # Apptainer --nv owns /.singularity.d/libs and already mounts EGL there.
    libraries=$(ldconfig -p)
    for name in libEGL.so.1 libGL.so.1 libGLX.so.0 libGLdispatch.so.0 libEGL_nvidia.so.0 libOpenGL.so.0 \
        libX11.so.6 libXext.so.6 libxcb.so.1 libXau.so.6 libXdmcp.so.6 libglib-2.0.so.0 libgthread-2.0.so.0 \
        libpcre.so.1 libSM.so.6 libICE.so.6 libbsd.so.0 libmd.so.0 libXrender.so.1 libuuid.so.1 \
        libgobject-2.0.so.0 libdrm.so.2; do
        lib=$(awk -v wanted="$name" '$1 == wanted && !p {p=$NF} END {print p}' <<< "$libraries")
        if [[ -n $lib ]]; then args+=(--bind "$lib:/opt/cosmos-host-libs/$name:ro"); fi
    done
    printf 'Cosmos job %s uses Slurm EndTime %s and run directory %s\n' "$SLURM_JOB_ID" "$end_time" "$COSMOS_OUTPUT"
    mkdir -p "$COSMOS_OUTPUT/hardware"
    progress_before=$(find "$COSMOS_OUTPUT" -path '*/chunk_*/record.json' -type f | wc -l)
    rc=0
    apptainer exec "${args[@]}" "$image" bash "$COSMOS_SOURCE/cluster/run_cosmos.sbatch" || rc=$?
    if (( rc == 75 )); then
        # Continue only a verified, productive pause from this allocation.
        python3 - "$COSMOS_OUTPUT" "$SLURM_JOB_ID" "$progress_before" "$COSMOS_GPU" <<'PY'
import json, sys
from pathlib import Path
root, job, previous = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
report = json.loads((root / 'hardware' / f'job_{job}.json').read_text())
status = json.loads((root / 'status.json').read_text())
progress = len(list(root.glob('**/chunk_*/record.json')))
if (report.get('job') != job or report.get('requested_gpu') != sys.argv[4] or
        report.get('status') != 'paused' or status.get('status') != 'paused'):
    raise SystemExit('Continuation requires this allocation to save a clean pause.')
if progress <= previous:
    raise SystemExit('The allocation saved no new action chunks. Inspect the run before continuing.')
PY
        next_job=$(sbatch --parsable --dependency="afterok:$SLURM_JOB_ID" --kill-on-invalid-dep=yes \
            --gres="gpu:$gres:1" --job-name="nndl-cosmos-$COSMOS_GPU" \
            --chdir="$COSMOS_VENDOR" --output="$COSMOS_ROOT/logs/cosmos-%j.out" \
            --error="$COSMOS_ROOT/logs/cosmos-%j.err" \
            --export="ALL,NNDL_ROOT=$NNDL_ROOT,COSMOS_ROOT=$COSMOS_ROOT,COSMOS_SOURCE=$COSMOS_SOURCE,COSMOS_OUTPUT=$COSMOS_OUTPUT,COSMOS_GPU=$COSMOS_GPU,NNDL_IN_COSMOS_IMAGE=0" \
            "$COSMOS_SOURCE/cluster/run_cosmos.sbatch")
        [[ $next_job =~ ^[0-9]+(\;[[:alnum:]_-]+)?$ ]] || { echo 'Unrecognized continuation job ID.' >&2; exit 1; }
        printf '{"parent_job":"%s","continuation_job":"%s","status":"submitted"}\n' \
            "$SLURM_JOB_ID" "$next_job" > "$COSMOS_OUTPUT/hardware/continuation_$SLURM_JOB_ID.json"
        printf 'Cosmos saved progress and submitted continuation job %s.\n' "$next_job"
        exit 0
    fi
    exit "$rc"
fi

: "${SLURM_JOB_END_TIME:?Missing absolute Slurm deadline.}"
export PATH="$COSMOS_RUNTIME/bin:/usr/local/cuda/bin:$PATH"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export __EGL_VENDOR_LIBRARY_FILENAMES="$COSMOS_VENDOR/cosmos_policy/experiments/robot/libero/10_nvidia.json"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" OPENBLAS_NUM_THREADS=1
cache="$COSMOS_ROOT/cache/$COSMOS_GPU"
export TRITON_CACHE_DIR="$cache/triton" TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
export TORCH_EXTENSIONS_DIR="$cache/extensions" NUMBA_CACHE_DIR="$cache/numba"
export CUDA_CACHE_PATH="$cache/cuda" XDG_CACHE_HOME="$cache/xdg"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$NUMBA_CACHE_DIR" \
    "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME" "$COSMOS_OUTPUT/hardware"
cd "$COSMOS_VENDOR"
python="$COSMOS_RUNTIME/bin/python"
[[ -x $python && -s $COSMOS_ROOT/environment-ready.json && -s $COSMOS_ROOT/assets-manifest.json ]] || {
    echo 'The Cosmos environment or local assets are incomplete.' >&2; exit 1;
}
nvidia=$("$python" -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/nvidia")')
# Transformer Engine searches CUDA_HOME recursively for NVRTC before consulting the dynamic linker.
export CUDA_HOME="$nvidia/cuda_nvrtc" CUDNN_HOME="$nvidia/cudnn"
[[ -s $CUDA_HOME/lib/libnvrtc.so.12 && -s $CUDNN_HOME/lib/libcudnn.so.9 ]] || {
    echo 'CUDA 12 NVRTC or cuDNN 9 is missing from the Cosmos environment.' >&2; exit 1;
}
# Start with the host driver that Apptainer mapped into the container. Some CUDA
# images put their forward compatibility directory ahead of the host by default.
IFS=: read -ra paths <<< "${LD_LIBRARY_PATH:-}"
export LD_LIBRARY_PATH=/.singularity.d/libs:/opt/cosmos-host-libs
for lib in "${paths[@]}"; do
    case "${lib%/}" in
        ""|/.singularity.d/libs|/opt/cosmos-host-libs|*/compat|*/stubs) continue ;;
    esac
    export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$lib"
done
for lib in "$nvidia"/*/lib; do
    if [[ -d $lib ]]; then export LD_LIBRARY_PATH="$lib:$LD_LIBRARY_PATH"; fi
done

run_cuda_probe() {
    local seconds
    seconds=$(( SLURM_JOB_END_TIME - $(date +%s) - 180 ))
    (( seconds > 0 )) || { echo 'No time remains for the GPU check.' >&2; return 1; }
    if (( seconds > 240 )); then seconds=240; fi
    timeout --kill-after=15s "${seconds}s" "$python" -u "$COSMOS_SOURCE/scripts/probe_cosmos_cuda.py" \
        --gpu "$COSMOS_GPU" --output "$COSMOS_OUTPUT/hardware/probe_${SLURM_JOB_ID}_${COSMOS_DRIVER_MODE}.json"
}
export COSMOS_DRIVER_MODE=native
probe_rc=0
run_cuda_probe || probe_rc=$?
if (( probe_rc == 20 )); then
    # Retry only a classified driver compatibility failure in a fresh CUDA process.
    compat=/usr/local/cuda/compat
    [[ -s $compat/libcuda.so.1 ]] || { echo 'The CUDA compatibility library is unavailable.' >&2; exit 1; }
    export COSMOS_DRIVER_MODE=compat LD_LIBRARY_PATH="$compat:$LD_LIBRARY_PATH"
    run_cuda_probe
elif (( probe_rc != 0 )); then
    echo "The native GPU check failed with exit code $probe_rc." >&2
    exit "$probe_rc"
fi
# Bound imports and renderer creation as well as the experiment's chunk-level pause.
remaining=$(( SLURM_JOB_END_TIME - $(date +%s) - 150 ))
if (( remaining <= 0 )); then
    echo 'The allocation has reached the save margin before model startup.'
    exit 1
fi
rc=0
timeout --preserve-status --signal=TERM --kill-after=90s "${remaining}s" \
    "$python" -u "$COSMOS_SOURCE/scripts/preflight_cosmos_gpu.py" || rc=$?
case $rc in
    0) echo 'Cosmos completed all assigned training and paired evaluations.' ;;
    75) echo 'Cosmos paused with partial results. The host launcher will verify progress and submit continuation.'; exit 75 ;;
    *) printf 'Cosmos failed with exit code %s. Check the job log and GPU report.\n' "$rc" >&2; exit "$rc" ;;
esac
