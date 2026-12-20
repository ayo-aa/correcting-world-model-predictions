#!/usr/bin/env bash
#SBATCH --job-name=nndl-praxis
#SBATCH --account=edu
#SBATCH --qos=free
#SBATCH --partition=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00

set -euo pipefail
: "${SLURM_JOB_ID:?Submit this job with sbatch.}"
export NNDL_ROOT="${NNDL_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
mode="${1:-setup}"
source_dir="$NNDL_ROOT/source"
if [[ $mode == capture || $mode == capture-check ]]; then
    source_dir="${NNDL_SOURCE:-$source_dir}"
fi
source "$source_dir/cluster/environment.sh"
if (( $# )); then shift; fi
case "$mode" in
    setup|record|preflight|capture|capture-check) ;;
    eval)
        (( $# > 0 )) || { echo "Specify at least one suite." >&2; exit 2; }
        for suite in "$@"; do
            case "$suite" in hard|droid|droid_guard) ;; *) echo "Unknown suite $suite" >&2; exit 2 ;; esac
        done ;;
    *) echo "Usage: setup | preflight | record [options] | capture | capture-check | eval SUITE ..." >&2; exit 2 ;;
esac

image="$NNDL_ROOT/envs/cuda-13.0.2-devel-ubuntu24.04.sif"
runtime="$NNDL_ROOT/envs/praxis-cu130"
vendor="$source_dir/vendor/praxis-1-oss"
if [[ ${NNDL_IN_PRAXIS_IMAGE:-0} != 1 ]]; then
    if ! command -v apptainer >/dev/null; then
        if ! type module >/dev/null 2>&1 && [[ -r /etc/profile.d/modules.sh ]]; then
            # Insomnia batch shells may lack the login-shell module definitions.
            set +u
            source /etc/profile.d/modules.sh
            set -u
        fi
        module load apptainer
        command -v apptainer
    fi
    export APPTAINER_CACHEDIR="$NNDL_ROOT/cache/apptainer"
    export APPTAINER_TMPDIR="$TMPDIR"
    mkdir -p "$APPTAINER_CACHEDIR" "$NNDL_ROOT/envs"
    if [[ $mode == setup ]]; then
        exec 9>"$NNDL_ROOT/envs/praxis-cu130.lock"
        flock 9
        if [[ ! -s $image ]]; then
            partial="${image%.sif}.$SLURM_JOB_ID.sif"
            trap 'rm -f -- "$partial"' EXIT
            apptainer pull --force "$partial" docker://nvidia/cuda:13.0.2-devel-ubuntu24.04
            apptainer inspect "$partial" >/dev/null
            mv "$partial" "$image"
            trap - EXIT
        fi
    fi
    args=(--cleanenv --bind "$NNDL_ROOT:$NNDL_ROOT" --pwd "$source_dir"
          --env "NNDL_ROOT=$NNDL_ROOT,NNDL_IN_PRAXIS_IMAGE=1,SLURM_JOB_ID=$SLURM_JOB_ID,SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-8}")
    if [[ $mode == capture || $mode == capture-check ]]; then
        if [[ -z ${SLURM_JOB_END_TIME:-} ]]; then
            stop=$(scontrol show job -o "$SLURM_JOB_ID" | sed -n 's/.* EndTime=\([^ ]*\).*/\1/p')
            SLURM_JOB_END_TIME=$(date -d "${stop:?Missing Slurm deadline}" +%s)
        fi
        export APPTAINERENV_SLURM_JOB_END_TIME="$SLURM_JOB_END_TIME"
        export APPTAINERENV_NNDL_SOURCE="$source_dir"
        # Bind the resolved recording directory even when it lives on a separate fileset.
        dest="$NNDL_ROOT/runs/option-b-capture-v2"
        mkdir -p "$dest"
        dest=$(realpath "$dest")
        [[ -w $dest ]] || { echo "Cannot write recording directory $dest" >&2; exit 1; }
        if [[ $dest != "$NNDL_ROOT/"* ]]; then
            args+=(--bind "$dest:$dest")
        fi
        export APPTAINERENV_NNDL_CAPTURE_DIR="$dest"
        # The cluster unpacks SIF images on some nodes. Prefer node-local space.
        if [[ -w /tmp ]] && (( $(df -Pk /tmp | awk 'NR==2{print $4}') > 16000000 )); then
            export APPTAINER_TMPDIR=/tmp TMPDIR=/tmp
        fi
        echo "Praxis $mode, job $SLURM_JOB_ID, release $source_dir, end $SLURM_JOB_END_TIME"
    fi
    if [[ $mode != setup && $mode != capture-check ]]; then
        args+=(--nv)
        if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then
            export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
        fi
        if [[ -d /usr/share/glvnd/egl_vendor.d ]]; then
            args+=(--bind /usr/share/glvnd/egl_vendor.d:/usr/share/glvnd/egl_vendor.d:ro)
        fi
        # --nv owns its library mount. Provide missing EGL dependencies separately.
        libraries=$(ldconfig -p)
        for name in libEGL.so.1 libGL.so.1 libGLdispatch.so.0 libGLX.so.0 libEGL_nvidia.so.0 \
            libOpenGL.so.0 libX11.so.6 libXext.so.6 libxcb.so.1 libXau.so.6 libXdmcp.so.6 \
            libbsd.so.0 libmd.so.0 libdrm.so.2; do
            lib=$(awk -v wanted="$name" '$1 == wanted && !p {p=$NF} END {print p}' <<< "$libraries")
            if [[ -n $lib ]]; then args+=(--bind "$lib:/opt/praxis-host-libs/$name:ro"); fi
        done
    fi
    exec apptainer exec "${args[@]}" "$image" bash "$source_dir/cluster/setup_praxis.sbatch" "$mode" "$@"
fi

export CUDA_HOME=/usr/local/cuda
export PATH="$runtime/bin:$CUDA_HOME/bin:$PATH"
export PRAXIS_CACHE_DIR="$NNDL_ROOT/cache/praxis-cu130"
export TORCHINDUCTOR_CACHE_DIR="$PRAXIS_CACHE_DIR/inductor"
export TRITON_CACHE_DIR="$PRAXIS_CACHE_DIR/triton"
mkdir -p "$PRAXIS_CACHE_DIR"
if [[ $mode == setup ]]; then
    uv="$NNDL_ROOT/envs/bin/uv"
    [[ -x $uv ]] || { echo "Missing project uv executable: $uv" >&2; exit 1; }
    for program in nvcc gcc g++ make; do command -v "$program"; done
    nvcc --version
    "$uv" python install 3.12.14
    if [[ ! -x $runtime/bin/python ]]; then "$uv" venv --python 3.12.14 "$runtime"; fi
    installer=("$uv" pip install --python "$runtime/bin/python")
    "${installer[@]}" torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu130
    "${installer[@]}" packaging ninja wheel setuptools
    # The upstream build passes its own -gencode switches, including sm_90.
    export CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS="$SLURM_CPUS_PER_TASK"
    "${installer[@]}" --no-build-isolation causal-conv1d==1.6.1
    "${installer[@]}" "$vendor/packages/praxis-sim" "$vendor[kernels,video]" \
        'flash-attn-4[cu13]==4.0.0b36' scipy==1.15.3 numpy==2.2.6 pillow==10.4.0 av==18.0.0 \
        torch==2.13.0 torchvision==0.28.0
    "${installer[@]}" --no-deps nvidia-cudnn-cu13==9.24.0.43
    "$runtime/bin/python" - <<'PY'
import importlib.metadata as md
import torch
import praxis
assert md.version("flash-attn-4") == "4.0.0b36"
assert md.version("causal-conv1d") == "1.6.1"
assert torch.version.cuda == "13.0", torch.version.cuda
assert torch.backends.cudnn.version() == 92400
print("Praxis CPU staging complete.", torch.__version__, md.version("praxis-sim"))
PY
    exit 0
fi

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/opt/praxis-host-libs"
export PRAXIS_LOAD_WORKERS=1
export PYTHONPATH="$vendor:$vendor/packages/praxis-sim/src"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl

if [[ $mode == capture || $mode == capture-check ]]; then
    export HF_HUB_OFFLINE=1
    export PYTHONPATH="$PYTHONPATH:$source_dir:$NNDL_ROOT/models/cotracker3/source"
    dest="${NNDL_CAPTURE_DIR:?Missing shared recording path}"
    export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS=1
    capture=("$runtime/bin/python" -u "$source_dir/scripts/record_praxis_research.py"
        --config "$vendor/configs/sim_droid.yaml" --output "$dest"
        --set "model.checkpoint=$NNDL_ROOT/models/praxis-1-droid"
        --set "model.vae_weights=$NNDL_ROOT/models/wan/Wan2.2_VAE.pth"
        --set "model.text_encoder=$NNDL_ROOT/models/Qwen3.5-2B"
        --set "scene.assets_dir=$PRAXIS_SIM_CACHE" --set scene.download=false)
    if [[ $mode == capture-check ]]; then
        export MUJOCO_GL=disable
        unset PYOPENGL_PLATFORM
        "$runtime/bin/python" -u "$source_dir/scripts/run_native_pilot.py" --help >/dev/null
        "$runtime/bin/python" -u - <<'PY'
from nndl_research.correction.native import verify_native_sources
from nndl_research.environments import TransferEnv
from nndl_research.tracking import load_frozen_cotracker
from pathlib import Path
import os
verify_native_sources()
for task in ("lift", "push"):
    env = TransferEnv(task, 0, render=False, scene_scheme="source-v1")
    env.close()
tracker = Path(os.environ["NNDL_ROOT"]) / "models" / "cotracker3"
print("Tracker", load_frozen_cotracker(tracker/"source", tracker/"scaled_offline.pth", device="cpu").identity)
PY
        exec "${capture[@]}" --smoke
    fi
fi

# A CUDA context persists for the lifetime of the probe. Retry in a new process.
probe_driver() {
    "$runtime/bin/python" - <<'PY'
import ctypes as c
cuda = c.CDLL("libcuda.so.1")
version = c.c_int()
rc = cuda.cuInit(0)
if not rc:
    rc = cuda.cuDriverGetVersion(c.byref(version))
print("CUDA probe", rc, version.value)
if rc in (35, 803, 804) or (rc == 0 and version.value < 13000):
    raise SystemExit(20)
if rc:
    raise RuntimeError(f"CUDA driver initialization returned {rc}")
PY
}
rc=0
probe_driver || rc=$?
if (( rc == 20 )); then
    compat="$CUDA_HOME/compat"
    [[ -e $compat/libcuda.so.1 ]] || { echo "Missing CUDA 13 compatibility library: $compat/libcuda.so.1" >&2; exit 1; }
    export LD_LIBRARY_PATH="$compat:$LD_LIBRARY_PATH"
    probe_driver
elif (( rc != 0 )); then
    exit "$rc"
fi
"$runtime/bin/python" - <<'PY'
import os
import torch
device_id = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0]
if device_id.isdigit():
    os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", device_id)
import mujoco
device = torch.cuda.get_device_properties(0)
assert device.major == 9 and torch.cuda.is_bf16_supported(), device
value = torch.ones(8, device="cuda", dtype=torch.bfloat16).sum().item()
assert value == 8
import flash_attn.cute
import causal_conv1d
ctx = mujoco.GLContext(64, 64)
ctx.make_current()
ctx.free()
print("CUDA and EGL ready.", device.name, device.total_memory)
PY
[[ $mode != preflight ]] || exit 0
cd "$vendor"
if [[ $mode == capture ]]; then
    # The recorder claims one scene at a time and atomically publishes verified episodes.
    status=0
    "${capture[@]}" || status=$?
    if (( status == 75 )); then
        echo "Stopped at an episode boundary before the Slurm deadline. Resume from $dest."
        exit 0
    fi
    exit "$status"
fi
if [[ $mode == eval ]]; then
    # Separate roots prevent the runner from reusing another suite's episode files.
    export HF_HUB_OFFLINE=1
    checkpoint="$NNDL_ROOT/models/praxis-1-droid"
    : "${SLURM_JOB_END_TIME:?Missing Slurm deadline in the Praxis container.}"
    for suite in "$@"; do
        out="$NNDL_ROOT/runs/runway-baseline-v1/$suite"
        mkdir -p "$out"
        (
            flock -n 9 || { echo "Suite $suite is already running." >&2; exit 1; }
            "$runtime/bin/python" -u "$source_dir/scripts/check_runway_suite.py" "$suite" "$out" "$NNDL_ROOT" --resume
            if [[ -f "$out/summary.json" ]]; then
                "$runtime/bin/python" -u "$source_dir/scripts/check_runway_suite.py" "$suite" "$out" "$NNDL_ROOT"
                exit 0
            fi
            status=0
            "$runtime/bin/python" -u "$source_dir/scripts/run_runway_window.py" --suite "$suite" \
                --checkpoint "$checkpoint" --out "$out" --no-video \
                --set "model.vae_weights=$NNDL_ROOT/models/wan/Wan2.2_VAE.pth" \
                --set "model.text_encoder=$NNDL_ROOT/models/Qwen3.5-2B" \
                --set "scene.assets_dir=$PRAXIS_SIM_CACHE" --set scene.download=false || status=$?
            if (( status == 75 )); then
                "$runtime/bin/python" -u "$source_dir/scripts/check_runway_suite.py" "$suite" "$out" "$NNDL_ROOT" --resume
                echo "Partial suite $suite. Resume from $out in a later allocation."
                exit 0
            fi
            if (( status != 0 )); then exit "$status"; fi
            "$runtime/bin/python" -u "$source_dir/scripts/check_runway_suite.py" "$suite" "$out" "$NNDL_ROOT"
        ) 9>"$out/.lock"
        [[ -f "$out/summary.json" ]] || exit 0
        if [[ $suite != "${!#}" ]] && (( SLURM_JOB_END_TIME - $(date +%s) < 900 )); then
            echo "Suite $suite finished. Start the next suite in a fresh allocation."
            exit 0
        fi
    done
    exit 0
fi
exec "$runtime/bin/python" -u "$source_dir/scripts/record_praxis_pair.py" \
    --config "$vendor/configs/sim_droid.yaml" --seed 0 --output "$NNDL_ROOT/runs/pair-$SLURM_JOB_ID" \
    --set "model.checkpoint=$NNDL_ROOT/models/praxis-1-droid" \
    --set "model.vae_weights=$NNDL_ROOT/models/wan/Wan2.2_VAE.pth" \
    --set "model.text_encoder=$NNDL_ROOT/models/Qwen3.5-2B" \
    --set "scene.assets_dir=$PRAXIS_SIM_CACHE" \
    --set task.name=pick_color_block --set task.prompt=null --set task.time_limit_s=null "$@"
