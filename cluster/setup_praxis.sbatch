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
export NNDL_ROOT="${NNDL_ROOT:-/insomnia001/depts/edu/users/aa5886/nndl-world-models}"
source "$NNDL_ROOT/source/cluster/environment.sh"
mode="${1:-setup}"
if (( $# )); then shift; fi
case "$mode" in setup|record|preflight) ;; *) echo "Usage: setup | preflight | record [recorder options]" >&2; exit 2 ;; esac

image="$NNDL_ROOT/envs/cuda-13.0.2-devel-ubuntu24.04.sif"
runtime="$NNDL_ROOT/envs/praxis-cu130"
source_dir="$NNDL_ROOT/source"
vendor="$source_dir/vendor/praxis-1-oss"
if [[ ${NNDL_IN_PRAXIS_IMAGE:-0} != 1 ]]; then
    command -v apptainer >/dev/null || module load apptainer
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
    if [[ $mode != setup ]]; then
        args+=(--nv)
        if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then
            export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
        fi
        if [[ -d /usr/share/glvnd/egl_vendor.d ]]; then
            args+=(--bind /usr/share/glvnd/egl_vendor.d:/usr/share/glvnd/egl_vendor.d:ro)
        fi
        # Apptainer's --nv library list varies across installations. Include the
        # host GLVND dispatch libraries and the NVIDIA EGL vendor driver for MuJoCo.
        for name in libEGL.so.1 libGL.so.1 libGLdispatch.so.0 libGLX.so.0 libEGL_nvidia.so.0; do
            lib=$(ldconfig -p | awk -v wanted="$name" '$1 == wanted && !p {p=$NF} END {print p}')
            if [[ -n $lib ]]; then args+=(--bind "$lib:/.singularity.d/libs/$name:ro"); fi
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

# CUDA 13 needs a compatible user-space driver on older data-center GPUs.
# Read the host kernel module version independently of the container libraries.
driver=$(awk '/Kernel Module/ {for (i=1;i<=NF;i++) if ($i ~ /^[0-9]+\.[0-9]+/) {print $i; exit}}' /proc/driver/nvidia/version)
[[ -n $driver ]] || { echo "The NVIDIA kernel driver version is unavailable." >&2; exit 1; }
if (( ${driver%%.*} < 580 )); then
    compat="$CUDA_HOME/compat"
    [[ -e $compat/libcuda.so.1 ]] || { echo "Missing CUDA 13 compatibility library: $compat/libcuda.so.1" >&2; exit 1; }
    export LD_LIBRARY_PATH="$compat:${LD_LIBRARY_PATH:-}"
fi
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
"$runtime/bin/python" - <<'PY'
import ctypes
import torch
import mujoco
cuda = ctypes.CDLL("libcuda.so.1")
code = cuda.cuInit(0)
if code:
    raise RuntimeError(f"CUDA driver initialization returned {code}")
version = ctypes.c_int()
assert cuda.cuDriverGetVersion(ctypes.byref(version)) == 0 and version.value >= 13000, version.value
device = torch.cuda.get_device_properties(0)
assert device.major == 9 and torch.cuda.is_bf16_supported(), device
value = torch.ones(8, device="cuda", dtype=torch.bfloat16).sum().item()
assert value == 8
import flash_attn.cute
import causal_conv1d
ctx = mujoco.GLContext(64, 64)
ctx.make_current()
ctx.free()
print("CUDA and EGL ready.", device.name, device.total_memory, version.value)
PY
[[ $mode == record ]] || exit 0
cd "$vendor"
exec "$runtime/bin/python" -u "$source_dir/scripts/record_praxis_pair.py" \
    --config "$vendor/configs/sim_droid.yaml" --seed 0 --output "$NNDL_ROOT/runs/pair-$SLURM_JOB_ID" \
    --set "model.checkpoint=$NNDL_ROOT/models/praxis-1-droid" \
    --set "model.vae_weights=$NNDL_ROOT/models/wan/Wan2.2_VAE.pth" \
    --set "model.text_encoder=$NNDL_ROOT/models/Qwen3.5-2B" \
    --set "scene.assets_dir=$PRAXIS_SIM_CACHE" \
    --set task.name=pick_color_block --set task.prompt=null --set task.time_limit_s=null "$@"
