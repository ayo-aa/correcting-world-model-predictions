#!/usr/bin/env bash
#SBATCH --job-name=nndl-praxis-split
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:A6000:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=00:30:00
set -euo pipefail
: "${SLURM_JOB_ID:?Submit this pilot through Slurm.}"
: "${NNDL_SOURCE:?Export the absolute path to the staged research release.}"
export NNDL_ROOT="${NNDL_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export NNDL_SOURCE_DIR="$NNDL_SOURCE" PRAXIS_SIM_CACHE="$NNDL_ROOT/source/assets"
source "$NNDL_SOURCE/cluster/environment.sh"
runtime="$NNDL_ROOT/envs/praxis-cu130"
image="$NNDL_ROOT/envs/cuda-13.0.2-devel-ubuntu24.04.sif"
vendor="$NNDL_SOURCE/vendor/praxis-1-oss"
run_dir="$NNDL_ROOT/runs/praxis-split-$SLURM_JOB_ID"
if [[ ${NNDL_IN_PRAXIS_IMAGE:-0} != 1 ]]; then
    if ! command -v apptainer >/dev/null; then
        set +u
        if ! type module >/dev/null 2>&1; then
            source /etc/profile.d/modules.sh
        fi
        module load apptainer
        set -u
        command -v apptainer
    fi
    if [[ -z ${SLURM_JOB_END_TIME:-} ]]; then
        job_end=$(scontrol show job -o "$SLURM_JOB_ID" | sed -n 's/.* EndTime=\([^ ]*\).*/\1/p')
        SLURM_JOB_END_TIME=$(date -d "${job_end:?Missing Slurm end time.}" +%s)
    fi
    [[ $SLURM_JOB_END_TIME =~ ^[0-9]+$ ]] || { echo 'Invalid Slurm end time.' >&2; exit 2; }
    export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?Slurm must expose the assigned GPUs.}"
    args=(--cleanenv --nv --bind "$NNDL_ROOT:$NNDL_ROOT" --pwd "$NNDL_SOURCE"
          --env "NNDL_ROOT=$NNDL_ROOT,NNDL_SOURCE=$NNDL_SOURCE,NNDL_IN_PRAXIS_IMAGE=1"
          --env "SLURM_JOB_ID=$SLURM_JOB_ID,SLURM_JOB_END_TIME=$SLURM_JOB_END_TIME,SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-16}")
    if [[ -d /usr/share/glvnd/egl_vendor.d ]]; then
        args+=(--bind /usr/share/glvnd/egl_vendor.d:/usr/share/glvnd/egl_vendor.d:ro)
    fi
    # Apptainer owns /.singularity.d/libs. Supply the extra graphics libraries separately.
    libraries=$(ldconfig -p)
    for name in libEGL.so.1 libGL.so.1 libGLdispatch.so.0 libGLX.so.0 libEGL_nvidia.so.0 \
        libOpenGL.so.0 libX11.so.6 libXext.so.6 libxcb.so.1 libXau.so.6 libXdmcp.so.6 \
        libbsd.so.0 libmd.so.0 libdrm.so.2; do
        lib=$(awk -v wanted="$name" '$1 == wanted && !p {p=$NF} END {print p}' <<< "$libraries")
        if [[ -n $lib ]]; then args+=(--bind "$lib:/opt/praxis-host-libs/$name:ro"); fi
    done
    printf 'Pilot job %s on %s, visible GPUs %s, end epoch %s, output %s\n' \
        "$SLURM_JOB_ID" "$(hostname)" "$CUDA_VISIBLE_DEVICES" "$SLURM_JOB_END_TIME" "$run_dir"
    # Give container extraction a job-specific directory on the compute node.
    if [[ $(df -Pk /tmp | awk 'NR==2 {print $4}') -ge 16777216 ]]; then
        scratch=$(mktemp -d "/tmp/nndl-${UID}-${SLURM_JOB_ID}.XXXXXXXX")
        trap 'rm -rf -- "$scratch"' EXIT
        export APPTAINER_TMPDIR="$scratch" TMPDIR="$scratch"
    fi
    apptainer exec "${args[@]}" "$image" bash "$NNDL_SOURCE/cluster/praxis_split.sbatch"
    exit 0
fi

cd "$NNDL_SOURCE"
export CUDA_HOME=/usr/local/cuda
export PATH="$runtime/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/opt/praxis-host-libs"
export PYTHONPATH="$vendor:$vendor/packages/praxis-sim/src:$NNDL_SOURCE"
export HF_HUB_OFFLINE=1 PRAXIS_LOAD_WORKERS=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export PRAXIS_CACHE_DIR="$NNDL_ROOT/cache/praxis-split-cu130"
export TORCHINDUCTOR_CACHE_DIR="$PRAXIS_CACHE_DIR/inductor" TRITON_CACHE_DIR="$PRAXIS_CACHE_DIR/triton"
export PRAXIS_ENCODER_ATTENTION_BACKEND=triton PRAXIS_DECODER_ATTENTION_BACKEND=triton
export PRAXIS_VAE_DECODER_IMPL=reference
export PYTORCH_ALLOC_CONF=expandable_segments:True
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
first="${CUDA_VISIBLE_DEVICES%%,*}"
if [[ $first =~ ^[0-9]+$ ]]; then export MUJOCO_EGL_DEVICE_ID="$first"; fi
mkdir -p "$PRAXIS_CACHE_DIR"

# Retry driver initialization in a fresh interpreter to avoid a cached CUDA failure.
probe_driver() {
    "$runtime/bin/python" - <<'PY'
import ctypes as c
cuda = c.CDLL('libcuda.so.1')
version = c.c_int()
rc = cuda.cuInit(0) or cuda.cuDriverGetVersion(c.byref(version))
print('CUDA driver initialization', rc, 'version', version.value)
if rc in (35, 803, 804) or (rc == 0 and version.value < 13000):
    raise SystemExit(20)
if rc:
    raise RuntimeError(f'CUDA initialization failed with code {rc}')
PY
}
rc=0
probe_driver || rc=$?
if (( rc == 20 )); then
    [[ -e $CUDA_HOME/compat/libcuda.so.1 ]] || { echo 'Missing CUDA 13 compatibility library.' >&2; exit 1; }
    export LD_LIBRARY_PATH="$CUDA_HOME/compat:$LD_LIBRARY_PATH"
    probe_driver
elif (( rc )); then
    exit "$rc"
fi

"$runtime/bin/python" -u - <<'PY'
import torch
import mujoco
from nndl_research.correction.native import verify_native_sources
verify_native_sources()
if torch.cuda.device_count() != 2:
    raise RuntimeError('The pilot needs exactly two visible GPUs.')
for i in range(2):
    with torch.cuda.device(i):
        device = torch.cuda.get_device_properties(i)
        print('GPU', i, device.name, 'bytes', device.total_memory)
        if 'A6000' not in device.name or not torch.cuda.is_bf16_supported():
            raise RuntimeError('The pilot requires two BF16-capable A6000 GPUs.')
x = torch.ones((16, 16), dtype=torch.bfloat16, device='cuda:0', requires_grad=True)
y = x.to('cuda:1')
(y @ y).to('cuda:0').sum().backward()
if not torch.all(x.grad == 32).item():
    raise RuntimeError('Cross-device gradient check failed.')
ctx = mujoco.GLContext(64, 64)
ctx.make_current()
ctx.free()
print('EGL and cross-device BF16 gradients passed.')
PY

exec "$runtime/bin/python" -u scripts/run_native_pilot.py \
    --run-dir "$run_dir" --updates 1 --seed 0 --stop-before-end-s 150 \
    --checkpoint "$NNDL_ROOT/models/praxis-1-droid" \
    --vae "$NNDL_ROOT/models/wan/Wan2.2_VAE.pth" \
    --text-encoder "$NNDL_ROOT/models/Qwen3.5-2B" \
    --sim-config "$vendor/configs/sim_droid.yaml" \
    --tracker-source "$NNDL_ROOT/models/cotracker3/source" \
    --tracker-checkpoint "$NNDL_ROOT/models/cotracker3/scaled_offline.pth" \
    --set "scene.assets_dir=$PRAXIS_SIM_CACHE" --set scene.download=false
