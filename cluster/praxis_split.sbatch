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
if (( $(df -Pk "$NNDL_ROOT" | awk 'NR==2{print $4}') < 12582912 )); then
    echo "Insufficient storage for native pilot and caches" >&2
    exit 2
fi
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
    apptainer exec "${args[@]}" "$image" bash "$NNDL_SOURCE/cluster/praxis_split.sbatch" "$@"
    exit 0
fi

cd "$NNDL_SOURCE"
export CUDA_HOME=/usr/local/cuda
export PATH="$runtime/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/opt/praxis-host-libs"
export PYTHONPATH="$vendor:$vendor/packages/praxis-sim/src:$NNDL_SOURCE"
export HF_HUB_OFFLINE=1 PRAXIS_LOAD_WORKERS=1 PYTHONDONTWRITEBYTECODE=1
export TORCHINDUCTOR_COMPILE_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
if [[ -w /tmp && $(df -Pk /tmp | awk 'NR==2{print $4}') -ge 4194304 ]]; then
    localcache=$(mktemp -d "/tmp/nndl-correction-$SLURM_JOB_ID.XXXXXXXX")
    export PRAXIS_CACHE_DIR="$localcache"
    trap 'rm -rf -- "$localcache"' EXIT
else
    export PRAXIS_CACHE_DIR="$NNDL_ROOT/cache/experience-split-cu130-$SLURM_JOB_ID"
fi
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
count = torch.cuda.device_count()
if count not in (1, 2):
    raise RuntimeError("Request one large card or two 48 GiB cards")
for i in range(count):
    with torch.cuda.device(i):
        d = torch.cuda.get_device_properties(i)
        print("Assigned",i,d.name,d.total_memory)
        if not torch.cuda.is_bf16_supported() or d.total_memory < (75 if count==1 else 43)*1024**3:
            raise RuntimeError("Insufficient GPU memory or BF16 support")
if count == 2:
    print('Peer access', torch.cuda.can_device_access_peer(0,1), torch.cuda.can_device_access_peer(1,0))
    def verify(left, right, dtype):
        x = torch.ones((16, 16), dtype=dtype, device=left, requires_grad=True)
        y = x.cpu().to(right)
        z = (y @ y).cpu().to(left)
        z.sum().backward()
        actual = x.grad.cpu()
        correct = torch.equal(actual, torch.full_like(actual,32)) and torch.all(z.cpu()==16).item()
        print('Staged forward and backward',left,right,dtype,actual.amin().item(),actual.amax().item(),correct)
        if not correct:
            raise RuntimeError('Staged transfer failed the analytic gradient or forward check')
    for dtype in (torch.float32,torch.bfloat16):
        for a,b in ((0,0),(1,1),(0,1),(1,0)):
            verify(f'cuda:{a}', f'cuda:{b}',dtype)
    x = torch.arange(16384,dtype=torch.float32).reshape(128,128).bfloat16()
    assert torch.equal(x.to('cuda:0').cpu().to('cuda:1').cpu(), x)
ctx = mujoco.GLContext(64, 64)
ctx.make_current()
ctx.free()
print("EGL passed")
if count == 1 and torch.cuda.get_device_properties(0).total_memory >= 94*1024**3:
    from nndl_research.correction.native import _SavedActivations
    from torch.utils.checkpoint import checkpoint
    def evaluate(context):
        x = torch.linspace(-.2, .8, 60, device="cuda").reshape(3,4,5).requires_grad_()
        with context:
            a = x.transpose(1,2).sin()
            b = checkpoint(lambda m: m.cos()*m, a, use_reentrant=False)
            loss = (b*a).sum()
        return loss.detach(), torch.autograd.grad(loss,x)[0]
    saved = _SavedActivations(480)
    original = evaluate(torch.autograd.graph.save_on_cpu(pin_memory=False))
    candidate = evaluate(torch.autograd.graph.saved_tensors_hooks(saved.pack,saved.unpack))
    assert saved.kept == 480 and saved.offloaded > 0
    for x0,x1 in zip(original, candidate, strict=True):
        torch.testing.assert_close(x0,x1,rtol=0,atol=0)
    print("CUDA decoder storage check passed for loss and gradients")
PY

export NNDL_TRACE_GRADIENTS=1
updates=${1:-1}
trial=${2:-0}
scale=${3:-65536}
"$runtime/bin/python" -u scripts/run_native_pilot.py \
    --run-dir "$run_dir" --updates "$updates" --seed "$trial" --loss-scale "$scale" --stop-before-end-s 150 \
    --checkpoint "$NNDL_ROOT/models/praxis-1-droid" \
    --vae "$NNDL_ROOT/models/wan/Wan2.2_VAE.pth" \
    --text-encoder "$NNDL_ROOT/models/Qwen3.5-2B" \
    --sim-config "$vendor/configs/sim_droid.yaml" \
    --tracker-source "$NNDL_ROOT/models/cotracker3/source" \
    --tracker-checkpoint "$NNDL_ROOT/models/cotracker3/scaled_offline.pth" \
    --set "scene.assets_dir=$PRAXIS_SIM_CACHE" --set scene.download=false
