#!/usr/bin/env bash
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=84G
#SBATCH --time=00:19:00
#SBATCH --gres=gpu:2
#SBATCH --constraint=A6000|l40|l40s
set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?}" "${NNDL_ROOT:?}" "${NNDL_SOURCE:?}" "${CUDA_VISIBLE_DEVICES:?}"
cd "$NNDL_SOURCE"
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV CONDA_PREFIX
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1
base="$NNDL_ROOT/releases/option-b-20261214-r2"
vendor="$base/vendor/praxis-1-oss"
pair="$NNDL_ROOT/releases/praxis-experience-20261218-breadth-r2"
dist="$pair/nndl_research/correction/distributed.py"
test "$(sha256sum "$dist" | cut -d' ' -f1)" = 64bde7b08d3aee140991490e4edf8dd2a9785a58778f2e38069aa518818b1815
export PYTHONPATH="$NNDL_SOURCE:$pair:$base:$vendor/packages/praxis-sim/src:$vendor"
export PRAXIS_SIM_CACHE="$NNDL_ROOT/source/assets"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PRAXIS_LOAD_WORKERS=1
unset TORCH_COMPILE_DISABLE
export TORCHINDUCTOR_COMPILE_THREADS=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
card="${CUDA_VISIBLE_DEVICES%%,*}"
if [[ "$card" =~ ^[0-9]+$ ]]; then export MUJOCO_EGL_DEVICE_ID="$card"; fi
test -s "$NNDL_ROOT/runs/option-b-capture-v2/settings.json"
[[ "$(df -Pk "$NNDL_ROOT" | awk 'NR==2 {print $4}')" -gt 12582912 ]]
[[ "$(df -Pk /tmp | awk 'NR==2 {print $4}')" -gt 6291456 ]]
scratch=$(mktemp -d "/tmp/praxis-device-$SLURM_JOB_ID.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
nvidia-smi --query-gpu=name,memory.free,driver_version --format=csv
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
if (( ${driver%%.*} < 580 )); then
    # Extract only NVIDIA's compatibility libraries to private job scratch.
    # Offset from the SIF filesystem descriptor in the existing CUDA image.
    image="$NNDL_ROOT/envs/cuda-13.0.2-devel-ubuntu24.04.sif"
    test "$(stat -c%s "$image")" -ge 3941199872
    unsquashfs -no-xattrs -no-progress -processors 2 -offset 49152 -d "$scratch/compat" "$image" usr/local/cuda-13.0/compat
    lib="$scratch/compat/usr/local/cuda-13.0/compat"
    test -e "$lib/libcuda.so.1"
    export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export HF_HOME="$scratch/huggingface" XDG_CACHE_HOME="$scratch/xdg"
export TORCHINDUCTOR_CACHE_DIR="$scratch/inductor" TRITON_CACHE_DIR="$scratch/triton"
export TORCH_EXTENSIONS_DIR="$scratch/extensions" CUDA_CACHE_PATH="$scratch/nv"
export PYTORCH_ALLOC_CONF=expandable_segments:True
if [[ -z ${SLURM_JOB_END_TIME:-} ]]; then
    expect=$(scontrol show job -o "$SLURM_JOB_ID" | sed -n 's/.* EndTime=\([^ ]*\).*/\1/p')
    export SLURM_JOB_END_TIME=$(date -d "${expect:?}" +%s)
fi
[[ "$SLURM_JOB_END_TIME" =~ ^[0-9]+$ ]]
runtime="$NNDL_ROOT/envs/praxis-cu130"
script="${1:?}"
shift
[[ "$script" =~ ^[a-z_0-9]+\.py$ && -s "$script" ]]
"$runtime/bin/python" -B -u "$script" "$NNDL_ROOT" "$@"
