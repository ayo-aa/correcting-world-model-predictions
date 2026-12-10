#!/usr/bin/env bash
# Run inside an existing Insomnia GPU allocation, or submit with confirmed
# partition, GPU resource, account, memory and time flags for that allocation.
set -euo pipefail
: "${SLURM_JOB_ID:?Run this wrapper inside an allocated Insomnia GPU job.}"
stage="${1:?Choose capture, check, collect, replay-record, train, pilot, or study.}"
shift
case "$stage" in capture|check|collect|replay-record|train|pilot|study) ;; *) echo "Choose capture, check, collect, replay-record, train, pilot, or study." >&2; exit 2 ;; esac
export NNDL_ROOT="${NNDL_ROOT:-/insomnia001/depts/edu/users/aa5886/nndl-world-models}"
source_dir="${NNDL_SOURCE:-$NNDL_ROOT/source}"
source "$source_dir/cluster/environment.sh"
: "${PRAXIS_SIM_CACHE:?The project environment must set the verified simulator asset cache.}"
image="$NNDL_ROOT/envs/cuda-13.0.2-devel-ubuntu24.04.sif"
runtime="$NNDL_ROOT/envs/praxis-cu130"

if [[ ${NNDL_IN_PRAXIS_IMAGE:-0} != 1 ]]; then
    if [[ -z ${SLURM_JOB_END_TIME:-} ]]; then
        job_end=$(scontrol show job -o "$SLURM_JOB_ID" | sed -n 's/.* EndTime=\([^ ]*\).*/\1/p')
        export SLURM_JOB_END_TIME
        SLURM_JOB_END_TIME=$(date -d "$job_end" +%s)
    fi
    command -v apptainer >/dev/null || module load apptainer
    [[ -f $image ]] || { echo "Run the existing Praxis environment setup first." >&2; exit 1; }
    args=(--cleanenv --nv --bind "$NNDL_ROOT:$NNDL_ROOT" --pwd "$source_dir"
          --env "NNDL_ROOT=$NNDL_ROOT,NNDL_SOURCE=$source_dir,NNDL_IN_PRAXIS_IMAGE=1,SLURM_JOB_ID=$SLURM_JOB_ID,SLURM_JOB_END_TIME=$SLURM_JOB_END_TIME,SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-8}")
    if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then
        export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
    fi
    if [[ -d /usr/share/glvnd/egl_vendor.d ]]; then
        args+=(--bind /usr/share/glvnd/egl_vendor.d:/usr/share/glvnd/egl_vendor.d:ro)
    fi
    for name in libEGL.so.1 libGL.so.1 libGLdispatch.so.0 libGLX.so.0 libEGL_nvidia.so.0; do
        lib=$(ldconfig -p | awk -v wanted="$name" '$1 == wanted && !p {p=$NF} END {print p}')
        if [[ -n $lib ]]; then args+=(--bind "$lib:/.singularity.d/libs/$name:ro"); fi
    done
    exec apptainer exec "${args[@]}" "$image" bash "$source_dir/cluster/run_research_gpu.sbatch" "$stage" "$@"
fi

export CUDA_HOME=/usr/local/cuda
export PATH="$runtime/bin:$CUDA_HOME/bin:$PATH"
export PRAXIS_CACHE_DIR="$NNDL_ROOT/cache/praxis-cu130"
export TORCHINDUCTOR_CACHE_DIR="$PRAXIS_CACHE_DIR/inductor"
export TRITON_CACHE_DIR="$PRAXIS_CACHE_DIR/triton"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export PYTHONPATH="$source_dir/vendor/praxis-1-oss:$source_dir"
export PRAXIS_LOAD_WORKERS=1
# Match the gradient-capable kernels in collection and differentiable replay.
export PRAXIS_ENCODER_ATTENTION_BACKEND=triton
export PRAXIS_DECODER_ATTENTION_BACKEND=triton
driver=$(awk '/Kernel Module/ {for (i=1;i<=NF;i++) if ($i ~ /^[0-9]+\.[0-9]+/) {print $i; exit}}' /proc/driver/nvidia/version)
[[ -n $driver ]] || { echo "NVIDIA driver version is unavailable." >&2; exit 1; }
if (( ${driver%%.*} < 580 )); then
    [[ -e $CUDA_HOME/compat/libcuda.so.1 ]] || { echo "CUDA compatibility library is missing." >&2; exit 1; }
    export LD_LIBRARY_PATH="$CUDA_HOME/compat:${LD_LIBRARY_PATH:-}"
fi
cd "$source_dir"
if [[ $stage == study ]]; then
    exec "$runtime/bin/python" -u scripts/run_study.py "$@"
fi
if [[ $stage == pilot ]]; then
    exec "$runtime/bin/python" -u scripts/run_native_pilot.py "$@"
fi
if [[ $stage == collect ]]; then
    exec "$runtime/bin/python" -u scripts/collect_transfer_record.py "$@"
fi
if [[ $stage == replay-record ]]; then
    exec "$runtime/bin/python" -u scripts/replay_transfer_record.py "$@"
fi
if [[ $stage == train ]]; then
    exec "$runtime/bin/python" -u scripts/run_transfer_experiment.py "$@"
fi
exec "$runtime/bin/python" -u scripts/check_native_correction.py "$stage" "$@"
