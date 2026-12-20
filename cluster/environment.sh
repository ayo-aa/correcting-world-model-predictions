#!/usr/bin/env bash

export NNDL_SOURCE_DIR="${NNDL_SOURCE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export NNDL_ROOT="${NNDL_ROOT:-$NNDL_SOURCE_DIR/.runtime}"
export UV_CACHE_DIR="$NNDL_ROOT/cache/uv"
export UV_PYTHON_INSTALL_DIR="$NNDL_ROOT/envs/python"
export UV_PYTHON_BIN_DIR="$NNDL_ROOT/envs/bin"
export XDG_CACHE_HOME="$NNDL_ROOT/cache/xdg"
export HF_HOME="$NNDL_ROOT/cache/huggingface"
if [[ -z ${PRAXIS_SIM_CACHE:-} ]]; then
  if [[ -d $NNDL_ROOT/source/assets ]]; then
    export PRAXIS_SIM_CACHE="$NNDL_ROOT/source/assets"
  else
    export PRAXIS_SIM_CACHE="$NNDL_SOURCE_DIR/assets"
  fi
fi
export TMPDIR="$NNDL_ROOT/cache/tmp"
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV CONDA_PREFIX
umask 077
mkdir -p "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$UV_PYTHON_BIN_DIR" \
  "$XDG_CACHE_HOME" "$HF_HOME" "$TMPDIR" "$NNDL_ROOT/runs" "$NNDL_ROOT/logs"

# Slurm also sources this file from older batch scripts before Apptainer starts.
if [[ ${NNDL_IN_PRAXIS_IMAGE:-0} == 0 && ${1:-} == eval && -n ${SLURM_JOB_ID:-} ]]; then
    if [[ -z ${SLURM_JOB_END_TIME:-} ]]; then
        job_end=$(scontrol show job -o "$SLURM_JOB_ID" | sed -n 's/.* EndTime=\([^ ]*\).*/\1/p')
        : "${job_end:?Slurm did not report a job end time.}"
        SLURM_JOB_END_TIME=$(date -d "$job_end" +%s)
    fi
    export APPTAINERENV_SLURM_JOB_END_TIME="$SLURM_JOB_END_TIME"
fi
