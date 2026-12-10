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
