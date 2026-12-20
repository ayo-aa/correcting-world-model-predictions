#!/usr/bin/env bash
# Keep the Cosmos runtime and outputs independent of the Praxis allocations.
export NNDL_ROOT="${NNDL_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export COSMOS_ROOT="${COSMOS_ROOT:-$NNDL_ROOT/cosmos}"
export COSMOS_SOURCE="${COSMOS_SOURCE:-$COSMOS_ROOT/source}"
export COSMOS_VENDOR="$COSMOS_ROOT/vendor/cosmos-policy"
export COSMOS_RUNTIME="$NNDL_ROOT/envs/cosmos-cu128"
export COSMOS_TOKENIZER_PATH="$COSMOS_ROOT/models/tokenizer/tokenizer/tokenizer.pth"
export HF_HOME="$NNDL_ROOT/cache/huggingface"
export UV_CACHE_DIR="$COSMOS_ROOT/cache/uv"
export UV_PYTHON_INSTALL_DIR="$NNDL_ROOT/envs/python"
export UV_PROJECT_ENVIRONMENT="$COSMOS_RUNTIME"
export XDG_CACHE_HOME="$COSMOS_ROOT/cache/xdg"
export TMPDIR="$COSMOS_ROOT/cache/tmp"
export LIBERO_CONFIG_PATH="$COSMOS_ROOT/config/libero"
export WANDB_MODE=disabled COSMOS_SMOKE=0 COSMOS_INTERNAL=0
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
unset PYTHONHOME VIRTUAL_ENV CONDA_PREFIX
export PYTHONPATH="$COSMOS_SOURCE:$COSMOS_VENDOR"
umask 077
mkdir -p "$UV_CACHE_DIR" "$XDG_CACHE_HOME" "$TMPDIR" "$LIBERO_CONFIG_PATH" "$COSMOS_ROOT/logs" "$COSMOS_ROOT/runs"
