#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/environment.sh"
: "${SLURM_JOB_ID:?Run setup_sim.sbatch on a compute node.}"
cd "$NNDL_SOURCE_DIR"
NNDL_UV="$NNDL_ROOT/envs/bin/uv"
if [[ ! -x "$NNDL_UV" ]]; then
  NNDL_INSTALLER="$TMPDIR/uv-install-$SLURM_JOB_ID.sh"
  trap 'rm -f "$NNDL_INSTALLER"' EXIT
  curl --proto '=https' --tlsv1.2 -LsSf \
    https://astral.sh/uv/0.13.13/install.sh -o "$NNDL_INSTALLER"
  UV_UNMANAGED_INSTALL="$NNDL_ROOT/envs/bin" sh "$NNDL_INSTALLER"
fi
"$NNDL_UV" --version
"$NNDL_UV" python install 3.12.14
if [[ ! -x "$NNDL_ROOT/envs/sim/bin/python" ]]; then
  "$NNDL_UV" venv --python 3.12.14 "$NNDL_ROOT/envs/sim"
fi
"$NNDL_UV" pip install --python "$NNDL_ROOT/envs/sim/bin/python" -r requirements-sim.txt
"$NNDL_UV" pip check --python "$NNDL_ROOT/envs/sim/bin/python"
"$NNDL_ROOT/envs/sim/bin/python" -B - <<'PY'
import importlib.metadata as metadata
import os
import platform
from pathlib import Path
from praxis_sim.assets import assets_ready

assert assets_ready(), "The pinned robot assets must pass their checksum checks."
compile(Path("scripts/simulator_smoke.py").read_text(), "simulator_smoke.py", "exec")
print("Python:", platform.python_version())
print("Platform:", platform.platform())
for package in ("praxis-sim", "mujoco", "numpy", "gymnasium", "pillow"):
    print(package + ":", metadata.version(package))
print("Verified robot assets:", os.environ["PRAXIS_SIM_CACHE"])
PY
df -h "$NNDL_ROOT"
