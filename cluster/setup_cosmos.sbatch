#!/usr/bin/env bash
#SBATCH --job-name=nndl-cosmos-setup
#SBATCH --account=edu
#SBATCH --qos=free
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
set -euo pipefail
export NNDL_ROOT="${NNDL_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export COSMOS_ROOT="${COSMOS_ROOT:-$NNDL_ROOT/cosmos}"
export COSMOS_SOURCE="${COSMOS_SOURCE:-$COSMOS_ROOT/source}"
source "$COSMOS_SOURCE/cluster/cosmos_environment.sh"
image="$NNDL_ROOT/envs/cuda-13.0.2-devel-ubuntu24.04.sif"
if [[ ${NNDL_IN_COSMOS_IMAGE:-0} != 1 ]]; then
    command -v apptainer >/dev/null || module load apptainer
    [[ -s $image ]] || { echo 'The verified CUDA container is missing.' >&2; exit 1; }
    exec apptainer exec --cleanenv --bind "$NNDL_ROOT:$NNDL_ROOT" --pwd "$COSMOS_VENDOR" \
        --env "NNDL_ROOT=$NNDL_ROOT,COSMOS_ROOT=$COSMOS_ROOT,COSMOS_SOURCE=$COSMOS_SOURCE,NNDL_IN_COSMOS_IMAGE=1" \
        "$image" bash "$COSMOS_SOURCE/cluster/setup_cosmos.sbatch"
fi
uv="$NNDL_ROOT/envs/bin/uv"
[[ -x $uv ]] || { echo 'The project uv binary is missing.' >&2; exit 1; }
export PATH="$COSMOS_RUNTIME/bin:/usr/local/cuda/bin:$PATH"
export CUDA_HOME=/usr/local/cuda
cd "$COSMOS_VENDOR"
build_tools="$COSMOS_ROOT/build-tools"
if [[ ! -x $build_tools/bin/python ]]; then
    "$uv" venv --python 3.10 "$build_tools"
fi
"$uv" pip install --python "$build_tools/bin/python" 'cmake==3.31.6'
# Expose the native executable to isolated Python package builds.
export PATH="$build_tools/lib/python3.10/site-packages/cmake/data/bin:$PATH"
cmake --version
"$uv" sync --frozen --no-dev --extra cu128 --group libero --python 3.10
"$COSMOS_RUNTIME/bin/python" "$COSMOS_SOURCE/scripts/stage_cosmos_assets.py" --root "$COSMOS_ROOT"
MUJOCO_GL=disable "$COSMOS_RUNTIME/bin/python" - <<'PY'
import importlib.util, json, os
from pathlib import Path
root = Path(os.environ['COSMOS_ROOT'])
package = Path(importlib.util.find_spec('libero').origin).parent / 'libero'
assets = root / 'models/libero-assets'
required = ['articulated_objects', 'stable_scanned_objects', 'turbosquid_objects', 'stable_hope_objects', 'scenes']
if not all((assets / name).is_dir() for name in required):
    nested = assets / 'assets'
    if all((nested / name).is_dir() for name in required):
        assets = nested
    else:
        raise RuntimeError('The LIBERO asset snapshot is incomplete.')
link = package / 'assets'
if link.is_symlink():
    if link.resolve() != assets.resolve():
        raise RuntimeError('Existing LIBERO assets resolve to a different directory.')
elif link.exists():
    if not link.is_dir():
        raise RuntimeError('The LIBERO assets path is not a directory.')
else:
    link.symlink_to(assets, target_is_directory=True)
config = Path(os.environ['LIBERO_CONFIG_PATH']) / 'config.yaml'
paths = {'benchmark_root': str(package), 'bddl_files': str(package/'bddl_files'),
         'init_states': str(package/'init_files'), 'datasets': str(root/'datasets'), 'assets': str(assets)}
import yaml
config.write_text(yaml.safe_dump(paths))
import torch, mujoco
from libero.libero import benchmark
print('CPU dependencies:', torch.__version__, torch.version.cuda, mujoco.__version__)
for suite, text in [('libero_object','pick up the alphabet soup and place it in the basket'),
                    ('libero_goal','push the plate to the front of the stove'),
                    ('libero_goal','open the middle drawer of the cabinet')]:
    b = benchmark.get_benchmark_dict()[suite]()
    matches = [i for i in range(b.n_tasks) if b.get_task(i).language == text]
    if len(matches) != 1:
        raise RuntimeError(f'Expected one task: {text}; found {matches}')
    states = b.get_task_init_states(matches[0])
    if len(states) < 50:
        raise RuntimeError(f'Expected 50 initial states for {text}')
    print('Verified task:', suite, matches[0], text, tuple(states.shape))
(root/'environment-ready.json').write_text(json.dumps({'torch':torch.__version__, 'cuda':torch.version.cuda,
    'mujoco':mujoco.__version__, 'assets':str(assets), 'libero_config':str(config)},indent=2)+'\n')
PY
echo 'Cosmos CPU staging completed. Native inference and gradients await a GPU.'
