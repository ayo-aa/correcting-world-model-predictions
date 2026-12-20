#!/usr/bin/env bash
#SBATCH --job-name=nndl-praxis-data
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00

set -euo pipefail
export NNDL_ROOT="${NNDL_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$NNDL_ROOT/source/cluster/environment.sh"
hub_env="$NNDL_ROOT/envs/hub"
if [[ ! -x "$hub_env/bin/hf" ]]; then
    "$NNDL_ROOT/envs/bin/uv" venv --python "$NNDL_ROOT/envs/bin/python3.12" "$hub_env"
    "$NNDL_ROOT/envs/bin/uv" pip install --python "$hub_env/bin/python" 'huggingface_hub>=1,<2'
fi
if [[ "${1:-weights}" == tools ]]; then
    echo "Hugging Face CLI ready: $hub_env/bin/hf"
    exit 0
fi
mode="${1:-weights}"
case "$mode" in weights|public) ;; *) echo "Usage: tools | public | weights" >&2; exit 2 ;; esac
cd "$NNDL_ROOT"
"$hub_env/bin/python" - "$mode" <<'PY'
from pathlib import Path
import sys
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

api = HfApi()
base = Path('models')
base.mkdir(exist_ok=True)
policy = 'runwayml/praxis-1-droid'
sources = [('Qwen/Qwen3.5-2B', None, 'Qwen3.5-2B', None),
           ('Wan-AI/Wan2.2-TI2V-5B', None, 'wan', 'Wan2.2_VAE.pth')]
if sys.argv[1] == 'weights':
    revision = api.model_info(policy).sha
    hf_hub_download(policy, 'SHA256SUMS', revision=revision, local_dir=base / 'praxis-1-droid')
    sources.insert(0, (policy, revision, 'praxis-1-droid', None))
for repo, revision, subdir, filename in sources:
    revision = revision or api.model_info(repo).sha
    print(f'Fetching {repo} at {revision}', flush=True)
    if filename:
        hf_hub_download(repo, filename, revision=revision, local_dir=base / subdir)
    else:
        snapshot_download(repo, revision=revision, local_dir=base / subdir, max_workers=3)
    (base / subdir / 'revision.txt').write_text(f'{repo} {revision}\n')
PY
if [[ $mode == weights ]]; then
    cd "$NNDL_ROOT/models/praxis-1-droid"
    sha256sum -c SHA256SUMS
fi
