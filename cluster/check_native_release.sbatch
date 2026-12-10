#!/usr/bin/env bash
# Validate the installed release and assets on a CPU compute node.
set -euo pipefail
: "${SLURM_JOB_ID:?Submit this check to a compute node.}"
: "${NNDL_RELEASE_SHA:?Supply the audited release manifest SHA256.}"
export NNDL_ROOT="${NNDL_ROOT:-/insomnia001/depts/edu/users/aa5886/nndl-world-models}"
release="${NNDL_SOURCE:-$NNDL_ROOT/releases/native-study-20261209}"
command -v apptainer >/dev/null || module load apptainer
exec apptainer exec --cleanenv --bind "$NNDL_ROOT:$NNDL_ROOT" --pwd "$release" \
    --env "NNDL_ROOT=$NNDL_ROOT,NNDL_SOURCE=$release,NNDL_RELEASE_SHA=$NNDL_RELEASE_SHA,SLURM_JOB_ID=$SLURM_JOB_ID" \
    "$NNDL_ROOT/envs/cuda-13.0.2-devel-ubuntu24.04.sif" bash -s <<'CONTAINER'
set -euo pipefail
source "$NNDL_SOURCE/cluster/environment.sh"
export PYTHONPATH="$NNDL_SOURCE/vendor/praxis-1-oss:$NNDL_SOURCE:$NNDL_ROOT/models/cotracker3/source"
export MUJOCO_GL=disable
"$NNDL_ROOT/envs/praxis-cu130/bin/python" -u - <<'PY'
import os
import json
import hashlib
import tempfile
from pathlib import Path
import torch
from nndl_research.correction.native import verify_native_sources
from nndl_research.environments import TransferEnv
from nndl_research.tracking import load_frozen_cotracker
from nndl_research.study import source_plan, target_starts
from nndl_research.study_native import NativeStudyEngine
from nndl_research.evaluation import run_paired_evaluation
from nndl_research.publication_media import render_pair_media
from praxis_sim.assets import ensure_assets
source = Path(os.environ["NNDL_SOURCE"]).resolve()
manifest = source / "release-files.json"
manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
assert manifest_sha == os.environ["NNDL_RELEASE_SHA"], "Release manifest differs from the audited snapshot"
for relative, expected in json.loads(manifest.read_text()).items():
    target = (source / relative).resolve()
    assert target.is_relative_to(source), relative
    assert hashlib.sha256(target.read_bytes()).hexdigest() == expected, relative
verify_native_sources()
print("Assets:", ensure_assets(cache_dir=os.environ["PRAXIS_SIM_CACHE"], download=False), flush=True)
for task in ("lift", "push", "drawer"):
    env = TransferEnv(task, 0, render=False, scene_scheme="legacy" if task == "drawer" else "source-v1")
    env.close()
    print("Scene initialized:", task, flush=True)
configuration = json.loads((Path(os.environ["NNDL_SOURCE"]) / "configs/study.json").read_text())
assert configuration["study_mode"] == "autonomous_initial", "Expected the authorized autonomous initial study"
assert configuration["wait_for_evidence"] is False, "GPU allocations must finish without waiting for human review files"
print("Autonomous study configuration verified", flush=True)
for regime in ("L", "P", "LP"):
    plan = source_plan(configuration, regime, 0)
    print("Study allocation:", regime, plan["train_attempts"], plan["validation_starts"], flush=True)
print("Held-out starts per fit:", len(target_starts(configuration)), flush=True)
root = os.environ["NNDL_ROOT"]
tracker = load_frozen_cotracker(root + "/models/cotracker3/source", root + "/models/cotracker3/scaled_offline.pth")
print("Tracker verified:", tracker.identity, flush=True)
receipts = Path(root) / "control/study-preflights"
receipts.mkdir(parents=True, exist_ok=True)
receipt = dict(status="passed", job_id=os.environ["SLURM_JOB_ID"], release=str(source),
               manifest_sha256=manifest_sha, torch_version=str(torch.__version__),
               tracker_identity=tracker.identity)
with tempfile.NamedTemporaryFile(dir=receipts, mode="w", delete=False) as stream:
    temporary = Path(stream.name)
    json.dump(receipt, stream, indent=2)
    stream.flush()
    os.fsync(stream.fileno())
os.replace(temporary, receipts / ("job-" + os.environ["SLURM_JOB_ID"] + ".json"))
fd = os.open(receipts, os.O_RDONLY)
os.fsync(fd)
os.close(fd)
print("NNDL release CPU preflight passed; PyTorch", torch.__version__, flush=True)
PY
CONTAINER
