"""Exercise the exact queued entry modes with a local container stand-in."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest


CLUSTER = Path(__file__).resolve().parents[1] / "cluster"


@pytest.mark.parametrize(("job", "name", "args"), [
    ("14322742", "nndl-praxis-pair", ["record"]),
    ("14325324", "nndl-praxis-short-auto", ["record"]),
    ("14368088", "nndl-praxis-runway", ["eval", "hard", "droid"]),
])
def test_pending_jobs_dispatch_to_shared_capture(tmp_path, job, name, args):
    root = tmp_path / "project"
    release = root / "releases" / "option-b-20261214-r2"
    (release / "cluster").mkdir(parents=True)
    for file in ["setup_praxis.sbatch", "environment.sh"]:
        shutil.copyfile(CLUSTER / file, release / "cluster" / file)
    target = tmp_path / "recordings"
    target.mkdir()
    (root / "runs").mkdir()
    (root / "runs" / "option-b-capture-v2").symlink_to(target, target_is_directory=True)
    for exe, script in {
        "ldconfig": "exit 0",
        "apptainer": 'echo "$APPTAINERENV_NNDL_CAPTURE_DIR"; printf "%s\\n" "$@"',
    }.items():
        path = tmp_path / exe
        path.write_text("#!/bin/sh\n" + script + "\n")
        path.chmod(0o700)
    env = dict(os.environ, NNDL_ROOT=str(root), NNDL_IN_PRAXIS_IMAGE="0",
               SLURM_JOB_ID=job, SLURM_JOB_NAME=name, SLURM_JOB_END_TIME="2000000000",
               PATH=f"{tmp_path}:{os.environ['PATH']}")
    script = 'set -euo pipefail; source "$ROUTES"; echo unchanged'
    env["ROUTES"] = str(CLUSTER / "praxis_capture_routes.sh")

    def run(**overrides):
        return subprocess.check_output(["bash", "-c", script, "test", *args],
                                       env=env | overrides, text=True).splitlines()

    observed = run()
    assert observed[-2:] == [str(release / "cluster/setup_praxis.sbatch"), "capture"]
    assert str(target) in observed and f"{target}:{target}" in observed
    assert run(SLURM_JOB_ID="987654") == ["unchanged"]
    assert run(SLURM_JOB_NAME="unrelated") == ["unchanged"]
    assert run(NNDL_IN_PRAXIS_IMAGE="1") == ["unchanged"]
