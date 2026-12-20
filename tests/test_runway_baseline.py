"""Exercise the Praxis benchmark checks without a GPU."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

PROJECT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_runway_suite", PROJECT / "scripts/check_runway_suite.py")
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)


def test_verify_resume_and_coverage(tmp_path):
    suite = SimpleNamespace(name="hard", sampler_seeds=(0, 1), episodes=2,
                            units=lambda seed: [("peg", 0)])
    out = tmp_path / "hard"
    out.mkdir()
    for model in ("praxis-1-droid", "wan", "Qwen3.5-2B"):
        revision = tmp_path / "models" / model / "revision.txt"
        revision.parent.mkdir(parents=True)
        revision.write_text("abc")
    for name in ("configs/sim_droid.yaml", "scripts/run_sim_eval.py",
                 "packages/praxis-sim/src/praxis_sim/eval_suites.py"):
        path = tmp_path / "source/vendor/praxis-1-oss" / name
        path.parent.mkdir(parents=True)
        path.write_text("pinned")

    def verify(resume=False):
        checker.verify(suite, lambda i: f"suite{i}", out, tmp_path, resume)

    verify(True)
    for i in (0, 1):
        record = dict(task="peg", seed=0, sampler_seed=i, suite="hard", policy="model",
                      checkpoint=str(tmp_path / "models/praxis-1-droid"), success=bool(i),
                      calls=2, bad_view_ticks=0)
        path = out / f"suite{i}/peg/episode_000.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(record))
        verify(True)
        if not i:
            with pytest.raises(ValueError, match="Incomplete"):
                verify()
    (out / "summary.json").write_text(json.dumps({"all": {"episodes": 2, "successes": 1}}))
    verify()
    for bad in (dict(bad_view_ticks=1), dict(policy="scripted"), dict(seed=1), dict(suite="droid")):
        path.write_text(json.dumps(record | bad))
        with pytest.raises(ValueError, match="invalid episode"):
            verify(True)
    path.write_text(json.dumps(record))
    revision.write_text("different")
    with pytest.raises(ValueError, match="changed"):
        verify(True)


def test_batch_environment_and_isolated_graphics(tmp_path):
    cluster = tmp_path / "source/cluster"
    cluster.mkdir(parents=True)
    (cluster / "environment.sh").write_text('export TMPDIR="$NNDL_ROOT"\n')
    for name, content in {
        "apptainer": 'printf "%s\\n" "$@"',
        "ldconfig": "echo 'libEGL.so.1 => /host/libEGL.so.1'",
    }.items():
        path = tmp_path / name
        path.write_text("#!/bin/sh\n" + content + "\n")
        path.chmod(0o700)
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", SLURM_JOB_ID="123",
               NNDL_ROOT=str(tmp_path), NNDL_IN_PRAXIS_IMAGE="0")
    cmd = ["bash", str(PROJECT / "cluster/setup_praxis.sbatch"), "eval"]
    result = subprocess.run(cmd + ["hard", "droid"], env=env, check=True, capture_output=True, text=True)
    args = result.stdout.splitlines()
    assert "/host/libEGL.so.1:/opt/praxis-host-libs/libEGL.so.1:ro" in args
    assert "/.singularity.d/libs" not in result.stdout
    assert args[-3:] == ["eval", "hard", "droid"]
    assert subprocess.run(cmd + ["unknown"], env=env, capture_output=True).returncode == 2
