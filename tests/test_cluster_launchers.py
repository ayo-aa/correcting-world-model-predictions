"""Check that container startup preserves the scheduler's absolute deadline."""
import os
from pathlib import Path
import subprocess

import pytest


def test_release_uses_shared_cluster_assets(tmp_path):
    root = tmp_path / "project"
    assets = root / "source/assets"
    assets.mkdir(parents=True)
    release = root / "releases/audited-source"
    release.mkdir(parents=True)
    config = Path(__file__).resolve().parents[1] / "cluster/environment.sh"
    env = dict(os.environ, NNDL_ROOT=str(root), NNDL_SOURCE_DIR=str(release))
    env.pop("PRAXIS_SIM_CACHE", None)
    result = subprocess.run(["bash", "-c", 'source "$1"; printf "%s" "$PRAXIS_SIM_CACHE"',
                             "asset-test", str(config)], env=env, check=True, capture_output=True, text=True)
    assert result.stdout == str(assets)


@pytest.mark.parametrize("inherited", [False, True])
@pytest.mark.parametrize("stage", ["pilot", "study"])
def test_container_receives_absolute_slurm_end_time(tmp_path, inherited, stage):
    root = tmp_path / "project"
    source = root / "source"
    (source / "cluster").mkdir(parents=True)
    (root / "envs").mkdir()
    (root / "envs/cuda-13.0.2-devel-ubuntu24.04.sif").touch()
    (source / "cluster/environment.sh").write_text('export PRAXIS_SIM_CACHE="$NNDL_ROOT/assets"\n')
    bindir = tmp_path / "bin"
    bindir.mkdir()
    output = tmp_path / "arguments"
    scripts = {
        "scontrol": "printf 'JobId=123 EndTime=2026-12-09T23:00:00\\n'\n",
        "date": "printf '1796850000\\n'\n",
        "ldconfig": "exit 0\n",
        "apptainer": 'printf "%s\\n" "$@" > "$TEST_ARGUMENTS"\n',
    }
    for name, body in scripts.items():
        path = bindir / name
        path.write_text("#!/bin/sh\n" + body)
        path.chmod(0o700)
    env = dict(os.environ, NNDL_ROOT=str(root), NNDL_SOURCE=str(source), SLURM_JOB_ID="123",
               PATH=str(bindir) + os.pathsep + os.environ["PATH"], TEST_ARGUMENTS=str(output))
    env.pop("NNDL_IN_PRAXIS_IMAGE", None)
    if inherited:
        env["SLURM_JOB_END_TIME"] = "1796850123"
    else:
        env.pop("SLURM_JOB_END_TIME", None)
    wrapper = Path(__file__).resolve().parents[1] / "cluster/run_research_gpu.sbatch"
    subprocess.run(["bash", str(wrapper), stage, "--run-dir", "/unused"], env=env, check=True)
    expected = "1796850123" if inherited else "1796850000"
    assert "SLURM_JOB_END_TIME=" + expected in output.read_text()


@pytest.mark.parametrize("job", ["14280696", "14285306", "14333782"])
def test_preserved_allocations_launch_same_complete_worker(tmp_path, job):
    import shutil
    root = tmp_path / "project"
    source = root / "release"
    cluster = source / "cluster"
    cluster.mkdir(parents=True)
    original = Path(__file__).resolve().parents[1] / "cluster/launch_native_allocation.sh"
    launcher = cluster / original.name
    shutil.copyfile(original, launcher)
    output = tmp_path / "arguments"
    (cluster / "run_research_gpu.sbatch").write_text('printf "%s\\n" "$@" > "$TEST_ARGUMENTS"\n')
    bindir = tmp_path / "bin"
    bindir.mkdir()
    scripts = {
        "scontrol": "printf 'EndTime=2026-12-09T23:00:00\\n'\n",
        "nvidia-smi": "printf 'verified test device\\n'\n",
        "date": 'if [ "$1" = "-d" ]; then printf "2000\\n"; else printf "1000\\n"; fi\n',
    }
    for name, body in scripts.items():
        p = bindir / name
        p.write_text("#!/bin/sh\n" + body)
        p.chmod(0o700)
    env = dict(os.environ, SLURM_JOB_ID=job, NNDL_ROOT=str(root), TEST_ARGUMENTS=str(output),
               PATH=str(bindir) + os.pathsep + os.environ["PATH"])
    subprocess.run(["bash", str(launcher)], env=env, check=True, capture_output=True)
    args = output.read_text().splitlines()
    assert args[0] == "study"
    assert args[args.index("--run-dir") + 1] == str(root / "runs/native-autonomous-20261209")
    assert args[args.index("--config") + 1] == str(source / "configs/study.json")
    assert args[args.index("--wall-seconds") + 1] == "1000"
    assert "--updates" not in args and "--seed" not in args
