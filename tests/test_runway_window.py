"""Exercise backfill and resume with the real Runway loop and a stub policy."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts.run_runway_window import run_window


ROOT = Path(__file__).resolve().parents[1]


def test_paused_suite_resumes_exactly_once(tmp_path, monkeypatch):
    suite = SimpleNamespace(name="hard", tasks=("test",), sampler_seeds=(2,),
                            units=lambda seed: [("test", 0), ("test", 1)])
    cfg = SimpleNamespace(output=SimpleNamespace(video=False), session=SimpleNamespace(),
                          task=SimpleNamespace(), env_config=lambda: None)
    policy = SimpleNamespace(name="scripted", close=Mock())
    env = SimpleNamespace(reset=Mock(), prompt="test", close=Mock())
    episode = Mock(return_value=SimpleNamespace(
        success=True, metrics={}, success_tick=21, ticks=21, calls=1,
        bad_view_ticks=0, mean_call_s=1, wall_s=100))
    modules = {
        "praxis": Mock(), "praxis.sim": Mock(),
        "praxis.sim.config": SimpleNamespace(load_config=lambda *args: cfg),
        "praxis.sim.env": SimpleNamespace(SimEnv=lambda cfg: env),
        "praxis.sim.eval_suites": SimpleNamespace(SUITES={"hard": suite},
                                                  sub_dir=lambda i: f"suite{i}"),
        "praxis.sim.loop": SimpleNamespace(make_policy=lambda *args: policy,
                                          ModelPolicy=type("ModelPolicy", (), {}),
                                          run_episode=episode, select_egl_device=None),
        "praxis.sim.scene": SimpleNamespace(CONTROL_HZ=15),
        "praxis.sim.video": SimpleNamespace(VideoWriter=None),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(sys, "path", list(sys.path))
    path = ROOT / "vendor/praxis-1-oss/scripts/run_sim_eval.py"
    spec = importlib.util.spec_from_file_location("run_sim_eval", path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    monkeypatch.setattr(sys, "argv", [str(path), "--suite", "hard", "--policy",
                                     "scripted", "--out", str(tmp_path), "--no-video"])
    assert not run_window(runner, 300, clock=iter([0, 100, 101]).__next__)
    assert runner.run_episode is episode
    assert (tmp_path / "suite2/test/episode_000.json").exists()
    assert not (tmp_path / "suite2/test/episode_001.json").exists()
    summary = tmp_path / "summary.json"
    assert not summary.exists()
    assert run_window(runner, 900, clock=iter([0, 100]).__next__)
    assert [c.args[2] for c in episode.call_args_list] == [0, 1]
    assert json.loads(summary.read_text())["all"]["episodes"] == 2


def test_insufficient_startup_and_real_errors_are_visible():
    original = Mock(side_effect=ValueError("episode failed"))
    runner = SimpleNamespace(run_episode=original)
    runner.main = lambda: runner.run_episode()
    with pytest.raises(RuntimeError, match="first episode"):
        run_window(runner, 90, clock=lambda: 0)
    original.assert_not_called()
    with pytest.raises(ValueError, match="episode failed"):
        run_window(runner, 900, clock=lambda: 0)
    assert runner.run_episode is original


@pytest.mark.parametrize("inherited", [False, True])
def test_batch_passes_deadline_into_apptainer(tmp_path, inherited):
    env = dict(os.environ, NNDL_ROOT=str(tmp_path), SLURM_JOB_ID="123",
               NNDL_IN_PRAXIS_IMAGE="0", PATH=f"{tmp_path}:{os.environ['PATH']}")
    env.pop("SLURM_JOB_END_TIME", None)
    if inherited:
        env["SLURM_JOB_END_TIME"] = "1796850123"
    for name, cmd in {"scontrol": "echo 'JobId=123 EndTime=2026-12-09T23:00:00'",
                      "date": "echo 1796850000"}.items():
        path = tmp_path / name
        path.write_text("#!/bin/sh\n" + cmd + "\n")
        path.chmod(0o700)
    command = 'source "$0" && printf "%s" "$APPTAINERENV_SLURM_JOB_END_TIME"'
    result = subprocess.run(
        ["bash", "-euc", command, str(ROOT / "cluster/environment.sh"), "eval", "hard"],
        env=env, check=True, capture_output=True, text=True)
    assert result.stdout == ("1796850123" if inherited else "1796850000")
