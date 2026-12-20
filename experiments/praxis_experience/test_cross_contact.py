"""Headless replication for each geometry and a deliberate corrupted recording."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from cross_contact import design, replay_all, split
from contact_sweep import GRID, H, SAMPLES
from cpu_factorial import record
from test_cpu_factorial import Frames, Views


def test_contact_plan(tmp_path):
    assert design(tmp_path) == design(tmp_path)
    (tmp_path/"protocol.json").write_text("{}")
    with pytest.raises(ValueError, match="design"):
        design(tmp_path)


@pytest.mark.parametrize("task", split.task_order())
def test_new_object_sweep(task):
    from praxis_sim.config import from_dict, SimConfig
    from praxis_sim.env import SimEnv
    from praxis_sim.scripted import ScriptedPick
    from praxis_sim.pose import wire_to_arrays
    root = Path(os.environ.get("PRAXIS_EXPERIENCE_INPUT", "."))
    settings = root/"settings.json"
    if not settings.is_file() or not os.environ.get("PRAXIS_SIM_CACHE"):
        pytest.skip("Needs the recorded settings and simulator assets")
    cfg = from_dict(SimConfig, json.loads(settings.read_text())["config"])
    cfg.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    cfg.task.name = task
    scene = cfg.env_config()
    scene.render = False
    seed = split.SEEDS[0]
    with SimEnv(scene) as env:
        env.cameras = Views()
        obs = env.reset(seed)
        policy = ScriptedPick()
        policy.reset(env)
        prefix = []
        for _ in range(3):
            u = np.column_stack(wire_to_arrays(policy.step(obs)))
            for row in u:
                obs = env.step(row[:12], float(row[12]))
            prefix.extend(u)
        start = split.state(env)
        u = np.column_stack(wire_to_arrays(policy.step(obs)))
        cmds = np.stack([u]*5)
        cmds[1:4, :, 0] += np.array([[.001], [-.002], [.003]])
        f = Frames()
        data = record(env, seed, prefix, start, cmds, f, f,
                      lambda rows: np.stack([o.exterior for o in rows]))
        data.update(cells=split.CELLS, commands=cmds, prefix=np.stack(prefix), initial=start,
                    objects=split.names_for(env))
    with SimEnv(scene) as cpu:
        if task == "press_button":
            with pytest.raises(AssertionError):
                replay_all(cpu, seed, dict(data, button_depth=data["button_depth"]+1.e-5))
        out = replay_all(cpu, seed, data)
    assert out["hand"].shape == (4, len(GRID), len(SAMPLES), 4)
    assert out["contacts"].shape == (4, len(GRID), H+1, len(data["objects"]))
    assert out["flags"].shape == (4, len(GRID), 3)
