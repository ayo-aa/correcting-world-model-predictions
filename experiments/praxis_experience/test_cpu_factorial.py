"""Check branch resets, aligned measurements, and history isolation on real physics."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from cpu_factorial import FRAMES, READS, freeze, record, split


def test_expected_alignment_and_protocol(tmp_path):
    assert READS[::2] == FRAMES
    assert READS[1::2] == tuple(x+1 for x in FRAMES)
    assert len(set(READS)) == len(READS)
    assert freeze(tmp_path) == freeze(tmp_path)
    (tmp_path/"protocol.json").write_text("{}")
    with pytest.raises(ValueError):
        freeze(tmp_path)


class Views:
    def __init__(self):
        self.renderer = "test"

    def render(self, data, overview=False):
        return {"exterior": data.qpos.copy(), "wrist": data.qvel.copy()}

    def close(self):
        pass


class Frames:
    bad_ticks = 0

    def __init__(self):
        self.ticks = []

    def __call__(self, obs):
        assert obs.exterior is not None and obs.wrist is not None

    def push(self, obs):
        self.ticks.append(obs.tick)
        self.latest = obs


@pytest.mark.parametrize("task", split.task_order())
def test_physics_branches_and_feedback(task):
    from praxis_sim.config import from_dict, SimConfig
    from praxis_sim.env import SimEnv
    from praxis_sim.scripted import ScriptedPick
    from praxis_sim.pose import wire_to_arrays
    root = Path(os.environ.get("PRAXIS_EXPERIENCE_INPUT", "."))
    settings = root/"settings.json"
    if not settings.is_file() or not os.environ.get("PRAXIS_SIM_CACHE"):
        pytest.skip("Requires archived settings and local simulator assets")
    cfg = from_dict(SimConfig, json.loads(settings.read_text())["config"])
    cfg.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    cfg.task.name = task
    scene = cfg.env_config()
    scene.render = False
    with SimEnv(scene) as env, SimEnv(scene) as control:
        env.cameras = Views()
        seed = split.SEEDS[0]
        h = Frames()
        obs = env.reset(seed)
        control.reset(seed)
        policy = ScriptedPick()
        policy.reset(env)
        prefix = []
        for i in range(5):
            u = np.column_stack(wire_to_arrays(policy.step(obs)))
            for row in u:
                control.step(row[:12], float(row[12]))
            if i in split.CALLS:
                cmds = np.stack([u]*5)
                cmds[1:4, :, 0] += np.array([[.002], [-.003], [.004]])
                fn = lambda rows: np.stack([o.exterior for o in rows])
                report = record(env, seed, prefix, split.state(env), cmds, h, h, fn)
                obs = h.latest
                assert h.ticks[-24:] == list(range(1+len(prefix), 25+len(prefix)))
                for arr in report.values():
                    np.testing.assert_array_equal(arr[0], arr[4])
                assert not np.array_equal(report["observed"][0], report["observed"][1])
                assert report["hand"].shape == (5, 25, 7)
                assert report["observed"].shape[:2] == (5, len(READS))
            else:
                for row in u:
                    obs = env.step(row[:12], float(row[12]))
            np.testing.assert_array_equal(split.state(env), split.state(control))
            prefix.extend(u)
