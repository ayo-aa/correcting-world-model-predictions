"""Verify the camera protocol at nonzero time, including after repeated resets."""
import json
import os
from pathlib import Path
import numpy as np
import pytest

from response_views import ARMS, measure
from response_data import MOVES
from contact_sweep import identify, sweep
from test_cpu_factorial import Views


def test_trials():
    assert ARMS == MOVES


@pytest.mark.parametrize("task", ["peg_in_hole_6mm", "stack_three_blocks", "color_block_in_bowl", "press_button"])
def test_observations(task):
    from praxis_sim.config import from_dict, SimConfig
    from praxis_sim.env import SimEnv
    from praxis_sim.pose import wire_to_arrays
    from praxis_sim.scripted import ScriptedPick
    from praxis_factorial import state, names_for
    root = Path(os.environ.get("PRAXIS_EXPERIENCE_INPUT", "."))
    if not (root/"settings.json").is_file() or not os.environ.get("PRAXIS_SIM_CACHE"):
        pytest.skip("Needs the archived settings and simulator assets")
    cfg = from_dict(SimConfig, json.loads((root/"settings.json").read_text())["config"])
    cfg.task.name = task
    cfg.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    config = cfg.env_config()
    config.render = False
    with SimEnv(config) as env:
        obs = env.reset(4012)
        policy = ScriptedPick()
        policy.reset(env)
        for _ in range(3):
            arm, grip = wire_to_arrays(policy.step(obs))
            for pose, finger in zip(arm, grip, strict=True):
                obs = env.step(pose, float(finger))
        req, g = wire_to_arrays(policy.step(obs))
        names = names_for(env)
        ids = [env.model.body(x).id for x in names]
        before = state(env)
        x0 = env.data.qpos.copy()
        _, _, _, y, h, _, _ = sweep(env, None, 69, req, g, ids, identify(env, names), 3, False)
        images = measure(env, Views(), req, g, ids, y, h, reader=np.stack)
        np.testing.assert_array_equal(state(env), before)
        np.testing.assert_array_equal(images[0], x0)
        assert len(images) == 13
        assert env.cameras is None
        y[0, 0, 0, 0] += .1
        with pytest.raises(AssertionError):
            measure(env, Views(), req, g, ids, y, h, reader=np.stack)
        assert env.cameras is None
