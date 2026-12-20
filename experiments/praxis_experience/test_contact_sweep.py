"""Test grip changes and fresh physics using the host CPU's own reference."""
import os
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

from contact_sweep import contact, GRID, identify, NAMES, schedule, sweep


def test_simultaneous_contacts_keep_each_id():
    pairs = [(7, 1), (2, 7), (7, 9), (8, 4), (9, 3)]
    data = SimpleNamespace(contact=[SimpleNamespace(geom1=u, geom2=v) for u, v in pairs])
    lookup = ({1: 1, 2: 2}, {7: 0, 8: 1}, {1, 2, 4})
    np.testing.assert_array_equal(contact(data, lookup), [7, 8])


def test_schedule():
    pose = np.zeros((21, 12))
    grip = np.linspace(.9, 0., len(pose))
    a, g = schedule(pose, grip)
    assert len(GRID) == 54 and len(NAMES) == 27
    np.testing.assert_array_equal(g[1], np.full(12, .9))
    np.testing.assert_allclose(a[[1, 9, 15, 21], -1, 0], [.012, .006, .018, .024])
    np.testing.assert_allclose(a[2, -1, 0], -.012)
    np.testing.assert_array_equal(a[:, 0], 0.)


@pytest.mark.parametrize("task", ["peg_in_hole_6mm", "stack_three_blocks"])
def test_simulation_control(task):
    from praxis_sim.config import SimConfig, from_dict
    from praxis_sim.env import SimEnv
    from praxis_sim.pose import wire_to_arrays
    from praxis_sim.scripted import ScriptedPick
    root = Path(os.environ.get("PRAXIS_EXPERIENCE_INPUT", "."))
    if not (root/"settings.json").is_file() or not os.environ.get("PRAXIS_SIM_CACHE"):
        pytest.skip("Needs the simulator assets and settings")
    cfg = from_dict(SimConfig, json.loads((root/"settings.json").read_text())["config"])
    cfg.task.name = task
    cfg.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    param = cfg.env_config()
    param.render = False
    with SimEnv(param) as env:
        obs = env.reset(2202)
        names = [o.name for o in env.task.objects() if o.name != "board"]
        body = [env.model.body(n).id for n in names]
        lookup = identify(env, names)
        agent = ScriptedPick()
        agent.reset(env)
        u, g = wire_to_arrays(agent.step(obs))
        tape = dict(qpos=[env.data.qpos.copy()], qvel=[env.data.qvel.copy()],
                    object_xyz=[env.data.xpos[body].copy()])
        for a, b in zip(u, g, strict=True):
            env.step(a, float(b))
            tape["qpos"].append(env.data.qpos.copy())
            tape["qvel"].append(env.data.qvel.copy())
            tape["object_xyz"].append(env.data.xpos[body].copy())
        env.reset(2202)
        tape["object_xyz"] = np.stack(tape["object_xyz"])
        z = sweep(env, tape, 0, u, g, body, lookup, 0)
        assert z[-2].shape == (54, 13, len(names))
        assert z[-1].shape == (54, 3)
        np.testing.assert_array_equal(z[3][0, -1], tape["object_xyz"][12].astype(np.float32))
