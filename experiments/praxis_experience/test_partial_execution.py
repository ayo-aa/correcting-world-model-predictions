"""Test the input boundary, restoration, reference checks and all gripper schedules."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from partial_execution import (CUT, END, GRID, H, bodies, crossed, freeze,
                               history, schedule_after, split)


def test_unchanged_plan(tmp_path):
    assert freeze(tmp_path) == freeze(tmp_path)
    (tmp_path/"protocol.json").write_text("{}")
    with pytest.raises(ValueError):
        freeze(tmp_path)


def test_arm_changes_use_only_the_12_remaining_ticks():
    cmd = np.zeros((12, 13))
    cmd[:, 0] = .2 + np.arange(12)/1000.
    cmd[:, -1] = np.linspace(.5, .3, 12)
    u, g = schedule_after(cmd)
    assert u.shape == (25, 12, 12)
    np.testing.assert_array_equal(g[1], cmd[:, -1])
    np.testing.assert_array_equal(g[7], .5)
    np.testing.assert_array_equal(g[13], 0.)
    np.testing.assert_array_equal(g[19], 1.)
    np.testing.assert_allclose(u[1:3, -1, 0], [.223, .199])
    with pytest.raises(ValueError):
        schedule_after(cmd[:-1])


def setup(task):
    from praxis_sim.config import from_dict, SimConfig
    root = Path(os.environ.get("PRAXIS_EXPERIENCE_INPUT", "."))
    settings = root/"settings.json"
    if not settings.is_file() or not os.environ.get("PRAXIS_SIM_CACHE"):
        pytest.skip("Needs simulator assets and settings")
    cfg = from_dict(SimConfig, json.loads(settings.read_text())["config"])
    cfg.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    cfg.task.name = task
    scene = cfg.env_config()
    scene.render = False
    return scene


@pytest.mark.parametrize("task", ["peg_in_hole_6mm", "stack_three_blocks"])
def test_history(task):
    from praxis_sim.env import SimEnv
    from praxis_sim.scripted import ScriptedPick
    from praxis_sim.pose import wire_to_arrays
    seed = 2202
    with SimEnv(setup(task)) as env:
        obs = env.reset(seed)
        names, body, lookup = bodies(env)
        policy = ScriptedPick()
        policy.reset(env)
        q, v, x = [], [], []
        commands = []
        def capture():
            q.append(env.data.qpos.copy())
            v.append(env.data.qvel.copy())
            x.append(env.data.xpos[body].copy())
        capture()
        for length in [21, 24, 19]:
            rows = np.column_stack(wire_to_arrays(policy.step(obs)))[:length]
            commands.extend(rows)
            for a in rows:
                obs = env.step(a[:12], float(a[12]))
                capture()
        final = split.state(env)
        tape = dict(qpos=q, qvel=v, object_xyz=np.stack(x), start=[0, 21, 45], length=np.array([21, 24, 19]),
                    pose=np.stack(commands)[:, :12], grip=np.stack(commands)[:, 12],
                    prompt=env.prompt, original_sha="xx")
        info = dict(scene=seed, passed=True, names=names, ticks=64, maximum_error=0.,
                    digest="xx", success=bool(env.summary()["success"]))
        _, rows = history(env, tape, info)
        np.testing.assert_array_equal(split.state(env), final)
        assert [r["tick"] for r in rows] == [9, 30]
        for r in rows:
            k = r["tick"]
            np.testing.assert_array_equal(r["positions"][0], tape["object_xyz"][k:k+H+1])
            np.testing.assert_array_equal(r["positions"][:, 0], np.stack([x[k]]*len(GRID)))
        tape["object_xyz"][21, 0, 0] += 1.e-10
        with pytest.raises(AssertionError):
            history(env, tape, info)


@pytest.mark.parametrize("task", ["press_button", "cube_on_plate", "stack_small_block"])
def test_crossed_continuation(task):
    from praxis_sim.env import SimEnv
    from praxis_sim.scripted import ScriptedPick
    from praxis_sim.pose import wire_to_arrays
    seed = 4012
    with SimEnv(setup(task)) as env:
        obs = env.reset(seed)
        policy = ScriptedPick()
        policy.reset(env)
        prefix = []
        for k in range(3):
            for u in np.column_stack(wire_to_arrays(policy.step(obs))):
                obs = env.step(u[:12], float(u[12]))
                prefix.append(u)
        start = split.state(env)
        cmds = np.stack([np.column_stack(wire_to_arrays(policy.step(obs)))]*5)
        cmds[1:4, :, 0] += np.array([[.003], [.005], [-.004]])
        hands = []
        result = []
        for cell in cmds:
            env.reset(seed)
            for u in prefix:
                obs = env.step(u[:12], float(u[12]))
            h = [obs.ee_pose.copy()]
            for u in cell:
                h.append(env.step(u[:12], float(u[12])).ee_pose.copy())
            hands.append(h)
            data, final = split.replay(env, seed, prefix, start, cell)
            result.append(dict(**data, final=split.digest(final)))
        tape = dict(cells=split.CELLS, initial=start, prefix=prefix, objects=split.names_for(env),
                    commands=cmds, hand=np.stack(hands), **{k: np.stack([r[k] for r in result]) for k in result[0]})
        info = dict(task=task, scene=seed, prompt=env.prompt, offset=69, call=3, initial=split.digest(start))
        _, rows = crossed(env, tape, info)
        assert len(rows) == 4
        for j, row in enumerate(rows):
            np.testing.assert_array_equal(row["positions"][0], tape["positions"][j, CUT:END+1])
        tape["positions"][0, 2] += .01
        with pytest.raises(AssertionError):
            crossed(env, tape, info)
