"""Check matched arm paths and distribution of training interactions."""
import numpy as np
import pytest

from spectrum_capture import capture, schedule, MODES
from partial_execution import history
from test_partial_execution import setup
import praxis_factorial as split


def test_spectrum_execution_and_guard():
    from praxis_sim.env import SimEnv
    from praxis_sim.scripted import ScriptedPick
    from praxis_sim.pose import wire_to_arrays
    with SimEnv(setup("stack_three_blocks")) as env:
        obs = env.reset(2100)
        names = split.names_for(env)
        body = [env.model.body(z).id for z in names]
        model = ScriptedPick()
        model.reset(env)
        cmd = np.column_stack(wire_to_arrays(model.step(obs)))
        q, v, p = [], [], []
        for i in range(len(cmd)+1):
            if i:
                env.step(cmd[i-1, :12], float(cmd[i-1, 12]))
            q.append(env.data.qpos.copy())
            v.append(env.data.qvel.copy())
            p.append(env.data.xpos[body].copy())
        tape = dict(arm=cmd, pose=cmd[:, :12], grip=cmd[:, 12], prompt=env.prompt, qpos=np.stack(q),
                    qvel=np.stack(v), object_xyz=np.stack(p), start=[0], length=np.array([21]), original_sha="source")
        info = dict(scene=2100, passed=True, names=names, ticks=21, maximum_error=0.,
                    digest="source", success=env.summary()["success"])
        _, rows = history(env, tape, info)
        test = dict(scene=2100, objects=names, **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
        def read(env, renderer):
            return np.r_[float(env.tick_count), env.data.qpos[:3]]
        result = capture(env, None, test, tape, "stack_three_blocks", read, np.stack)
        assert result["sensor"].shape == (1, 11, 8)
        np.testing.assert_array_equal(result["camera"][0, :, 0], [9]+[21]*10)
        np.testing.assert_array_equal(result["actual"][0, 1], test["positions"][0, 0, -1])
        np.testing.assert_array_equal(result["sensor"][0, 1, :3], test["outcome"][0, 0, -1, :3])
        test["positions"][0, 0, 4, 0, 1] += 1.e-9
        with pytest.raises(AssertionError):
            capture(env, None, test, tape, "stack_three_blocks", read, np.stack)


def test_command_bands_and_train_split():
    cmd = np.zeros((12, 13), np.float32)
    cmd[:, 0] = .5
    cmd[:, -1] = np.linspace(.1, .9, 12)
    task = "peg_in_hole_6mm"
    for seed in range(2100, 2132):
        a, g, design = schedule(cmd, task, seed, 3)
        b, r, _ = schedule(cmd, task, seed, 3)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(g, r)
        np.testing.assert_array_equal(a[1:], np.broadcast_to(a[1], a[1:].shape))
        assert g.shape == (len(MODES), 12)
        axis, mm, low, mid, time = design
        assert 1 <= axis <= 6 and mm in (3., 9.) and low in (.06, .14) and mid in (.25, .45)
        assert time in (1, 3) and np.all(g >= 0.) and np.all(g <= 1.)
        np.testing.assert_allclose(1000.*np.linalg.norm(a[1, -1, :3]-a[0, -1, :3]), mm, atol=.0001)
        np.testing.assert_allclose(g[[2, 3, 4, 5], 6]-g[0, 6], [-low, low, -mid, mid])
    for seed in (2001, 2200, 4012):
        with pytest.raises(ValueError):
            schedule(cmd, task, seed, 4)
