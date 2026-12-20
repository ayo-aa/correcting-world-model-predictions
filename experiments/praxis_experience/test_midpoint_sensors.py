"""Check both sensor streams after sorting the native movement into position zero."""
import numpy as np
import pytest

import json
from midpoint_sensors import capture, protocol
from partial_execution import history
from test_partial_execution import setup
import praxis_factorial as split


def test_midpoint_order_and_corruption():
    from praxis_sim.env import SimEnv
    from praxis_sim.scripted import ScriptedPick
    from praxis_sim.pose import wire_to_arrays
    with SimEnv(setup("stack_three_blocks")) as env:
        obs = env.reset(2200)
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
        info = dict(scene=2200, passed=True, names=names, ticks=21, maximum_error=0.,
                    digest="source", success=env.summary()["success"])
        tape['info'] = json.dumps(dict(info, split='train'), default=lambda v: v.item())
        _, rows = history(env, tape, info)
        test = dict(scene=2200, objects=names, **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
        def read(env, renderer):
            return np.r_[float(env.tick_count), env.data.qpos[:3]]
        result = capture(env, None, test, tape, read, np.stack)
        assert result["reached"].shape == (1, 25, 4)
        np.testing.assert_array_equal(result["camera"][0, :, 0], [9]+[15]*25)
        np.testing.assert_array_equal(result["camera"][0, 1, 1:], np.array(q)[15, :3])
        np.testing.assert_array_equal(result["reached"][0], test["outcome"][0, :, 5])
        tape['info'] = json.dumps(dict(info, split='eval'), default=lambda v: v.item())
        with pytest.raises(ValueError):
            capture(env, None, test, tape, read, np.stack)
        tape['info'] = json.dumps(dict(info, split='train'), default=lambda v: v.item())
        test["positions"][0, 1, 1, 0, 1] += 1.e-9
        with pytest.raises(AssertionError):
            capture(env, None, test, tape, read, np.stack)


def test_protocol(tmp_path):
    assert protocol(tmp_path) == protocol(tmp_path)
    (tmp_path/"midpoint.json").write_text("{}")
    with pytest.raises(ValueError):
        protocol(tmp_path)
