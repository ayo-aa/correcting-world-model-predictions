"""Check arm positions, finger changes, exact replay and separate protocols."""
import numpy as np
import pytest

import gentle_motion as small
import partial_execution as original
from test_partial_execution import setup


def test_new_choices_and_closed_boundaries(tmp_path):
    g = small.freeze(tmp_path)
    assert g == small.freeze(tmp_path)
    cmd = np.zeros((12, 13))
    cmd[:, 0] = .2
    cmd[:, -1] = np.linspace(0., 1., 12)
    u, f = small.schedule(cmd)
    assert u.shape == (23, 12, 12) and f.shape == (23, 12)
    for m, (offset, direction) in enumerate(small.GRID):
        expected = np.zeros(3) if direction == 0 else small.DIRECTIONS[direction-1]*.006
        np.testing.assert_allclose(u[m, -1, :3]-u[0, -1, :3], expected)
        np.testing.assert_array_equal(u[m, 0], u[0, 0])
        if abs(offset) < 2:
            np.testing.assert_allclose(f[m], np.clip(cmd[:, -1]+offset*.1, 0., 1.))
    np.testing.assert_array_equal(f[21, 2:], f[0, :-2])
    np.testing.assert_array_equal(f[22, :-2], f[0, 2:])
    assert f.min() == 0. and f.max() == 1.
    with pytest.raises(ValueError):
        small.schedule(cmd[:-1])
    (tmp_path/"plan.json").write_text("{}")
    with pytest.raises(ValueError):
        small.freeze(tmp_path)


def test_trial_restores_engine(tmp_path):
    from praxis_sim.env import SimEnv
    from praxis_sim.scripted import ScriptedPick
    from praxis_sim.pose import wire_to_arrays
    from unittest.mock import patch
    grid = original.GRID
    with SimEnv(setup("cube_on_plate")) as env:
        obs = env.reset(2201)
        names, body, lookup = original.bodies(env)
        actor = ScriptedPick()
        actor.reset(env)
        cmd = np.column_stack(wire_to_arrays(actor.step(obs)))[:21]
        for row in cmd[:9]:
            env.step(row[:12], float(row[12]))
        def simulate():
            return original.branch(env, cmd[9:], body, lookup, lambda i, obs: None)
        snap = original.snap(env)
        normal = simulate()
        # Re-execute the prefix to refresh derived camera and contact fields.
        env.reset(2201)
        for row in cmd[:9]:
            env.step(row[:12], float(row[12]))
        np.testing.assert_array_equal(original.snap(env)[0], snap[0])
        with patch.object(original, "episode", lambda job: simulate()):
            changed = small.trial(None)
        assert original.GRID == grid and original.schedule_after is not small.schedule
        assert changed["positions"].shape[:2] == (23, 13)
        assert normal["initial"] == changed["initial"]
        for k in ("positions", "events", "outcome", "contacts"):
            np.testing.assert_array_equal(changed[k][0], normal[k][0])
