"""Exercise the independent command queues and the full replay with a deterministic simulator."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS

import numpy as np
import pytest

import contact_panel
import timing_replay as m


def test_every_queue_pair_preserves_prefix_and_independent_command_clocks():
    u = np.arange(55 * 13).reshape(55, 13)
    original = u.copy()
    for d in m.DELAYS:
        for c in m.CORRECTIONS:
            x = m.delayed_tape(u, 21, d, c)
            np.testing.assert_array_equal(x[:21], original[:21])
            for i in range(21, len(u)):
                np.testing.assert_array_equal(x[i, :12], original[i - d, :12])
                assert x[i, 12] == original[i - c, 12]
    np.testing.assert_array_equal(u, original)
    for values in ((1, 2, 0), (1, 0, 3), (21, -1, 1), (21, 2, 5), (21, 2.5, 1)):
        with pytest.raises(ValueError):
            m.delayed_tape(u, *values)


def test_distance_uses_pinch_and_equal_object_weights():
    h = np.zeros((24, 11))
    p = np.zeros((24, 2, 3))
    h[:, :3] = 100.
    h[:12, 4:6] = [.003, .004]
    p[:12, 0, 2] = .006
    p[12:, 1, 0] = .002
    ref = np.zeros_like(h), np.zeros_like(p)
    np.testing.assert_allclose(m.displacement(h, p, *ref, 12), [5., 3.])
    np.testing.assert_allclose(m.displacement(h, p, *ref, 24), [2.5, 2.])
    assert m.displacement(h[:23], p, *ref, 24) == (None, None)


class Sim:
    """The arm follows x and closure moves a single body by one millimetre."""
    def __init__(self):
        self.prompt = "Lift the cube."
        self.task = NS(name="lift_cube", objects=lambda: [NS(name="cube")],
                       _pad_ids={1: "left", 2: "left", 3: "right", 4: "right"},
                       condition=lambda data, grip: grip >= .5)
        self.model = NS(body=lambda name: NS(id=0), geom=lambda name: NS(id=0),
                        geom_priority=np.array([0, 1, 1, 1, 1]), geom_friction=np.ones((5, 3)),
                        geom_size=np.full((5, 3), .025))
        self.arm = NS(pinch=lambda: np.array([self.data.qpos[0], 0., 0.]), ik_misses=0, bad_rows=0)

    def observe(self):
        return NS(tick=self.tick, status=self.task.status, grip=self.data.qpos[1],
                  ee_pose=np.r_[self.arm.pinch(), 1., 0., 0., 0.])

    def reset(self, scene):
        self.tick = 0
        self.task.status = NS(success=False, success_tick=None, failed=False)
        self.data = NS(qpos=np.zeros(2), qvel=np.zeros(2), xpos=np.array([[.02, 0., 0.]]), contact=[])
        return self.observe()

    def step(self, pose, grip):
        self.tick += 1
        command = np.array([pose[0], grip])
        self.data.qvel = command - self.data.qpos
        self.data.qpos = command
        self.data.xpos[0, 0] = .02 + .001 * grip * self.model.geom_friction[1, 0]
        if grip >= .5 and not self.task.status.success:
            self.task.status.success = True
            self.task.status.success_tick = self.tick
        return self.observe()

    def summary(self):
        return dict(success_tick=self.task.status.success_tick, ticks=self.tick)


def snapshot(sim):
    return (None, sim.tick, deepcopy(sim.task.status), 0, 0), deepcopy(sim.data)


def restore(sim, state):
    sim.tick = state[0][1]
    sim.task.status = deepcopy(state[0][2])
    sim.data = deepcopy(state[1])


@pytest.fixture
def episode(monkeypatch):
    for module in (m, contact_panel):
        monkeypatch.setattr(module, "snapshot", snapshot)
        monkeypatch.setattr(module, "reset_branch", restore)

    def make(n=48, close=True):
        sim = Sim()
        sim.reset(0)
        u = np.zeros((n, 13))
        u[:, 0] = .001 * np.arange(n)
        if close:
            u[30:, 12] = 1.
        q, v = [sim.data.qpos], [sim.data.qvel]
        for cmd in u:
            sim.step(cmd[:12], float(cmd[12]))
            q.append(sim.data.qpos)
            v.append(sim.data.qvel)
        meta = dict(task=sim.task.name, prompt=sim.prompt, scene=0, method="native",
                    world=0, role="fit", summary=sim.summary())
        trace = [(i, 0) for i in range(21, n, 12)]
        source, panel = Path(folder) / "source.npz", Path(folder) / "panel.npz"
        np.savez(source, metadata=json.dumps(meta), original=u, physical=u, trace=trace, qpos=q, qvel=v)
        np.savez(panel, **contact_panel.build(sim, source))
        return sim, source, panel

    with TemporaryDirectory() as folder:
        yield make


def test_success_horizons_and_exact_reference_for_all_pairs(episode):
    sim, src, panel = episode()
    row = m.evaluate(sim, src, panel)
    assert row["first"] == 21 and row["remaining"] == 27 and row["steps"] == 25 * 27
    assert row["nominal_verified"] and row["missing_windows"] == []
    np.testing.assert_array_equal(row["hits"], [[10, 11, 12, 13, 14]] * 5)
    np.testing.assert_array_equal(row["success12"], [[True, True, True, False, False]] * 5)
    assert np.asarray(row["success"]).all()
    for n in (12, 24):
        np.testing.assert_allclose(row[f"hand_mm{n}"], np.tile(np.arange(5)[:, None], (1, 5)))
        expected = np.minimum(np.arange(5), n - 9) / n
        np.testing.assert_allclose(row[f"object_mm{n}"], np.tile(expected, (5, 1)))
    json.dumps(row, allow_nan=False)


def test_incomplete_windows_and_missed_trigger_are_explicit(episode):
    row = m.evaluate(*episode(33))
    assert row["missing_windows"] == [24]
    assert row["hand_mm24"] is row["object_mm24"] is None
    assert row["hits"][0] == [10, 11, 12, -1, -1]
    row = m.evaluate(*episode(close=False))
    assert row["first"] is None and row["remaining"] is None and row["steps"] == 0
    assert row["missing_windows"] == [12, 24]
    assert all(row[key] is None for key in m.FIELDS)


def test_pad_friction_changes_only_branches_and_is_always_restored(episode, monkeypatch):
    sim, src, panel = episode()
    row = m.evaluate(sim, src, panel, friction=.5)
    assert row["nominal_verified"] is None
    assert row["object_mm12"][0][0] > 0.
    np.testing.assert_array_equal(sim.model.geom_friction, 1.)

    def fail(*args):
        raise RuntimeError("Interrupted simulation.")

    monkeypatch.setattr(m, "_branch", fail)
    with pytest.raises(RuntimeError):
        m.evaluate(sim, src, panel, friction=1.6)
    np.testing.assert_array_equal(sim.model.geom_friction, 1.)


def test_original_drift_and_restored_nominal_drift_abort(episode, monkeypatch):
    sim, src, panel = episode()
    original = sim.step
    sim.branched = False

    def step(*args):
        obs = original(*args)
        if obs.tick == 47 and sim.branched:
            sim.data.qvel[0] += 1.e-12
        return obs

    def changed_reset(env, state):
        restore(env, state)
        env.branched = True

    monkeypatch.setattr(sim, "step", step)
    monkeypatch.setattr(m, "reset_branch", changed_reset)
    for initial in (False, True):
        sim.branched = initial
        with pytest.raises(ValueError, match="tick 47"):
            m.evaluate(sim, src, panel)
