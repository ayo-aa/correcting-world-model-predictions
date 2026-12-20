"""Exercise the shared release detector, action limits and complete synthetic placement replay."""
from contextlib import nullcontext
import json
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

import contact_panel
import placement_center as p
from test_timing_replay import Sim, snapshot, restore


def inputs(offset=5):
    past = np.zeros((6, 13))
    past[:, 12] = .8
    proposal = np.zeros((12, 13))
    proposal[:, 3:12] = np.eye(3).ravel()
    proposal[:offset, 12] = .8
    hand = np.zeros((3, 11))
    hand[:, 3] = .4
    hand[:, 7] = 1.
    xyz = np.zeros((3, 2, 3))
    xyz[:, 1, 0] = .02
    touch = np.full((3, 2), 3)
    size = np.full((2, 3), .025)
    goals = np.zeros((5, 8))
    goals[1] = (1., .03, .01, 0., .015, .01, 1., 1.)
    return past, proposal, hand, xyz, touch, size, goals


def test_relative_geometry_selects_active_object_and_compensates_planned_motion():
    past, u, h, xyz, contact, size, goals = inputs()
    u[5, 0] = .01
    e = p.locate(past, u, h, xyz, contact, size, goals)
    assert e.index == 1 and e.offset == 5
    np.testing.assert_allclose(e.predicted, [.03, 0.])
    np.testing.assert_allclose(e.delta, [.02, .01])
    np.testing.assert_allclose(e.current_delta, [.03, .01])
    u[5, 3:12] = [0., -1., 0., 1., 0., 0., 0., 0., 1.]
    rotated = p.locate(past, u, h, xyz, contact, size, goals)
    np.testing.assert_allclose(rotated.predicted, [.01, .02])
    goals[0] = goals[1]
    assert p.locate(past, u, h, xyz, contact, size, goals).index == 0
    goals[:, 7] = 0.
    assert p.locate(past, u, h, xyz, contact, size, goals) is None


def test_release_uses_recent_grasp_and_current_pad_support():
    args = inputs()
    past, u, h, xyz, contact, size, goals = args
    contact[-1, 1] = 1
    assert p.locate(*args).index == 1
    xyz[0, 1, 0] += .012
    assert p.locate(*args) is None
    xyz[0, 1, 0] -= .012
    contact[-1, 1] = 0
    assert p.locate(*args) is None
    contact[-1, 1] = 3
    past[-1, 12] = .25
    assert p.locate(*args) is None
    past[-1, 12] = .8
    u[:, 12] = .6
    assert p.locate(*args) is None


def test_adjacent_edits_can_reverse_direction_within_the_slew_limit():
    first, second = inputs(11), inputs(0)
    a = p.edit(first[1], p.locate(*first), 1)
    b = p.edit(second[1], p.locate(*second), 6, returning=True)
    delta = np.vstack((a[:, :2], b[:, :2]))
    np.testing.assert_array_equal(delta[12], 0.)
    assert np.linalg.norm(np.diff(delta, axis=0), axis=1).max() <= p.SLEW + 1.e-12


def test_outward_goal_stops_at_a_small_margin_beyond_the_boundary():
    args = inputs()
    goals = args[-1]
    goals[1] = [1., -.10, 0., 0., .13, .01, -1., 1.]
    e = p.locate(*args)
    np.testing.assert_allclose(e.delta, [.035, 0.])
    goals[1, 1] = -.14
    np.testing.assert_array_equal(p.locate(*args).delta, np.zeros(2))


def test_all_offsets_limit_displacement_slew_duration_and_rotation():
    for offset in range(12):
        args = inputs(offset)
        event = p.locate(*args)
        u = args[1]
        baseline = u.copy()
        for k in range(len(p.LABELS)):
            edited = p.edit(u, event, k)
            np.testing.assert_array_equal(edited[:, 2:], u[:, 2:])
            delta = edited[:, :2] - u[:, :2]
            assert np.linalg.norm(delta, axis=1).max() <= .024 + 1.e-12
            assert np.linalg.norm(np.diff(np.pad(delta, ((1, 1), (0, 0))), axis=0), axis=1).max() <= .008 + 1.e-12
            assert np.any(delta, axis=1).sum() <= 7
        np.testing.assert_array_equal(p.edit(u, event, 0), baseline)
        np.testing.assert_array_equal(u, baseline)
    args = inputs()
    args[-1][1, 1:3] = [.0015, 0.]
    event = p.locate(*args)
    np.testing.assert_array_equal(p.edit(args[1], event, p.LABELS.index("outside")), args[1])


class Held(Sim):
    """An object follows the fingers during contact and stays in place when the fingers open."""
    def __init__(self):
        super().__init__()
        self.max_ticks = 45
        self.cfg = NS(frame=NS(base_offset=(0., 0., 0.)))
        self.task.condition = lambda data, grip: abs(data.xpos[0, 0] - .032) < .001 and not data.contact

    def done(self):
        return self.tick >= self.max_ticks

    def step(self, pose, grip):
        self.tick += 1
        measured = min(.4, grip)
        self.data.qvel = np.array([pose[0], measured]) - self.data.qpos
        self.data.qpos = np.array([pose[0], measured])
        if grip >= .4:
            self.data.xpos[0, 0] = pose[0] + .02
            self.data.contact = [NS(geom=(0, i), friction=self.model.geom_friction[i]) for i in (1, 3)]
        else:
            self.data.contact = []
        if self.task.condition(self.data, measured) and not self.task.status.success:
            self.task.status.success = True
            self.task.status.success_tick = self.tick
        return self.observe()


@pytest.fixture
def recorded(tmp_path, monkeypatch):
    for mod in (p.replay, contact_panel):
        monkeypatch.setattr(mod, "snapshot", snapshot)
        monkeypatch.setattr(mod, "reset_branch", restore)
    def encode(env, xyz, size):
        g = np.zeros((5, 8))
        g[0] = [1., .032-xyz[0, 0], 0., 0., .005, .01, 1., 1.]
        return g
    monkeypatch.setattr(p, "_goals", encode)
    sim = Held()
    sim.reset(1)
    u = np.zeros((45, 13))
    u[:, 3:12] = np.eye(3).ravel()
    u[:27, 12] = .8
    u[30:39, 12] = .8
    q, v = [sim.data.qpos.copy()], [sim.data.qvel.copy()]
    for cmd in u:
        sim.step(cmd[:12], float(cmd[12]))
        q.append(sim.data.qpos.copy())
        v.append(sim.data.qvel.copy())
    meta = dict(task=sim.task.name, scene=1, role="fit", prompt=sim.prompt,
                summary=sim.summary(), world=0, method="native")
    src, panel = tmp_path / "episode.npz", tmp_path / "panel.npz"
    np.savez(src, metadata=json.dumps(meta), original=u, physical=u, qpos=q, qvel=v, trace=[(21, 0), (33, 0)])
    np.savez(panel, **contact_panel.build(sim, src))
    return sim, src, panel


def test_multiple_openings_govern_repeated_and_single_action_outcomes(recorded):
    data, row = p.evaluate(*recorded)
    assert row["eligible"] == [21, 33]
    assert row["success_tick"][0] == -1 and row["success_tick"][1] == 28
    assert row["single_success_tick"][0][1] == 28 and row["single_success_tick"][1][1] == 40
    assert row["single_confirmed"][1][1] and row["single_late"][1][1]
    assert row["edited_windows"][1] == 2 and row["single_edited_windows"][1][1] == 1
    assert data["single_shift"].shape == (2, len(p.LABELS), 12, 2)
    assert data["single_object_after"].shape == (2, len(p.LABELS), 3)
    np.testing.assert_array_equal(data["free_tick"][1], [28, 40])
    assert p.summarize([row])["methods"]["center"]["rescues"] == 1


def test_ineligible_failure_stays_in_the_denominator(recorded, monkeypatch):
    _, eligible = p.evaluate(*recorded)
    monkeypatch.setattr(p, "_goals", lambda *args: np.zeros((5, 8)))
    data, unreachable = p.evaluate(*recorded)
    unreachable["scene"] = 2
    assert not unreachable["eligible"] and unreachable["simulated"] == 1
    assert data["single_success"].shape == (0, len(p.LABELS))
    report = p.summarize([eligible, unreachable])
    assert report["failures"] == 2 and report["ineligible_failures"] == 1
    assert report["eligibility_ceiling"] == report["combined_oracle"]["successes"] == 1
    assert report["unreachable_scenes"] == [2]


def test_manifest_and_source_checks_cover_all_actions(recorded, monkeypatch, tmp_path):
    sim, src, sample = recorded
    cfg = NS(task=NS(), scene=NS(), env_config=lambda: NS())
    monkeypatch.setitem(sys.modules, "praxis_sim.config", NS(SimConfig=object, from_dict=lambda *_: cfg))
    monkeypatch.setitem(sys.modules, "praxis_sim.env", NS(SimEnv=lambda spec: nullcontext(sim)))
    monkeypatch.delenv("SLURM_JOB_GPUS", raising=False)
    monkeypatch.setenv("PRAXIS_SIM_CACHE", str(tmp_path))
    settings = tmp_path / "option-b-capture-v2/settings.json"
    settings.parent.mkdir()
    settings.write_text(json.dumps({"config": {}}))
    monkeypatch.setattr(p.replay, "SETTINGS_SHA", p.sha(settings))
    for name in ("contact-scenes-v1", "contact-fit-v1"):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "complete.json").write_text("{}")
    monkeypatch.setattr(p.replay, "_jobs", lambda *_: [(src, sample)])
    dest = tmp_path / "result"
    p.run(tmp_path, "contact-fit-v1", dest, 1)
    report = json.loads((dest / "complete.json").read_text())
    assert report["nominal_verified"] == 1 and report["blocked"] == 0
    assert report["summary"]["single_oracle"]["rescues"] == 1
    assert report["rows"][0]["sha"] == p.sha(dest / src.name)
    with np.load(dest / src.name, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["labels"], p.LABELS)
        assert all(z[k].dtype != object for k in z.files)
    with pytest.raises(ValueError, match="frozen"):
        p.run(tmp_path, "unknown-panel", tmp_path / "unknown", 1)
