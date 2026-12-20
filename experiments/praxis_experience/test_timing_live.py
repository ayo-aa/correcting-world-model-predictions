"""Timing clocks, causal estimation, native-call cadence and CPU replay checks."""
import json
import sys
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

import timing_live as live
import audit_timing_live as audit
from compare_feedback import lag_fit


def command(t):
    u = np.zeros(13)
    u[:3] = (.01*t, .0001*t*t, .00003*t*t*t)
    u[3:12] = np.eye(3).reshape(-1)
    u[12] = .5+.4*np.sin(t*.2)
    return u


@pytest.mark.parametrize("delay", range(5))
@pytest.mark.parametrize("offset", range(5))
def test_separate_physical_and_issued_clocks_cross_window_boundaries(delay, offset):
    original = np.stack([command(t) for t in range(80)])
    estimate = dict(lag=3, observed_through_tick=45)
    for tick in range(len(original)):
        issued, physical, finger, arm = live.streams(original, tick, 33, delay, offset, estimate)
        c = 0 if tick < 33 else offset if tick < 45 else 3
        d = 0 if tick < 33 else delay
        np.testing.assert_array_equal(issued[:12], original[tick, :12])
        assert issued[12] == original[tick-c, 12]
        np.testing.assert_array_equal(physical[:12], original[tick-d, :12])
        assert physical[12] == original[tick-c, 12] and (finger, arm) == (c, d)


@pytest.mark.parametrize("delay", range(5))
def test_estimator_matches_lag_fit_and_uses_only_first_window(delay):
    t = 33
    u = np.stack([command(i) for i in range(80)])
    hand = np.zeros((81, 11))
    hand[t, :3] = [.12, .23, .34]
    hand[t, 4:7] = [.5, .6, .7]
    hand[t+1:t+13, 4:7] = hand[t, 4:7]+u[t-delay:t-delay+12, :3]-hand[t, :3]
    result = live.estimate_lag(u, hand, t)
    assert result["lag"] == delay and result["observations"] == 12
    past = torch.tensor(u[t-6:t], dtype=torch.float32)[None]
    h = torch.tensor(hand[t-6:t+1], dtype=torch.float32)[None]
    requested = torch.tensor(u[t:t+12], dtype=torch.float32)[None]
    measured = torch.tensor(hand[t+1:t+13, 4:7], dtype=torch.float32)-h[0, -1, 4:7]
    expected = int(lag_fit((past, h, None, None, None, requested), (measured[None]*20.,))[0])
    assert expected == result["lag"]
    u[t+12:] = np.nan
    hand[t+13:] = np.nan
    assert live.estimate_lag(u, hand, t) == result
    with pytest.raises(ValueError):
        live.estimate_lag(u[:t+11], hand, t)


def test_estimator_tie_and_missing_feedback_failures():
    u, h = np.zeros((50, 13)), np.zeros((51, 11))
    assert live.estimate_lag(u, h, 21)["lag"] == 0
    with pytest.raises(ValueError):
        live.streams(u, 33, 21, 2, 4, None)


class FakeEnv:
    def __init__(self, hit=49, deadline=75):
        self.hit, self.max_ticks = hit, deadline
        self.prompt = "Lift the cube."
        self.task = SimpleNamespace(name="lift_cube", hold_ticks=4, _pad_ids={1: "left", 2: "right"},
                                    condition=lambda data, grip: self.hit is not None and self.tick >= self.hit)
        self.model = SimpleNamespace(geom_friction=np.ones((3, 3)),
            body=lambda name: SimpleNamespace(id=0), geom=lambda name: SimpleNamespace(id=0))

    def observation(self):
        return SimpleNamespace(tick=self.tick, grip=self.grip,
            status=SimpleNamespace(success=self.hit is not None and self.tick >= self.hit))

    def reset(self, scene):
        self.tick, self.grip = 0, 0.
        self.data = SimpleNamespace(qpos=np.zeros(5), qvel=np.zeros(5))
        self.pose = np.zeros(3)
        self.received = []
        return self.observation()

    def step(self, pose, grip):
        old = self.data.qpos.copy()
        self.tick += 1
        self.pose, self.grip = pose[:3].copy(), grip
        self.data.qpos = np.r_[self.tick, self.pose, grip]
        self.data.qvel = self.data.qpos-old
        self.received.append((self.tick-1, pose.copy(), grip, self.model.geom_friction[:, 0].copy()))
        return self.observation()

    def summary(self):
        hit = self.hit if self.hit is not None and self.tick >= self.hit else None
        return dict(success=hit is not None, success_tick=hit, ticks=self.tick, bad_rows=0)


@pytest.fixture
def runtime(monkeypatch):
    class History:
        def push(self, obs): self.latest = obs
        def obs_dict(self): return {"tick": self.latest.tick}
    class FrameCheck:
        bad_ticks = 0
        def __call__(self, obs): pass
    loop = ModuleType("praxis.sim.loop")
    loop.History, loop.FrameCheck = History, FrameCheck
    monkeypatch.setitem(sys.modules, "praxis.sim.loop", loop)
    monkeypatch.setattr(live, "names_for", lambda sim: ["cube"])
    monkeypatch.setattr(live, "initial_hash", lambda sim: "fixed-initial")
    monkeypatch.setattr(live, "frame", lambda obs: np.array([obs.tick], dtype=np.int64))
    def sensors(sim, obs, bodies):
        h = np.zeros(11)
        h[:3] = h[4:7] = sim.pose
        h[3] = sim.grip
        return h, np.zeros((1, 3))
    monkeypatch.setattr(live, "sensors", sensors)
    monkeypatch.setattr(live, "contacts", lambda *args: (np.zeros(1, np.uint8), 0))
    calls = []
    def cached(session, obs, seed, prefix, memo):
        t = obs["tick"]
        calls.append((t, seed))
        depth = int(t > 0)
        u = np.stack([command(i) for i in range(t, t+(24 if depth else 21))])
        return str(t), np.array([t]), u, depth, False
    monkeypatch.setattr(live, "cached_call", cached)
    return SimpleNamespace(session=lambda **kwargs: SimpleNamespace()), calls


@pytest.mark.parametrize("trigger", (21, 33, 45))
@pytest.mark.parametrize("hit", (None, 49, 70))
def test_complete_episode_native_cadence_online_feedback_and_cpu_replay(runtime, trigger, hit):
    pipe, calls = runtime
    sim = FakeEnv(hit)
    meta, data = live.episode(sim, 10, trigger, 4, .35, 2, pipe, {}, "p", "test", "source.npz")
    assert meta["estimator_calls"] == 1 and meta["estimate"]["lag"] == 4
    expected_length = 75 if hit is None else min(75, hit+15)
    assert len(data["physical"]) == expected_length
    assert [tick for tick, _ in calls] == [i for i in (0, 21, 45, 69) if i < expected_length]
    for tick, pose, grip, friction in sim.received:
        assert friction[1] == (1. if tick < trigger else .35)
        assert data["finger_offset"][tick] == (0 if tick < trigger else 2 if tick < trigger+12 else 4)
    np.testing.assert_array_equal(sim.model.geom_friction, np.ones((3, 3)))
    parent = dict(scene=10, task="lift_cube", prompt=sim.prompt, seed=10000, initial="fixed-initial", role="test")
    # The source prefix uses ordinary commands; the fake environment stores exact delivered poses.
    original = dict(original=np.stack([command(t) for t in range(100)]),
                    qpos=data["qpos"].copy(), qvel=data["qvel"].copy(),
                    images=data["images"].copy(), latent=data["latent"].copy())
    result = live.check(meta, data, parent, original, trigger, 4, .35, 2)
    assert result["late_success"] == (hit == 70)
    assert result["retained"] == (True if hit == 49 else None)
    audit.replay(FakeEnv(hit), meta, data)
    changed = {**data, "physical": data["physical"].copy()}
    changed["physical"][trigger+1, 12] += .1
    with pytest.raises(AssertionError):
        live.check(meta, changed, parent, original, trigger, 4, .35, 2)


def test_allocation_subsets_before_sharding_and_keeps_explicit_cells(monkeypatch, tmp_path):
    rows = [dict(scene=i, task="a" if i < 4 else "b", file=str(i), role="test") for i in range(8)]
    monkeypatch.setattr(live, "select_rows", lambda *args: (rows, dict(source="s", panel="p")))
    selected, plan = live.allocation(tmp_path, tmp_path, ["test"], ["d3", "ordinary"], [4, 0],
                                     1, 2, scenes=[1, 2, 3, 4, 5], limit=4)
    assert [r["scene"] for r in selected] == [2, 4]
    assert plan["cells"] == [["d3", 3, 1., 0], ["d3", 3, 1., 4],
                             ["ordinary", 0, 1., 0], ["ordinary", 0, 1., 4]]
    with pytest.raises(ValueError):
        live.allocation(tmp_path, tmp_path, ["test"], ["ordinary"], [5])


def test_no_trigger_audit_retains_assignment(monkeypatch, tmp_path):
    parent = dict(task="a", scene=7, role="test")
    monkeypatch.setattr(live, "setup", lambda *args: (parent, {}, None))
    row = dict(task="a", scene=7, role="test", source="source.npz", tick=None, paths=[])
    assert audit.verify_scene(({}, tmp_path, tmp_path, row, dict(file="source.npz"), tmp_path, "p")) == row


def test_pause_resume_reuses_completed_branches_and_completion_checks_hashes(runtime, monkeypatch, tmp_path):
    pipe, calls = runtime
    root, output = tmp_path/"root", tmp_path/"output"
    settings = root/"runs/option-b-capture-v2/settings.json"
    settings.parent.mkdir(parents=True)
    settings.write_text(json.dumps({"config": {}}))
    monkeypatch.setattr(live, "SETTINGS_SHA", live.sha(settings))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.delenv("SLURM_JOB_END_TIME", raising=False)
    entry = dict(scene=10, task="lift_cube", role="test", file="source.npz")
    spec = dict(cells=[["ordinary", 0, 1., 0], ["ordinary", 0, 1., 1]])
    monkeypatch.setattr(live, "allocation", lambda *args: ([entry], spec))
    env = FakeEnv()
    env.reset(10)
    q, v = [env.data.qpos.copy()], [env.data.qvel.copy()]
    for i in range(75):
        u = command(i)
        env.step(u[:12], float(u[12]))
        q.append(env.data.qpos.copy())
        v.append(env.data.qvel.copy())
    original = dict(original=np.stack([command(i) for i in range(75)]), qpos=np.array(q), qvel=np.array(v),
                    images=np.array([[0], [21], [45], [69]]), latent=np.array([[0], [21], [45], [69]]))
    parent = dict(scene=10, task="lift_cube", prompt=env.prompt, seed=10000, initial="fixed-initial", role="test")
    monkeypatch.setattr(live, "setup", lambda *args: (parent, original, 21))
    monkeypatch.setattr(live, "seed_memo", lambda *args: {})
    loads = []
    monkeypatch.setitem(sys.modules, "praxis_device", SimpleNamespace(verify=lambda: None,
        load=lambda root: (loads.append(root) or pipe, None)))
    monkeypatch.setitem(sys.modules, "cpu_praxis", SimpleNamespace(log=lambda *args: None))
    monkeypatch.setitem(sys.modules, "praxis_sim", SimpleNamespace(gl=SimpleNamespace(prepare=lambda **kwargs: None)))
    @contextmanager
    def environment(cfg, task):
        yield FakeEnv()
    monkeypatch.setitem(sys.modules, "placement_loop", SimpleNamespace(environment=environment))
    clock = iter([0., 0., 2.])
    monkeypatch.setattr(live.time, "time", lambda: next(clock, 0.))
    result = live.run(root, tmp_path, tmp_path, output, wall_seconds=1.)
    assert result is None and not (output/"complete.json").exists()
    first = output/"10-ordinary-c0.npz"
    digest = live.sha(first)
    before = len(calls)
    result = live.run(root, tmp_path, tmp_path, output)
    assert len(result["rows"][0]["paths"]) == 2 and live.sha(first) == digest
    assert len(calls)-before == 3  # Only the second branch calls the native sampler.
    assert not (output/"progress.json").exists() and len(loads) == 2
    assert live.run(root, tmp_path, tmp_path, output) == result and len(loads) == 2
    first.write_bytes(b"corrupt")
    with pytest.raises(AssertionError):
        live.run(root, tmp_path, tmp_path, output)
