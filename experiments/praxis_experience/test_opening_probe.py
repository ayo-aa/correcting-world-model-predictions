"""CPU-only fixtures for the common-state calibration collector."""
from copy import deepcopy
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

import opening_probe as p


def commands(n=40):
    a = np.zeros((n, 13), np.float64)
    a[:, :3] = np.arange(n)[:, None]*np.array([.001123456789, .002, .003])
    a[:, 3:12] = np.eye(3).reshape(9)
    a[:, 12] = .04 + .003*np.arange(n)
    return a


def test_menu_uses_one_state_and_has_both_response_directions():
    original = commands()
    past, proposed = original[15:21], original[21:33]
    before = original.copy()
    a = p.menu(past, proposed)
    assert a.shape == (5, 12, 13) and a.dtype == np.float64
    np.testing.assert_array_equal(a[0], proposed)
    np.testing.assert_array_equal(a[:4, :, :12], np.broadcast_to(proposed[:, :12], (4, 12, 12)))
    np.testing.assert_array_equal(a[4, :, :12], np.broadcast_to(past[-1, :12], (12, 12)))
    np.testing.assert_array_equal(a[1, :, 12], [1]*6+[0]*6)
    np.testing.assert_array_equal(a[3, :, 12], [1]*3+[0]*3+[1]*3+[0]*3)
    assert a[2, 5, 12] == pytest.approx(past[-1, 12]+.35)
    assert a[2, -1, 12] == past[-1, 12]
    np.testing.assert_array_equal(original, before)


@pytest.mark.parametrize("start", [0., .8, 1., -1., 2.])
def test_triangle_respects_starting_command_and_saturation(start):
    u = commands(); u[20, 12] = start
    a = p.menu(u[15:21], u[21:33])
    assert np.all((a[1:, :, 12] >= 0.) & (a[1:, :, 12] <= 1.))
    assert a[2, -1, 12] == np.clip(start, 0., 1.)


@pytest.mark.parametrize("d", p.DELAYS)
@pytest.mark.parametrize("rates", p.REGIMES)
def test_transmission_keeps_arm_and_finger_interventions_separate(d, rates):
    u = commands(); past = u[15:21]; request = p.menu(past, u[21:33])[1]
    actual = p.transmit(past, request, d, rates)
    np.testing.assert_array_equal(actual[:, :12], u[21-d:33-d, :12])
    assert actual.dtype == np.float64
    expected = past[-1, 12]
    for value, row in zip(request[:, 12], actual, strict=True):
        rate = rates[0] if value >= expected else rates[1]
        expected = value if rate == 1. else expected+rate*(value-expected)
        assert row[12] == expected


class FakeEnv:
    def __init__(self):
        self.model = NS(body_mass=np.array([1.]), body_inertia=np.ones((1, 3)),
                        geom_friction=np.ones((5, 3)), geom_priority=np.array([2, 2, 2, 2, 0]),
                        geom_size=np.full((5, 3), .02), body=lambda name: NS(id=0), geom=lambda name: NS(id=4))
        self.data = NS(qpos=np.zeros(13), qvel=np.zeros(13), xpos=np.array([[.3, .2, .02]]), contact=[])
        self.arm = NS(q_cmd=np.zeros(12), grip_cmd=0., ik_misses=0, bad_rows=0,
                      pinch=lambda: self.data.qpos[:3].copy())
        self.task = NS(name="lift_cube", _pad_ids={0: "left0", 1: "left1", 2: "right0", 3: "right1"},
                       condition=lambda data, grip: grip > .9)
        self.prompt = "lift the cube"
        self.reset(41000)

    def observation(self):
        return NS(ee_pose=np.r_[self.data.qpos[:3], 1., 0., 0., 0.].astype(np.float32),
                  grip=float(self.data.qpos[12]), status=self.task.status, tick=self.tick_count)

    def reset(self, scene):
        self.tick_count = 0
        self.data.qpos[:] = 0.; self.data.qvel[:] = 0.
        self.arm.q_cmd[:] = 0.; self.arm.grip_cmd = 0.
        self.arm.ik_misses = self.arm.bad_rows = 0
        self.task.status = NS(success=False, failed=False)
        return self.observation()

    def step(self, arm, grip):
        target = np.r_[arm, np.clip(grip, 0., 1.)]
        old = self.data.qpos.copy()
        self.data.qpos[:] = .5*(old+target)
        self.data.qvel[:] = self.data.qpos-old
        self.arm.q_cmd[:] = arm; self.arm.grip_cmd = float(np.clip(grip, 0., 1.))
        self.tick_count += 1
        self.task.status.success |= bool(self.data.qpos[12] > .9)
        return self.observation()


def integration(env):
    return np.r_[env.data.qpos, env.data.qvel, env.arm.q_cmd, env.arm.grip_cmd]


def snapshot(env):
    return (integration(env), env.tick_count, deepcopy(env.task.status), env.arm.ik_misses, env.arm.bad_rows), {}


def restore(env, record):
    state, env.tick_count, status, env.arm.ik_misses, env.arm.bad_rows = record[0]
    env.data.qpos[:] = state[:13]; env.data.qvel[:] = state[13:26]
    env.arm.q_cmd[:] = state[26:38]; env.arm.grip_cmd = state[-1]
    env.task.status = deepcopy(status)


@pytest.fixture
def synthetic_scene(monkeypatch):
    env = FakeEnv()
    u = commands()
    q, v, h, x, touch = [], [], [], [], []
    obs = env.reset(41000)
    for tick in range(len(u)+1):
        q.append(env.data.qpos.copy()); v.append(env.data.qvel.copy())
        hi, xi = p.sensors(env, obs, [0])
        h.append(hi); x.append(xi); touch.append(np.zeros(1, np.uint8))
        if tick < len(u): obs = env.step(u[tick, :12], float(u[tick, 12]))
    h, x, touch = map(np.asarray, (h, x, touch))
    meta = dict(role="fit", scene=41000, task="lift_cube", prompt=env.prompt)
    panel = dict(source=np.array("digest:source"), task=np.array("lift_cube"), scene=np.array(41000),
                 settings=np.array(p.LEVELS), menu=np.array(p.CONTACT_LABELS), tick=np.array([21]),
                 past=u[None, 15:21], prior_hand=h[None, 15:22].astype("f4"),
                 prior_obj=x[None, 15:22].astype("f4"), requested=np.repeat(u[None, None, 21:33], 6, axis=1),
                 touch0=touch[None, 21], already=np.array([False]), size=np.full((1, 3), .02),
                 hand=np.broadcast_to(h[22:34], (1, 3, 6, 12, 11)).astype("f4"),
                 obj=np.broadcast_to(x[22:34], (1, 3, 6, 12, 1, 3)).astype("f4"),
                 touch=np.zeros((1, 3, 6, 12, 1), np.uint8), flags=np.zeros((1, 3, 6, 5), bool))
    monkeypatch.setattr(p, "source_history", lambda src: (deepcopy(meta), u.copy(), [21], (np.asarray(q), np.asarray(v))))
    monkeypatch.setattr(p, "sha", lambda path: "digest:"+path.name)
    monkeypatch.setattr(p, "names_for", lambda env: ["cube"])
    monkeypatch.setattr(p, "snapshot", snapshot)
    monkeypatch.setattr(p, "reset_branch", restore)
    monkeypatch.setattr(p, "initial_state", integration)
    class Bundle(dict):
        def __enter__(self): return self
        def __exit__(self, *args): return None
    monkeypatch.setattr(p.np, "load", lambda *args, **kwargs: Bundle(deepcopy(panel)))
    return env, panel, u


def test_every_branch_uses_identical_integration_state_and_unmodified_physics(synthetic_scene):
    env, _, u = synthetic_scene
    info, data = p.evaluate(env, Path("source"), Path("panel"))
    assert info["verified"] and not info["initial_contact"] and info["checked"] == 0
    assert data["hand"].shape == (3, 4, 5, 12, 11)
    assert data["qpos"].shape == (3, 4, 5, 13, 13)
    assert len(np.unique(data["start_sha"])) == 1
    np.testing.assert_array_equal(data["past"], u[15:21])
    np.testing.assert_array_equal(data["model_body_mass"], [1.])
    assert data["obj"].shape[-2] == p.K
    assert not data["obj"][..., 1:, :].any()
    assert data["mask"].sum() == 1
    # Slower opening leaves a distinct delivered command after the open step.
    assert data["executed"][0, 2, 1, 6, 12] > data["executed"][0, 0, 1, 6, 12]


def test_nominal_panel_mismatch_rejects_collection(synthetic_scene):
    env, panel, _ = synthetic_scene
    panel["hand"][0, 0, 0, 0, 0] += .01
    with pytest.raises(AssertionError):
        p.evaluate(env, Path("source"), Path("panel"))


def test_inertial_mutation_between_branches_is_detected(synthetic_scene, monkeypatch):
    env, _, _ = synthetic_scene
    original = p.execute
    def mutating(*args):
        result = original(*args)
        env.model.body_mass[0] *= 2.
        return result
    monkeypatch.setattr(p, "execute", mutating)
    with pytest.raises(AssertionError):
        p.evaluate(env, Path("source"), Path("panel"))


def test_wrong_reset_state_is_detected(synthetic_scene, monkeypatch):
    env, _, _ = synthetic_scene
    def incorrect(*args):
        restore(*args)
        env.data.qvel[0] += .01
    monkeypatch.setattr(p, "reset_branch", incorrect)
    with pytest.raises(AssertionError):
        p.evaluate(env, Path("source"), Path("panel"))


def test_resume_validates_saved_identity_protocol_and_commands(synthetic_scene, monkeypatch):
    env, _, _ = synthetic_scene
    info, data = p.evaluate(env, Path("source"), Path("panel"))
    protocol = {"format": "fixture", "part": 0}
    info["protocol"] = protocol
    entry = dict(role="fit", scene=41000, task="lift_cube", sha="digest:source", panel_sha="digest:panel")
    class Bundle(dict):
        def __enter__(self): return self
        def __exit__(self, *args): return None
        @property
        def files(self): return list(self)
    monkeypatch.setattr(p.np, "load", lambda *args, **kwargs: Bundle(metadata=json.dumps(info), **data))
    assert p.record(Path("output"), entry, protocol)["scene"] == 41000
    with pytest.raises(AssertionError):
        p.record(Path("output"), dict(entry, scene=41001), protocol)
    with pytest.raises(AssertionError):
        p.record(Path("output"), entry, dict(protocol, part=1))
    data["executed"][0, 0, 0, 0, 0] += .01
    with pytest.raises(AssertionError):
        p.record(Path("output"), entry, protocol)


@pytest.fixture
def manifests(monkeypatch):
    runs = Path("/virtual/runs")
    rows = [dict(role=r, task=t, scene=s, file=p.filename(r, t, s), sha="digest:"+p.filename(r, t, s))
            for r, t, s in p.plan()]
    docs = {str(runs/"contact-scenes-v1/complete.json"): dict(settings=p.SETTINGS_SHA, rows=rows)}
    for group, roles in (("fit", ["fit", "select"]), ("practice", ["practice"])):
        docs[str(runs/f"contact-{group}-v1/complete.json")] = dict(settings=p.SETTINGS_SHA,
            paths="digest:complete.json", training=True, roles=roles, program="digest:contact_panel.py",
            rows=[dict(file=r["file"], sha=r["sha"]) for r in rows if r["role"] in roles])
    monkeypatch.setattr(Path, "read_text", lambda path, *a, **kw: json.dumps(docs[str(path)]))
    monkeypatch.setattr(p, "sha", lambda path: "digest:"+path.name)
    return runs


@pytest.mark.parametrize("parts", [1, 4, 9, 170])
def test_all_160_training_and_practice_layouts_partition_without_overlap(manifests, parts):
    gathered = []
    for part in range(parts):
        rows, spec = p.jobs(manifests, part=part, total=parts)
        assert spec["assigned_count"] == 160 and spec["friction_multiplier"] == 1.
        gathered.extend(rows)
    assert len(gathered) == len({r["scene"] for r in gathered}) == 160
    assert {role: sum(r["role"] == role for r in gathered) for role in p.ROLES} == dict(fit=120, select=16, practice=24)


@pytest.mark.parametrize("roles", [["test"], ["fresh"], ["fit", "test"], []])
def test_forbidden_roles_are_rejected_before_any_data_access(roles):
    with pytest.raises(ValueError):
        p.jobs(Path("/nonexistent"), roles=roles)


def test_real_cpu_simulator_reset_and_replay(monkeypatch):
    """Optional local-physics fixture; archive parity is a separate strict check.

    Supply OPENING_PROBE_RUNS, OPENING_PROBE_SETTINGS and PRAXIS_SIM_CACHE.
    A locally replayed nominal prefix supplies this test's reference arrays.
    The test creates no files and never reads test or fresh layout outcomes.
    """
    if not all(os.environ.get(k) for k in ("OPENING_PROBE_RUNS", "OPENING_PROBE_SETTINGS", "PRAXIS_SIM_CACHE")):
        pytest.skip("Local simulator inputs are optional")
    from praxis_sim.config import SimConfig, from_dict
    from praxis_sim.env import SimEnv
    runs = Path(os.environ["OPENING_PROBE_RUNS"])
    src = runs/"contact-scenes-v1/fit-41000-lift_cube.npz"
    panel_path = runs/"contact-fit-v1"/src.name
    meta, commands, ticks, _ = p.source_history(src)
    load = np.load
    with load(panel_path, allow_pickle=False) as z:
        panel = dict(z)
    cfg = from_dict(SimConfig, json.loads(Path(os.environ["OPENING_PROBE_SETTINGS"]).read_text())["config"])
    cfg.task.name = "lift_cube"
    cfg.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    spec = cfg.env_config(); spec.render = False
    with SimEnv(spec) as env:
        obs = env.reset(41000)
        names = p.names_for(env)
        bodies = [env.model.body(n).id for n in names]
        geometry = {env.model.geom(n).id: i for i, n in enumerate(names)}
        pads = {int(g): 1 if "left" in n else 2 for g, n in env.task._pad_ids.items()}
        q, v, h, x, touch = [], [], [], [], []
        for tick in range(34):
            q.append(env.data.qpos.copy()); v.append(env.data.qvel.copy())
            hi, xi = p.sensors(env, obs, bodies)
            h.append(hi); x.append(xi); touch.append(p.contacts(env, pads, geometry)[0])
            if tick == 21:
                already = obs.status.success
                initial_ik, initial_bad = env.arm.ik_misses, env.arm.bad_rows
            if tick < 33:
                obs = env.step(commands[tick, :12], float(commands[tick, 12]))
        h, x, touch = map(np.asarray, (h, x, touch))
        for key, value in (("prior_hand", h[15:22]), ("prior_obj", x[15:22]), ("touch0", touch[21])):
            panel[key][0] = value
        panel["already"][0] = already
        for key, value in (("hand", h[22:34]), ("obj", x[22:34]), ("touch", touch[22:34])):
            panel[key][0, 0, 0] = value
        panel["flags"][0, 0, 0] = (obs.status.success, obs.status.failed, env.arm.ik_misses > initial_ik,
                                      env.arm.bad_rows > initial_bad, env.task.condition(env.data, obs.grip))
        monkeypatch.setattr(p, "source_history", lambda path: (meta, commands, ticks, (np.asarray(q), np.asarray(v))))
        class Bundle(dict):
            def __enter__(self): return self
            def __exit__(self, *args): return None
        monkeypatch.setattr(p.np, "load", lambda path, **kw: Bundle(panel) if path == panel_path else load(path, **kw))
        info, data = p.evaluate(env, src, panel_path)
        assert info["verified"] and data["hand"].shape == (3, 4, 5, 12, 11)
        assert not info["initial_contact"] and len(np.unique(data["start_sha"])) == 1
