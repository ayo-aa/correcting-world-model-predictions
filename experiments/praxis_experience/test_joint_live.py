"""Test causal servo edits, native replanning and interrupted runs on a deterministic CPU rig."""
import json
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

import joint_live as live
from test_cpu_live_device import runtime, Session
from test_joint_response import DummyArm


def schedule_file(tmp_path, methods=("original", "source", "local_physical"), machine=1):
    common = dict(scene=51290, task="lift_cube", machine=machine)
    rows = [dict(common, method=m, **({"theta": live.machines("test")[machine].tolist()} if m == "source" else {}))
            for m in methods]
    path = tmp_path / "schedule.json"
    path.write_text(json.dumps(dict(rows=rows)))
    return path


def test_schedule_keeps_pairs_together_and_validates_theta(tmp_path):
    path = schedule_file(tmp_path)
    rows = json.loads(path.read_text())["rows"]
    rows.insert(1, dict(rows[0], scene=51291))
    path.write_text(json.dumps(rows))
    assert [r["index"] for r in live.schedule(path, 0, 2)] == [0, 2, 3]
    assert [r["index"] for r in live.schedule(path, 1, 2)] == [1]
    for change in (dict(method="local", theta=live.ZERO.tolist()), dict(machine=25),
                   dict(method="source", theta=[0.]), dict(method="foreign"), dict(theta=np.ones((2, 7)).tolist())):
        path.write_text(json.dumps([dict(rows[0], **change)]))
        with pytest.raises(ValueError):
            live.schedule(path)


@pytest.fixture
def rig(runtime, monkeypatch, tmp_path):
    env = runtime.env
    env.hit, env.glitch = None, -1
    env.task.cfg.time_limit_s = 69 / 15
    env.task.condition = lambda data, grip: env.hit is not None and env.tick >= env.hit and env.tick != env.glitch
    arm = env.arm = DummyArm()
    arm.pinch = lambda: env.data.qpos[:3].copy()
    def observe():
        obs = env.obs()
        hit = env.hit if env.hit is not None and env.tick >= env.hit else None
        obs.status = NS(success=hit is not None, success_tick=hit)
        return obs
    def reset(scene):
        assert scene == 51290
        env.tick = 0
        env.data = arm.data = NS(qpos=np.zeros(8), qvel=np.zeros(8), xpos=np.zeros((1, 3)), contact=[])
        arm.q_cmd = np.zeros(7)
        return observe()
    def ramp(a, b):
        env.data.qpos[:7] = b + arm.model.actuator_biasprm[:7, 0] / 20.
    def step(pose, grip):
        env.tick += 1
        target = np.sin(env.tick * .15) * .002 + .01 * pose[:7]
        old = env.data.qpos.copy()
        arm.run_substeps(arm.q_cmd, target)
        arm.q_cmd = target.copy()
        env.data.qpos[-1] = grip
        env.data.qvel = env.data.qpos - old
        return observe()
    def summary():
        obs = observe()
        return dict(success=obs.status.success, success_tick=obs.status.success_tick, ticks=env.tick, bad_rows=0)
    env.reset, env.step, env.summary = reset, step, summary
    env.done = lambda: env.tick >= env.max_ticks
    arm.run_substeps = ramp
    monkeypatch.setattr(live, "initial_hash", lambda sim: "initial")
    monkeypatch.setattr(live, "SETTINGS_SHA", live.sha(tmp_path / "runs/option-b-capture-v2/settings.json"))
    monkeypatch.setitem(sys.modules, "mujoco", NS(__version__="fixture"))
    monkeypatch.delenv("SLURM_JOB_END_TIME", raising=False)
    pipe = NS(session=lambda **kw: Session(runtime.calls, **kw))
    return env, pipe, runtime


def test_replans_from_own_response_and_preserves_joint_command_spaces(rig, tmp_path):
    env, pipe, runtime = rig
    rows = live.schedule(schedule_file(tmp_path))
    memo = {}
    outcomes = [live.episode(env, pipe, row, memo, "test", observations=True) for row in rows]
    original, source, local = [item[1] for item in outcomes]
    assert [t for _, t in runtime.calls] == [0, 21, 45, 45, 45]
    assert all(out[0]["stop"] == 69 and out[0]["after"]["ticks"] == 84 for out in outcomes)
    np.testing.assert_array_equal(source["timing"][:, 2], [1, 1, 0])
    for other in (source, local):
        np.testing.assert_array_equal(original["request"][:45], other["request"][:45])
        np.testing.assert_array_equal(original["qpos"][:22], other["qpos"][:22])
        np.testing.assert_array_equal(original["prefix"][:2], other["prefix"][:2])
        assert other["prefix"][2] != original["prefix"][2]
        assert np.any(original["request"][45:] != other["request"][45:])
        np.testing.assert_array_equal(other["request"][69:], np.repeat(other["request"][68:69], 15, axis=0))
        np.testing.assert_array_equal(other["issued"][:, 0], other["joint"][:-1] + other["edit"])
        np.testing.assert_array_equal(other["issued"][:, 1], other["joint"][1:] + other["edit"])
        np.testing.assert_array_equal(other["observed"], other["qpos"][:, :7])
    np.testing.assert_array_equal(local["qpos"][:34], original["qpos"][:34])
    assert not original["edit"].any() and not source["edit"][:21].any() and source["edit"][21:].any()
    assert not local["edit"][:33].any() and local["edit"][33:].any()
    assert local["local_input"].shape == (13, 7)
    np.testing.assert_array_equal(local["local_input"][0], original["observed"][21])
    assert np.any(local["local_input"][1:] != original["observed"][22:34])
    np.testing.assert_array_equal(env.arm.model.actuator_biasprm, np.tile([0., -20., -2.], (8, 1)))
    for meta, data in outcomes:
        for k, keys in enumerate(meta["observation_keys"]):
            obs = {name: data[f"obs_{k:03d}_{j}"] for j, name in enumerate(keys)}
            assert live.observation_hash(obs, env.prompt, meta["seed"] + k) == data["inputs"][k]


@pytest.mark.parametrize("hit,stop,confirmed,late,later", [(33, 48, True, False, -1),
                          (65, 69, True, True, -1), (74, 69, False, False, 74), (None, 69, False, False, -1)])
def test_deadline_and_continuous_retention_keep_post_clock_hits_separate(
        rig, tmp_path, hit, stop, confirmed, late, later):
    env, pipe, _ = rig
    env.hit = hit
    env.glitch = hit + 1 if hit else -1
    row = live.schedule(schedule_file(tmp_path))[0]
    meta, data = live.episode(env, pipe, row, {}, "test")
    assert meta["stop"] == stop and meta["confirmed"] == confirmed and meta["late"] == late
    assert meta["extension_first_hit_tick"] == later and not meta["continuous"]
    assert len(data["request"]) == stop + 15 and len(data["success"]) == stop + 16
    assert meta["summary"]["ticks"] == stop and meta["after"]["ticks"] == stop + 15


def test_resumed_session_reencodes_only_matching_histories(rig, tmp_path):
    env, pipe, runtime = rig
    row = live.schedule(schedule_file(tmp_path))[1]
    checkpoint = tmp_path / "pending.npz"
    native = live.episode(env, pipe, row, {}, "test", checkpoint=checkpoint)
    assert len(runtime.calls) == 3
    repeated = live.episode(env, pipe, row, {}, "test", checkpoint=checkpoint)
    assert len(runtime.calls) == 3 and repeated[1]["timing"][:, 2].all()
    for key in ("request", "qpos", "edit", "issued", "joint", "observed", "checks", "prefix"):
        np.testing.assert_array_equal(native[1][key], repeated[1][key])
    with pytest.raises(ValueError, match="identity"):
        live.episode(env, pipe, row, {}, "different", checkpoint=checkpoint)
    with np.load(checkpoint, allow_pickle=False) as z:
        altered = dict(z)
    altered["checks"][1] = "changed"
    np.savez_compressed(checkpoint, **altered)
    with pytest.raises(ValueError, match="physical trajectory"):
        live.episode(env, pipe, row, {}, "test", checkpoint=checkpoint)


def test_cpu_loader_complete_manifest_and_tamper_detection(rig, tmp_path):
    _, _, runtime = rig
    path = schedule_file(tmp_path)
    report = live.run(tmp_path, path, "cpu-episode", observations=True)
    out = tmp_path / "runs/cpu-episode"
    assert report == json.loads((out / "complete.json").read_text())
    assert len(set(r["prefix21"] for r in report["rows"])) == 1
    assert runtime.events.count("load") == 1
    assert live.run(tmp_path, path, "cpu-episode", observations=True) == report
    assert runtime.events.count("load") == 1
    with pytest.raises(ValueError, match="changed"):
        live.run(tmp_path, path, "cpu-episode", noise=.002, observations=True)
    (out / report["rows"][0]["file"]).write_bytes(b"tamper")
    with pytest.raises(ValueError, match="archived"):
        live.run(tmp_path, path, "cpu-episode", observations=True)


def test_gru_uses_only_a_complete_thirteen_state_window(rig, tmp_path):
    import joint_model
    import torch
    env, pipe, _ = rig
    row = live.schedule(schedule_file(tmp_path, ("local_gru",)))[0]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(450)
        networks = [joint_model.Observer().eval()]
        meta, data = live.episode(env, pipe, row, {}, "test", networks=networks)
    expected = joint_model.infer(networks, data["joint"][21:34], data["local_input"])
    np.testing.assert_array_equal(expected, data["theta"])
    assert meta["active_from"] == meta["first_change"] == 33
    assert not data["edit"][:33].any()


def test_interruption_after_a_single_call_restores_the_native_prefix(rig, tmp_path, monkeypatch):
    env, pipe, runtime = rig
    row = live.schedule(schedule_file(tmp_path))[0]
    checkpoint = tmp_path / "pending.npz"
    with monkeypatch.context() as m:
        clock = iter((0., 2.))
        m.setattr(live, "time", NS(time=lambda: next(clock), monotonic=live.time.monotonic))
        assert live.episode(env, pipe, row, {}, "test", checkpoint=checkpoint, end=1.) is None
    with np.load(checkpoint, allow_pickle=False) as state:
        assert len(state["prefix"]) == 1
    meta, data = live.episode(env, pipe, row, {}, "test", checkpoint=checkpoint)
    assert meta["stop"] == 69 and len(runtime.calls) == 3
    np.testing.assert_array_equal(data["timing"][:, 2], [1., 0., 0.])
