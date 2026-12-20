"""Test paired gravity transfer using synthetic requests and measurements."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

import gravity_transfer as g


def test_assignment_keeps_same_layout_for_mismatch_and_all_estimators():
    x = np.arange(24*25*3*2*7).reshape(24, 25, 3, 2, 7)
    current = np.ones((54, 25, 3, 2, 7)) * -1
    ids = g.audit.assignment()
    mismatch = np.r_[1, np.roll(np.arange(1, 25), 1)]
    theta = g._assign(x, current, ids, mismatch)
    assert theta.shape == (54, 25, len(g.PREDICTORS), 2, 7)
    assert not theta[:, :, 0].any()
    np.testing.assert_array_equal(theta[:, :, 1:4], x[ids, np.arange(25)])
    np.testing.assert_array_equal(theta[:, :, 4:7], x[ids, mismatch])
    np.testing.assert_array_equal(theta[:, :, 7:], current)
    with pytest.raises(ValueError):
        g._assign(x, current, ids, np.arange(25))
    with pytest.raises(AssertionError):
        g._assign(x, current, ids[::-1], mismatch)


def test_sensor_reproduces_the_original_seed_stream_and_exact_initial_reading():
    y = np.zeros((24, 25, 13, 7))
    expect = np.random.default_rng(718534).normal(size=(24, 25, 1, 12, 7)) * .001
    z = g._sensor(y, 718534)
    assert not z[:, :, 0].any() and not y.any()
    np.testing.assert_array_equal(z[:, :, 1:], expect[:, :, 0])
    ref = np.zeros((24, 3, 2, 7))
    assert g._parity(ref, ref)["gru"]["offset_rad"] == 0.
    test = ref.copy()
    test[0, 1, 1, 2] = 2.e-5
    with pytest.raises(ValueError):
        g._parity(test, ref)


def test_forecasts_skip_local_calibration_and_use_tick_69_measured_position():
    rng = np.random.default_rng(302)
    u = rng.normal(size=(61, 7)) * .02
    y = rng.normal(size=(61, 7)) * .02
    d = np.full((60, 7), .002)
    theta = np.zeros((len(g.PREDICTORS), 2, 7))
    y[49:] = g.physical.predict(u[48:], y[48], theta[0])
    mae, inv, status, delta, shift = g._forecast(u, y, d, theta, np.full(7, .1))
    assert status == "distinct" and delta > 0 and shift > 0
    assert np.isnan(mae[7:, 0]).all() and np.isnan(mae[-2:, 1]).all()
    assert np.all(mae[:-2, 1] == 0.) and np.all(mae[:7, 0] > 0.)
    np.testing.assert_allclose(inv[:-2, 1], 2.)
    assert not inv[-2:].any()
    for count, label in [(60, "short"), (61, "held_or_repeated")]:
        u[48:] = u[:13]
        mae, inv, status, _, _ = g._forecast(u[:count], y[:count], d[:count-1], theta, np.full(7, .1))
        assert status == label and np.isnan(mae[:, 1]).all() and np.isnan(inv[:, 1]).all()


def test_paired_summary_preserves_all_layouts_and_masks_local_comparisons():
    n = 6
    tasks = np.repeat(["a", "b"], 3)
    second = ["short", "held_or_repeated", "distinct"] + ["distinct"]*3
    v = np.zeros((n, 25, len(g.METHODS), len(g.gate.KEYS)))
    v[:, 1:, 1, 0] = 1.
    v[0, 0, 1, 0] = 1.
    v[1, 0, 0, 0] = 1.
    e = np.ones((n, 25, len(g.METHODS), 2))
    e[:, :, 7:10, 0] = np.nan
    e[:2, :, :, 1] = np.nan
    m = e.copy()
    m[:, :, 1, :] /= 2.
    m[:, :, -2:] = np.nan
    summary = g.summarize(v, m, e, tasks, second, draws=100)
    assert summary["changed"]["cells"] == 144 and summary["ordinary"]["cells"] == 6
    assert summary["changed"]["methods"]["gru"]["forecast_69"]["cells"] == 96
    assert summary["changed"]["methods"]["local_gru"]["forecast_21"]["mae_mrad"] is None
    assert summary["paired"]["gru_vs_original"]["success"]["rescues"] == 144
    assert summary["paired"]["gru_vs_original"]["success"]["interval"] == pytest.approx([1., 1.])
    assert summary["ordinary_paired"]["gru_vs_original"]["success"]["harms"] == 1
    assert summary["paired"]["gru_vs_local_gru"]["forecast_21_reduction_mrad"] is None
    assert summary["paired"]["gru_vs_local_gru"]["forecast_69_reduction_mrad"]["mean"] == .5
    assert summary["paired"]["local_gru_vs_mixture"]["forecast_69_reduction_mrad"]["layouts"] == 4
    json.dumps(summary, allow_nan=False)
    m[0, 1, 8, 0] = 0.
    with pytest.raises(AssertionError):
        g.summarize(v, m, e, tasks, second, draws=10)


def test_stages_seal_estimates_before_next_stage_checks_identity_and_uses_commands(tmp_path, monkeypatch):
    practice, prepared, out = (tmp_path / k for k in ("practice", "prepared", "out"))
    for name in ("contact-practice-v1", "contact-test-v1", "contact-scenes-v1"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "complete.json").write_text("{}")
    record = dict(models="model", seed=718533, local_noise_seed=718536,
                  mismatch=np.r_[1, np.roll(np.arange(1, 25), 1)].tolist())
    for name, role in (("sources", "practice"), ("targets", "test")):
        record[name] = [s for r, _, s in g.replay.plan() if role == r]
    monkeypatch.setattr(g, "_lock", lambda base: (record, np.zeros((24, 3, 2, 7))))
    monkeypatch.setattr(g, "_jobs", lambda runs, role: [(s, t) for r, t, s in g.replay.plan() if role == r])
    monkeypatch.setattr(g, "_estimate", lambda base, u, z: (np.zeros((len(u), 25, 3, 2, 7)), {}))
    monkeypatch.setattr(g, "_measure_worker", lambda job: (
        dict(scene=job[2], task=job[3]), np.zeros((13, 7)), np.zeros((25, 13, 7))))
    monkeypatch.setattr(g, "_trial_worker", lambda job: job[4])
    monkeypatch.setattr(g, "_report", lambda dest, rows: dict(second="ok"))
    monkeypatch.setattr(g, "_setup", lambda runs, dest, stage, workers: ({}, dict(
        format=g.FORMAT, stage=stage, role="practice" if stage == "practice" else "test",
        panel=g.sha(runs / "contact-practice-v1/complete.json"), source="source",
        programs=g.programs(), versions={}, horizon=g.H, starts=g.STARTS, settings="settings",
        machines=g.machines().tolist(), lock=g.LOCK, mixture=g.MIX)))
    a = g.practice(tmp_path, tmp_path, practice, workers=1)
    expected = g.sha(practice / "complete.json")
    assert a["measurements"] == 600 and a["noise_seed"] == 718534
    with pytest.raises(ValueError, match="Digest"):
        g.prepare(tmp_path, tmp_path, practice, prepared, "bad", workers=1)
    assert not prepared.exists()
    b = g.prepare(tmp_path, tmp_path, practice, prepared, expected, workers=1)
    assert b["measurements"] == 1350 and b["noise_seed"] == 718536 and b["practice"] == expected
    digest = g.sha(prepared / "complete.json")
    monkeypatch.setattr(g, "_trial_worker", lambda job: dict(job[4], branches=300, torque_checks=325, max_error_nm=0.))
    done = g.evaluate(tmp_path, prepared, out, digest, workers=1)
    assert done["prepared"] == digest and done["branches"] == 16200
    (prepared / "estimates.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Sealed"):
        g.evaluate(tmp_path, prepared, tmp_path / "out2", digest, workers=1)


@pytest.mark.skipif(not os.environ.get("AUDIT_ROOT"), reason="Supply local simulator configuration and assets.")
def test_full_synthetic_trajectory_preserves_prefix_and_second_motion(tmp_path):
    from praxis_sim.robot import pose7_to_pos_rot, pos_rot_to_pose12
    import contact_panel
    settings = Path(os.environ["AUDIT_ROOT"]) / "runs/option-b-capture-v2/settings.json"
    assert g.sha(settings) == g.replay.SETTINGS_SHA
    cfg = json.loads(settings.read_text())["config"]
    src, panel = tmp_path / "source.npz", tmp_path / "panel.npz"
    with g._env(cfg, "lift_cube") as env:
        obs = env.reset(0)
        home = pos_rot_to_pose12(*pose7_to_pos_rot(obs.ee_pose))
        u = np.tile(np.r_[home, 0.], (81, 1)).astype(np.float32)
        u[21:, 0] += np.linspace(0., .03, 60)
        u[69:, 1] += np.linspace(0., .04, 12)
        q, v = [env.data.qpos.copy()], [env.data.qvel.copy()]
        for cmd in u:
            env.step(cmd[:12], float(cmd[12]))
            q.append(env.data.qpos.copy())
            v.append(env.data.qvel.copy())
        meta = dict(task=env.task.name, scene=0, role="test", method="native", world=0,
                    prompt=env.prompt, summary=env.summary())
        np.savez(src, metadata=json.dumps(meta), original=u, physical=u,
                 trace=[(t, 0) for t in range(21, 81, 12)], qpos=q, qvel=v)
        np.savez(panel, **contact_panel.build(env, src))
        row = dict(scene=0, role="test", task="lift_cube", source=g.sha(src), panel=g.sha(panel), file=src.name)
        command, observed, worst = g.measure(env, src, panel, row)
    assert worst < g.TOLERANCE_NM
    theta = np.zeros((25, len(g.PREDICTORS), 2, 7))
    theta[:, 1:, 0, :] = .001
    with g._env(cfg, "lift_cube") as env:
        data, out = g.trial(env, src, panel, row, command, observed, theta)
    assert out["branches"] == 25*len(g.METHODS) and out["second"] == "distinct"
    assert out["nominal_verified"] and out["deadline"] == 81 and out["torque_checks"] == 325
    np.testing.assert_array_equal(data["observed"][:, :13], observed)
    assert np.all(data["forecast_valid"][:, :7, 0]) and not data["forecast_valid"][:, 7:, 0].any()
    assert np.all(data["forecast_valid"][:, :10, 1]) and np.any(data["demand"][1:, 1:] != data["demand"][1:, :1])
    assert np.all(data["values"][0, 7:10, g.gate.KEYS.index("early_joint_mae_mrad")] == 0.)
    assert np.all(data["values"][0, 7:10, g.gate.KEYS.index("joint_mae_mrad")] > 0.)
