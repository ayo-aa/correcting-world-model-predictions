"""Verify gravity torques, pose-specific controls and the fitting-only replay gate."""
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

import gravity_gate as gate
import joint_gravity as gravity


def test_design_crosses_three_severities_and_all_sign_combinations():
    a = gravity.machines()
    assert a.shape == (25, 3) and len(set(map(tuple, a))) == 25
    np.testing.assert_array_equal(a[0], 1.)
    for i, level in enumerate(gravity.LEVELS):
        block = a[1+8*i:9+8*i]
        np.testing.assert_array_equal(block, 1. + level*np.asarray(gravity.SIGNS))
        np.testing.assert_array_equal(block + block[::-1], 2.)


@pytest.fixture
def arm():
    mujoco = pytest.importorskip("mujoco")
    links = "".join(f'<body name="link{i}" pos=".1 0 0" gravcomp="1">'
                    f'<joint name="j{i}" axis="0 1 0"/>'
                    '<geom type="sphere" size=".01" mass="1" contype="0" conaffinity="0"/>'
                    for i in range(1, 8))
    motors = "".join(f'<position joint="j{i}" kp="1000"/>' for i in range(1, 8))
    xml = ('<mujoco><worldbody><body name="link0" gravcomp="1">' + links +
           '<body name="attachment" gravcomp="1"><body name="g/base" pos=".1 0 0" gravcomp="1">'
           '<geom type="sphere" size=".01" mass=".5"/></body></body>' + '</body>'*8 +
           '<body name="cube" pos="0 0 2"><freejoint/><geom type="box" size=".02 .02 .02"/></body>'
           '</worldbody><actuator>' + motors + '</actuator></mujoco>')
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return NS(model=model, data=data, act_ids=np.arange(7), qpos_adr=np.arange(7))


def test_pose_recomputes_torque_without_advancing_live_state(arm):
    original = arm.model.body_gravcomp.copy()
    q = arm.data.qpos.copy()
    warm = arm.data.qacc_warmstart.copy()
    corrections = []
    for factors in gravity.machines():
        with gravity.gravity(arm, factors) as field:
            assert field.verify() < gravity.TOLERANCE_NM
            offset = field.edit()
            corrections.append(offset)
            assert arm.model.body_gravcomp[arm.model.body("cube").id] == 0.
            np.testing.assert_array_equal(arm.data.qpos, q)
            np.testing.assert_array_equal(arm.data.qacc_warmstart, warm)
            assert arm.data.time == 0.
        np.testing.assert_array_equal(arm.model.body_gravcomp, original)
    np.testing.assert_array_equal(corrections[0], np.zeros(7))
    np.testing.assert_allclose(corrections[1], -corrections[8], atol=1.e-14)
    with gravity.gravity(arm, [.5, .5, .5]) as field:
        old = field.edit()
        arm.data.qpos[0] = np.pi / 2
        # The live data's xipos is stale. The estimator must recompute this pose.
        assert np.linalg.norm(field.edit()) < 1.e-12 < np.linalg.norm(old)
        assert field.verify() <= gravity.TOLERANCE_NM


def test_independent_check_detects_wrong_support_force_and_restores_coefficients(arm):
    ordinary = arm.model.body_gravcomp.copy()
    with pytest.raises(ValueError, match="support torques"):
        with gravity.gravity(arm, [.5, .5, .5]) as field:
            field.forces.clear()
            field.verify()
    np.testing.assert_array_equal(ordinary, arm.model.body_gravcomp)
    for invalid in ([1., 1.], [1., 1., np.nan], [2., 1., 1.]):
        with pytest.raises(ValueError):
            with gravity.gravity(arm, invalid):
                pytest.fail("Invalid gravity settings reached the controller.")


@pytest.mark.parametrize("role,task", [("test", "stack_block"), ("fresh", "lift_cube"),
                                       ("fit", "cube_in_tray"), ("select", "lift_cube")])
def test_scope_fails_before_creating_a_branch(role, task, monkeypatch):
    monkeypatch.setattr(gate.replay, "_inputs", lambda *_: (dict(role=role, task=task), None, None, None, None))
    with pytest.raises(ValueError, match="fitting or selection"):
        gate.evaluate(None, None, None)


def synthetic(n):
    v = np.zeros((n, 25, 4, len(gate.KEYS)))
    v[..., gate.KEYS.index("success")] = 1.
    v[:, 1:, 1, gate.KEYS.index("success")] = 0.
    v[:, 1:, 1, gate.KEYS.index("joint_mae_mrad")] = 2.
    v[:, 1:, 1, gate.KEYS.index("pinch_mm")] = 3.
    return v


def test_pairing_keeps_every_setting_for_a_layout_and_native_is_a_single_reference():
    values = synthetic(6)
    tasks = np.repeat(["a", "b"], 3)
    baseline = gate.summarize(values, tasks, draws=120)
    assert baseline["cells"] == 144 and baseline["methods"]["native"]["successes"] == 144
    assert baseline["methods"]["gravity_oracle"]["rescues"] == 144
    assert baseline["paired"]["oracle_gain"]["interval"] == pytest.approx([1., 1.])
    assert baseline["paired"]["joint_reduction_mrad"]["mean"] == pytest.approx(2.)
    assert baseline["paired"]["pinch_reduction_mm"]["mean"] == pytest.approx(3.)
    values[0, 1:, 1, 0] = 1.
    after = gate.summarize(values, tasks, draws=1000)
    assert after["paired"]["native_loss"]["mean"] == pytest.approx(5/6)
    assert after["paired"]["native_loss"]["interval"][0] <= 2/3 + 1.e-12
    values[0, 2, 0, 0] = 0.
    with pytest.raises(AssertionError):
        gate.summarize(values, tasks)


def test_gate_uses_fitting_evidence_and_reports_selection_separately(tmp_path):
    rows = []
    for role, task, valid in [("fit", "lift_cube", True), ("select", "cube_in_tray", False)]:
        path = tmp_path / f"{role}.npz"
        row = dict(scene=len(rows), task=task, role=role, source="src", panel="panel", deadline=151, file=path.name)
        values = synthetic(1)[0] * valid
        np.savez(path, **{k: v for k, v in row.items() if k != "file"}, methods=gate.METHODS,
                 fields=gate.KEYS, machines=gravity.machines(), values=values)
        rows.append(dict(**row, sha=gate.sha(path)))
    report, result = gate.report(tmp_path, rows)
    assert result["passed"] and report["select"]["paired"]["oracle_gain"]["mean"] == 0.
    assert report["fit"]["paired"]["oracle_gain"]["mean"] == 1.
    path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="artifact"):
        gate.report(tmp_path, rows)


@pytest.mark.skipif(not os.environ.get("AUDIT_ROOT"), reason="Supply the local simulator configuration and assets.")
def test_full_gravity_experiment_on_synthetic_lift_commands(tmp_path):
    from praxis_sim.config import SimConfig, from_dict
    from praxis_sim.env import SimEnv
    from praxis_sim.robot import pose7_to_pos_rot, pos_rot_to_pose12
    import contact_panel
    path = Path(os.environ["AUDIT_ROOT"]) / "runs/option-b-capture-v2/settings.json"
    assert gate.sha(path) == gate.replay.SETTINGS_SHA
    cfg = from_dict(SimConfig, json.loads(path.read_text())["config"])
    cfg.task.name = "lift_cube"
    cfg.task.time_limit_s = 2.2
    cfg.scene.download = False
    cfg.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    spec = cfg.env_config()
    spec.render = False
    with SimEnv(spec) as env:
        source, panel = tmp_path / "source.npz", tmp_path / "panel.npz"
        obs = env.reset(0)
        home = pos_rot_to_pose12(*pose7_to_pos_rot(obs.ee_pose))
        u = np.tile(np.r_[home, 0.], (33, 1)).astype(np.float32)
        u[21:, 0] += np.linspace(0., .03, 12)
        q, v = [env.data.qpos.copy()], [env.data.qvel.copy()]
        for cmd in u:
            env.step(cmd[:12], float(cmd[12]))
            q.append(env.data.qpos.copy())
            v.append(env.data.qvel.copy())
        meta = dict(task=env.task.name, scene=0, role="fit", method="native", world=0,
                    prompt=env.prompt, summary=env.summary())
        np.savez(source, metadata=json.dumps(meta), original=u, physical=u, trace=[(21, 0)], qpos=q, qvel=v)
        np.savez(panel, **contact_panel.build(env, source))
        data, row = gate.evaluate(env, source, panel)
    np.savez_compressed(tmp_path / "trial.npz", **data)
    with np.load(tmp_path / "trial.npz", allow_pickle=False) as f:
        assert all(f[k].dtype != object for k in f.files)
        assert str(f["source_file"]) == row["file"]
    assert row["branches"] == 73 and row["nominal_verified"] and row["torque_checks"] == 96
    assert row["max_error_nm"] < gravity.TOLERANCE_NM and data["observed"].shape == (25, 4, 13, 7)
    np.testing.assert_array_equal(data["oracle_edit"][:, 0], data["fixed_edit"])
    assert np.any(data["oracle_edit"][:, 1:] != data["fixed_edit"][:, None])
    values = data["values"]
    assert values.shape == (25, 4, len(gate.KEYS))
    errors = values[1:, :, gate.KEYS.index("pinch_mm")].mean(0)
    assert errors[0] == 0. and errors[2] < errors[1]
