"""Verify the separation between force saturation, update timing and position clipping."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

import joint_force_audit as audit


def synthetic(raw_value=0., position_value=0., steps=2):
    raw = np.zeros((steps, 7))
    raw[:, 0] = raw_value
    position = np.zeros_like(raw)
    position[:, 0] = position_value
    basis = np.zeros((steps, 3, 15))
    basis[:, 2, 0] = np.arange(1, steps+1)
    basis[:, 2, 7] = .03
    gain = np.ones(7)*1000.
    limits = np.tile([-1., 1.], (7, 1))
    controls = limits*4
    return [raw, raw.clip(-1., 1.), position, basis, gain, limits, controls]


def test_unlimited_torque_leaves_only_the_held_pose_error():
    values, error = audit.moments(*synthetic(), n=2)
    assert error == 0.
    # At severity .25 the missing arm torque is .25 followed by .50 Nm.
    arm = dict(zip(audit.ERRORS, values["arm_mse_nm2"][0, :, 0], strict=True))
    assert arm["missing"] == pytest.approx((.25**2 + .50**2)/2)
    assert arm["timing_only"] == arm["tick_residual"] == pytest.approx(.25**2/2)
    assert arm["substep_residual"] == arm["force_clamp_only"] == arm["minimum"] == 0.
    assert values["finger_peak_nm"][0, 0] == pytest.approx(.03*.25)
    assert values["finger_mse_nm2"][0, 0] == pytest.approx((.03*.25)**2)
    assert not values["rates"][0].any()


def test_desired_torque_can_exceed_the_motor_limit_with_a_valid_position():
    values, _ = audit.moments(*synthetic(.9), n=2)
    e = (.15**2+.40**2)/2
    arm = dict(zip(audit.ERRORS, values["arm_mse_nm2"][0, :, 0], strict=True))
    assert arm["minimum"] == arm["force_clamp_only"] == arm["substep_residual"] == pytest.approx(e)
    assert values["rates"][0].tolist() == [0., 1., 0., 0., 0.]
    # Relief of a saturated nominal motor is feasible, yet the fixed edit can leave it saturated.
    values, _ = audit.moments(*synthetic(1.8), n=2)
    restored = values["arm_mse_nm2"][1, :, 0]
    assert restored[audit.ERRORS.index("minimum")] == 0.
    assert restored[audit.ERRORS.index("force_clamp_only")] == pytest.approx((.25**2+.5**2)/2)
    assert values["rates"][1].tolist() == [1., 0., 0., 0., 0.]


def test_control_position_clipping_is_separate_from_force_clipping():
    values, _ = audit.moments(*synthetic(position_value=4.), n=2)
    arm = dict(zip(audit.ERRORS, values["arm_mse_nm2"][0, :, 0], strict=True))
    assert arm["substep_residual"] == arm["missing"]
    assert arm["minimum"] == arm["force_clamp_only"] == 0.
    assert values["rates"][0].tolist() == [0., 0., 1., 1., 0.]
    wrong = synthetic()
    wrong[1][1, 0] = 1.e-7
    with pytest.raises(ValueError, match="nominal force"):
        audit.moments(*wrong, n=2)
    with pytest.raises(ValueError, match="Incomplete"):
        audit.moments(*synthetic(), n=3)


def test_summary_weights_each_layout_equally_and_detects_changed_moments(tmp_path):
    a = audit.moments(*synthetic(), n=2)[0]
    b = audit.moments(*synthetic(3., steps=4), n=2)[0]
    data = {k: np.stack([a[k], b[k]]) for k in a}
    rows = [dict(scene=i, state_hash=str(i), task="synthetic", steps=num, force_error_nm=0., gravity_error_nm=0.,
                 switch_position_drift=0., position_drift=0., velocity_drift=0., exact=True,
                 local_success=True, archived_success=bool(i), local_hit=3, archived_hit=3 if i else None)
            for i, num in enumerate((2, 4))]
    summary = audit.summarize(data, rows)
    assert summary["nominal_steps"] == 6
    assert summary["all"]["step_fraction"]["nominal_saturation"] == .5
    assert summary["all"]["saturation_mse_share"] == [1.] + [0.]*6
    assert summary["checks"]["success_disagreements"] == [0]
    path = tmp_path / "moments.npz"
    np.savez_compressed(path, **data, settings=audit.machines()[1:], scene=[0, 1], state_hash=["0", "1"],
                        errors=audit.ERRORS, rate_fields=audit.RATES)
    info = dict(format=audit.FORMAT, gate=audit.GATE, moments=audit.sha(path), rows=rows, summary=summary,
                programs={"joint_force_audit.py": audit.sha(Path(audit.__file__))})
    (tmp_path / "complete.json").write_text(json.dumps(info, allow_nan=False))
    assert audit.verify(tmp_path) == info
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="artifact"):
        audit.verify(tmp_path)


@pytest.mark.skipif(not os.environ.get("AUDIT_ROOT"), reason="Supply the local simulator configuration and assets.")
def test_solver_observer_replays_every_nominal_substep_and_restores_the_vendor(tmp_path):
    import mujoco
    from praxis_sim.config import SimConfig, from_dict
    from praxis_sim.env import SimEnv
    from praxis_sim.robot import pose7_to_pos_rot, pos_rot_to_pose12
    settings = Path(os.environ["AUDIT_ROOT"]) / "runs/option-b-capture-v2/settings.json"
    assert audit.sha(settings) == audit.replay.SETTINGS_SHA
    cfg = from_dict(SimConfig, json.loads(settings.read_text())["config"])
    cfg.task.name = "lift_cube"
    cfg.scene.download = False
    cfg.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    spec = cfg.env_config()
    spec.render = False
    with SimEnv(spec) as env:
        obs = env.reset(0)
        home = pos_rot_to_pose12(*pose7_to_pos_rot(obs.ee_pose))
        u = np.tile(np.r_[home, 0.], (33, 1)).astype(np.float32)
        u[21:, 0] += np.linspace(0., .03, 12)
        q, v = [env.data.qpos.copy()], [env.data.qvel.copy()]
        for cmd in u:
            env.step(cmd[:12], float(cmd[12]))
            q.append(env.data.qpos.copy())
            v.append(env.data.qvel.copy())
        meta = dict(role="fit", task=env.task.name, scene=0, prompt=env.prompt,
                    method="native", world=0, summary=env.summary())
        step = mujoco.mj_step
        arrays, row, motor = audit.observe(env, meta, u, q, v, strict=True)
        assert row["exact"] and row["steps"] == 408 and row["force_error_nm"] < 1.e-10
        assert row["gravity_error_nm"] < 1.e-10 and len(motor["joints"]) == 15
        assert arrays["finger_peak_nm"].max() > 0.
        assert arrays["arm_mse_nm2"].shape == (24, 6, 7) and mujoco.mj_step is step
        q[23][0] += .001
        with pytest.raises(ValueError, match="tick 23"):
            audit.observe(env, meta, u, q, v, strict=True)
        assert mujoco.mj_step is step
        _, other, _ = audit.observe(env, meta, u, q, v, strict=False)
        assert other["position_drift"] == pytest.approx(.001) and other["state_hash"] == row["state_hash"]
        with pytest.raises(ValueError, match="fitting episode"):
            audit.observe(env, dict(meta, role="test"), u, q, v)
