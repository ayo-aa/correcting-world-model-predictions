from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

pytest.importorskip("praxis_sim")
from nndl_research.environments import TransferEnv

CHECK_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_environments.py"
checks = run_path(str(CHECK_SCRIPT))


@pytest.mark.parametrize("task", ["lift", "push", "drawer"])
def test_pass_fail_and_replay(task):
    report = checks["check"](task, 0)
    assert report["passed"], report
    assert report["positive"]["task_shortfall_m"] == 0
    assert report["negative"]["task_shortfall_m"] > 0
    assert report["positive"]["source_training_eligible"] == (task != "drawer")
    if task != "push":
        assert report["positive"]["goal_distance_m"] is None


def test_observation_time_projection_and_restore():
    env = TransferEnv("push", 1)
    try:
        pre = env.observe()
        pose, grip = next(env.scripted_chunk())
        post = env.step(pose, grip)
        assert post["time_s"] - pre["time_s"] == pytest.approx(1 / 15)
        p = pre["projection"] @ np.r_[pre["target_xyz"], 1]
        np.testing.assert_allclose(pre["target_xy_px"], p[:2] / p[2])
        assert 0 < pre["target_xy_px"][0] < env.scene.image_width
        assert 0 < pre["target_xy_px"][1] < env.scene.image_height
        assert pre["executed_visible"] is None
        env.restore()
        restored = env.observe()
        assert restored["tick"] == 0
        np.testing.assert_allclose(
            restored["target_xyz"], pre["target_xyz"], atol=1e-12
        )
    finally:
        env.close()


def test_passive_fixture_stays_closed_at_rest():
    import mujoco
    from nndl_research.environments.transfer import add_fixture

    spec = mujoco.MjSpec()
    add_fixture(spec, None, 0.03)
    model = spec.compile()
    data = mujoco.MjData(model)
    assert model.njnt == 1
    assert model.nu == 0
    np.testing.assert_allclose(model.joint("drawer_slide").axis, [-1, 0, 0])
    for _ in range(500):
        mujoco.mj_step(model, data)
    assert data.qpos[0] == pytest.approx(0, abs=1e-12)


def test_lift_motion_diagnostic_raises_during_first_chunk():
    report = checks["lift_motion_diagnostic"](0)
    assert report["command_count"] == 21
    assert report["duration_s"] == pytest.approx(1.4)
    assert report["native_lift_m"] > 0.05
    assert report["native_displacement_px"] > 10


def test_source_attempt_with_fixture_contact_is_retained_and_ineligible():
    env = TransferEnv("lift")
    try:
        start = env.staged_pinch.copy()
        end = env.data.geom_xpos[env.model.geom("drawer_front").id].copy()
        for t in np.arange(1, 22) / 21:
            env.step(env._row((1 - t) * start + t * end), 1.0)
        result = env.finish()
        assert result["fixture_contact"]
        assert not result["source_training_eligible"]
        assert result["goal_distance_m"] is None
    finally:
        env.close()


@pytest.mark.parametrize("task", ["lift", "push"])
def test_source_layout_identity_and_replay(task):
    env = TransferEnv(task, 7, scene_scheme="source-v1")
    repeated = TransferEnv(task, 7, scene_scheme="source-v1")
    legacy = TransferEnv(task, 7)
    try:
        snapshot = env.snapshot()
        assert snapshot["layout_family"] == f"{task}-source-v1-7"
        assert snapshot["layout_region"] == f"{task}-region-3"
        assert snapshot["block_xy"] == repeated.snapshot()["block_xy"]
        assert env.staging_position_error_m <= 0.002
        assert env.staging_rotation_error_deg <= 2.0
        repeated.restore(snapshot)
        trajectory = list(env.scripted_chunk())
        for a, g in trajectory:
            env.step(a, g)
            repeated.step(a, g)
        np.testing.assert_array_equal(env.data.qpos, repeated.data.qpos)
        assert repeated.finish() == env.finish()
        with pytest.raises(ValueError, match="saved scene"):
            legacy.restore(snapshot)
        old_snapshot = legacy.snapshot()
        del old_snapshot["scene_scheme"]
        legacy.restore(old_snapshot)
    finally:
        env.close()
        repeated.close()
        legacy.close()


def test_source_scene_scheme_reserves_drawer_for_transfer():
    with pytest.raises(ValueError, match="requires lift or push"):
        TransferEnv("drawer", scene_scheme="source-v1")
