"""Verify sustained drive filters, tick alignment, simulator parity and trajectory diagnostics."""
from contextlib import nullcontext
import json
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

import drive_trials as drive
from test_timing_replay import episode


@pytest.fixture
def box(monkeypatch):
    # Reuse the small simulator's two velocity channels for a three-coordinate test vector.
    tracker = NS(velocity=np.array([0, 1, 0]), mass=.125, visible=lambda x: x[0] > .0203)
    monkeypatch.setattr(drive, "_tracker", lambda *args: tracker)
    return tracker


def test_full_tapes_keep_the_arm_and_retain_filter_state_across_command_blocks():
    u = np.zeros((61, 13), dtype=np.float32)
    u[:, :12] = np.arange(61)[:, None]
    u[27:37, 12] = .875
    u[45:, 12] = .75
    plans = drive._candidates(u)
    assert plans.shape == (13, 40, 13)
    np.testing.assert_array_equal(plans[0], u[21:])
    np.testing.assert_array_equal(plans[-1], drive.drive_control.robust(u[:21], u[21:]))
    changed = u.copy()
    changed[33:, 12] = .2
    np.testing.assert_array_equal(drive._candidates(changed)[:, :12], plans[:, :12])
    for d in drive.DELAYS:
        for r, rates in enumerate(drive.REGIMES):
            for plan in plans:
                actual = drive._delivery(u, plan, d, r)
                np.testing.assert_array_equal(actual[:, :12], u[21-d:61-d, :12])
                previous = u[20, 12]
                expected = []
                for command in plan:
                    previous = drive.drive_response.response(float(previous), command[12], rates)
                    expected.append(previous)
                np.testing.assert_array_equal(actual[:, 12], expected)
    assert drive._delivery(u, plans[0], 0, 3)[12, 12] < .875


def test_report_covers_all_regimes_and_uses_absolute_success_ticks(episode, box):
    sim, src, panel = episode(60)
    data, row = drive.evaluate(sim, src, panel, 0, [0, 1, 2, 3])
    assert row["switch"] == row["first"] == 21 and row["nominal_verified"]
    assert row["branches"] == 52 and row["steps"] == 52 * 39
    assert data["success_tick"][0, 0] == 31 and data["success"][0, 0]
    assert data["success_tick"][1, 0] == 33
    assert data["retained"][0, 0] == 1 and data["continuous_retention"][0, 0] == 1
    assert not data["late_success"][0, 0]
    for field in ("net_momentum_difference_ns", "grip_mae", "pinch_mm", "target_mm", "object_mm",
                  "target_final_mm", "target_contact_ticks", "target_both_ticks", "other_contact_ticks"):
        assert data[field].shape == (4, 13) and data[field][0, 0] == 0.
    assert data["net_momentum_difference_ns"][1, 0] == pytest.approx(box.mass * .75)
    assert data["target_mm"][1, 0] == pytest.approx(data["grip_mae"][1, 0])
    assert data["target_position"].shape == data["pinch"].shape == (4, 13, 36, 3)
    assert data["target_touch"].shape == data["target_visible"].shape == data["grip"].shape == (4, 13, 36)
    assert data["conditions"].shape == data["delivered_grip"].shape == (4, 13, 39)
    assert data["requested_grip"].shape == (13, 39)
    np.testing.assert_array_equal(data["target_position"][0, 0], data["original_target"])
    np.testing.assert_array_equal(data["pinch"][0, 0], data["original_pinch"])
    np.testing.assert_array_equal(data["grip"][0, 0], data["original_grip"])
    np.testing.assert_array_equal(data["target_visible"], data["grip"] > .3)
    np.testing.assert_array_equal(data["delivered_grip"][0, 0], data["requested_grip"][0])


def test_later_approach_changes_only_the_sampling_clock(episode, box, monkeypatch):
    sim, src, panel = episode(60)
    early, _ = drive.evaluate(sim, src, panel, 2, (3, 0))
    monkeypatch.setattr(drive.replay, "trigger", lambda z: 33)
    later, row = drive.evaluate(sim, src, panel, 2, (3, 0))
    assert row["switch"] == 21 and row["first"] == 33 and row["nominal_verified"] is None
    assert row["valid_ticks"] == 27 and row["steps"] == 26 * 39
    assert later["regimes"] == (3, 0)
    np.testing.assert_array_equal(later["valid"], np.arange(36) < 27)
    for key in ("delivered_grip", "success", "success_tick", "target_mm", "pinch_mm", "conditions"):
        np.testing.assert_array_equal(early[key], later[key])
    for key in ("target_position", "target_visible", "target_touch", "pinch", "grip"):
        np.testing.assert_array_equal(early[key][:, :, 12:], later[key][:, :, :24])
        assert not np.any(later[key][:, :, 27:])


def test_missing_approach_keeps_every_branch_and_retention_is_censored(episode, box):
    data, row = drive.evaluate(*episode(45, close=False), 4, (2,))
    assert row["first"] is None and row["branches"] == 13 and row["steps"] == 13 * 24
    assert data["first"] == -1 and not data["valid"].any()
    assert not data["success"].any() and not data["late_success"].any()
    np.testing.assert_array_equal(data["success_tick"], -1)
    np.testing.assert_array_equal(data["retained"], -1)
    data, _ = drive.evaluate(*episode(45), 0, (0,))
    assert data["late_success"][0, 0] and data["retained"][0, 0] == -1
    condition = np.ones(47, bool)
    condition[42] = False
    outcome = drive._outcome(31, condition)
    assert outcome["retained"] == 1 and outcome["continuous_retention"] == 0


def test_nominal_state_and_original_controller_are_checked(episode, box, monkeypatch):
    sim, src, panel = episode(55)
    restore = drive.replay.reset_branch

    def corrupt(sim, snapshot):
        restore(sim, snapshot)
        sim.data.qvel[0] += 1.e-15
    monkeypatch.setattr(drive.replay, "reset_branch", corrupt)
    with pytest.raises(ValueError, match="common prefix"):
        drive.evaluate(sim, src, panel, 0, (0,))
    monkeypatch.setattr(drive.replay, "reset_branch", restore)
    menu = drive.drive_control.menu

    def broken(past, request):
        values = menu(past, request)
        values[0, 0, 4, 12] = .875
        return values
    monkeypatch.setattr(drive.drive_control, "menu", broken)
    with pytest.raises(AssertionError):
        drive.evaluate(sim, src, panel, 4, (1,))


def test_camera_ray_rejects_occlusion_and_out_of_frame_points():
    mujoco = pytest.importorskip("mujoco")
    for obscured in (False, True):
        occluder = '<geom type="box" size=".1 .1 .05" pos="0 0 .5"/>' if obscured else ''
        xml = ('<mujoco><worldbody><camera name="exterior" pos="0 0 1" fovy="70"/>'
               '<body name="target"><freejoint/><geom type="box" size=".05 .05 .05" name="red" mass=".1"/>'
               '</body>' + occluder + '</worldbody></mujoco>')
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        env = NS(model=model, data=data, cfg=NS(scene=NS(image_width=512, image_height=288)))
        tracker = drive._tracker(env, model.body("target").id, model.geom("red").id)
        assert tracker.mass == pytest.approx(.1) and tracker.velocity == slice(0, 3)
        assert tracker.visible(np.zeros(3)) != obscured
        assert not tracker.visible(np.array([8., 0., 0.]))
        assert not tracker.visible(np.array([0., 0., 2.]))


@pytest.mark.parametrize("delay, regimes", [(1, [0]), (2, [3, 3]), (4, []), (4, [4]), (0, [-1])])
def test_invalid_grid_fails_before_reading_sources(delay, regimes):
    with pytest.raises(ValueError):
        drive._settings(delay, regimes)


def test_manifest_has_complete_artifact_and_ordered_conditions(episode, box, tmp_path, monkeypatch):
    sim, src, sample = episode(56)
    cfg = NS(task=NS(), scene=NS(), env_config=lambda: NS())
    monkeypatch.setitem(sys.modules, "praxis_sim.config", NS(SimConfig=object, from_dict=lambda *_: cfg))
    monkeypatch.setitem(sys.modules, "praxis_sim.env", NS(SimEnv=lambda spec: nullcontext(sim)))
    monkeypatch.setitem(sys.modules, "mujoco", NS(__version__="fixture"))
    monkeypatch.delenv("SLURM_JOB_GPUS", raising=False)
    monkeypatch.setenv("PRAXIS_SIM_CACHE", str(tmp_path))
    settings = tmp_path / "option-b-capture-v2/settings.json"
    settings.parent.mkdir()
    settings.write_text(json.dumps({"config": {}}))
    monkeypatch.setattr(drive, "SETTINGS_SHA", drive.sha(settings))
    for directory in ("contact-scenes-v1", "contact-fit-v1"):
        folder = tmp_path / directory
        folder.mkdir()
        (folder / "complete.json").write_text("{}")
    monkeypatch.setattr(drive.replay, "_jobs", lambda *_: [(src, sample)])
    out = tmp_path / "out"
    drive.run(tmp_path, "contact-fit-v1", out, 0, [2, 0], 1)
    manifest = json.loads((out / "complete.json").read_text())
    row, = manifest["rows"]
    assert manifest["regimes"] == [2, 0] and manifest["branches"] == 26
    assert manifest["nominal_verified"] == 1 and manifest["robust"] == 12
    assert manifest["candidates"][0] == [0, 0] and manifest["candidates"][12] == [-1, -1]
    assert drive.sha(out / row["file"]) == row["sha"]
    with np.load(out / row["file"], allow_pickle=False) as data:
        assert all(data[k].dtype != object for k in data.files)
        assert data["success"].shape == (2, 13)
        np.testing.assert_array_equal(data["regimes"], manifest["regimes"])
        np.testing.assert_array_equal(data["candidates"], manifest["candidates"])
        assert data["pinch_mm"][1, 0] == 0.
    assert not list(out.glob("*.partial"))
