"""Check the deadline replay, continuous filtering and delayed confirmation with synthetic trials."""
from contextlib import nullcontext
import json
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

import drive_followup as follow
from test_drive_trials import box
from test_timing_replay import episode, Sim


def test_final_request_drains_the_delay_queue_and_continues_the_filter():
    u = np.zeros((42, 13))
    u[:, 0] = np.arange(len(u))
    u[:, 12] = .2
    plan = u[21:].copy()
    plan[-1, 12] = 1.
    for d in follow.DELAYS:
        for r, rates in enumerate(follow.REGIMES):
            original, extra = follow._delivery(u, plan, d, r)
            np.testing.assert_array_equal(original, follow.drive._delivery(u, plan, d, r))
            np.testing.assert_array_equal(extra[:, 0], np.minimum(np.arange(42 - d, 57 - d), 41))
            x = original[-1, 12]
            for command in extra:
                x = follow.drive.drive_response.response(x, 1., rates)
                assert command[12] == x
    assert original[-1, 12] < extra[0, 12] < extra[-1, 12] < 1.


def simulation(history, limit):
    sim = Sim()
    sim.reset(0)
    sim.max_ticks = limit
    sim.done = lambda: sim.tick >= sim.max_ticks
    status = sim.task.status
    for g in history:
        sim.step(np.zeros(12), g)
    predicate = np.r_[False, np.asarray(history) >= .5]
    branch = follow.drive._outcome(status.success_tick, predicate)
    branch["conditions"] = predicate[1:]
    return sim, predicate[:1], branch


def extra(closure):
    commands = np.zeros((15, 13))
    commands[:, 12] = closure
    return commands


def test_post_deadline_first_hit_never_receives_official_credit():
    sim, prefix, branch = simulation([0.] * 39, 41)
    extended = extra(1.)
    extended[:2, 12] = 0.
    out, refused = follow._follow(sim, prefix, branch, extended)
    assert refused is None and out["extension_first_hit_tick"] == 42
    assert out["extension_first_hit"] and out["success_tick"] == -1
    assert not any(out[k] for k in ("success", "available", "confirmed", "continuous", "late"))
    np.testing.assert_array_equal(out["done"], np.arange(39, 55) >= 41)
    np.testing.assert_array_equal(out["task_ticks"], np.arange(39, 55))


def test_followup_starts_at_first_hit_and_keeps_existing_checks():
    for age in (0, 4, 14, 15, 16):
        sim, prefix, branch = simulation([0.] * 29 + [1.] * (age + 1), 30 + age)
        extended = extra(1.)
        extended[14, 12] = 0.
        out, refused = follow._follow(sim, prefix, branch, extended)
        assert refused is None and out["success_tick"] == 30 and out["available"]
        assert out["late"] == (age < 15) and out["confirmed"] == (age > 0)
        assert out["continuous"] == (age > 0) and out["extension_first_hit_tick"] == -1
    sim, prefix, branch = simulation([0.] * 36 + [1., 0., 1.], 39)
    out, _ = follow._follow(sim, prefix, branch, extra(1.))
    assert out["confirmed"] and not out["continuous"] and not out["followup_condition"][1]


def test_refusal_masks_the_suffix_and_preserves_the_original_hit():
    sim, prefix, branch = simulation([0.] * 36 + [1.] * 4, 44)
    step = sim.step

    def limited(*args):
        if sim.done():
            raise RuntimeError("Time limit reached.")
        return step(*args)

    sim.step = limited
    out, refused = follow._follow(sim, prefix, branch, extra(1.))
    assert refused == dict(tick=45, reason="RuntimeError Time limit reached.")
    assert out["success"] and out["late"] and not out["available"]
    assert out["extension_steps"] == 4 and not out["confirmed"]
    np.testing.assert_array_equal(out["extension_valid"], np.arange(15) < 4)
    np.testing.assert_array_equal(out["followup_valid"], np.arange(16) < 8)
    sim, prefix, branch = simulation([0.] * 40, 60)
    sim.step = lambda *args: (_ for _ in ()).throw(RuntimeError("Physics error."))
    with pytest.raises(RuntimeError, match="Physics"):
        follow._follow(sim, prefix, branch, extra(1.))


@pytest.fixture
def archive(episode, box, tmp_path, monkeypatch):
    sim, src, sample = episode(43)
    sim.max_ticks = 43
    sim.done = lambda: sim.tick >= sim.max_ticks
    cfg = NS(task=NS(), scene=NS(), env_config=lambda: NS())
    monkeypatch.setitem(sys.modules, "praxis_sim.config", NS(SimConfig=object, from_dict=lambda *_: cfg))
    monkeypatch.setitem(sys.modules, "praxis_sim.env", NS(SimEnv=lambda spec: nullcontext(sim)))
    monkeypatch.setitem(sys.modules, "mujoco", NS(__version__="fixture"))
    monkeypatch.delenv("SLURM_JOB_GPUS", raising=False)
    monkeypatch.setenv("PRAXIS_SIM_CACHE", str(tmp_path))
    settings = tmp_path / "option-b-capture-v2/settings.json"
    settings.parent.mkdir()
    settings.write_text(json.dumps({"config": {}}))
    for mod in (follow.replay, follow.drive):
        monkeypatch.setattr(mod, "SETTINGS_SHA", follow.sha(settings))
    for directory in ("contact-scenes-v1", "contact-fit-v1"):
        folder = tmp_path / directory
        folder.mkdir()
        (folder / "complete.json").write_text("{}")
    monkeypatch.setattr(follow.replay, "_jobs", lambda *_: [(src, sample)])
    for delay in follow.DELAYS:
        dest = tmp_path / f"drive-fit-{delay}-v1"
        follow.drive.run(tmp_path, "contact-fit-v1", dest, delay, [2, 0, 3, 1], 1)
    return tmp_path


def test_replays_all_saved_fields_and_preserves_every_original_hit(archive):
    dest = archive / "result"
    info = follow.run(archive, "contact-fit-v1", dest, 1)
    assert info["nominal_verified"] == 1 and info["branches"] == 156
    assert info["extension_steps"] == 15 * 156 and info["blocked"] == info["missing"] == 0
    assert info["done_at_deadline"] == 156 and len(info["parents"]) == 3
    final = follow.load_followup(dest)
    baseline = follow.score.load_trials([archive / folder for folder in info["parents"]])
    assert final["success"].shape == (1, 12, 13)
    assert final["success_tick"][0, 0, 0] == 31
    for key in ("role", "scene", "task", "success", "late"):
        np.testing.assert_array_equal(final[key], baseline[key])
    assert final["confirmed"][0, 0, 0] and final["continuous"][0, 0, 0]
    assert baseline["late"][0, 0, 0] and not baseline["confirmed"][0, 0, 0]
    path = dest / info["rows"][0]["file"]
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["task_ticks"][0, 0], np.arange(43, 59))
        assert data["followup_valid"][0, 0].all()
        assert data["delivered_arm_extension"].shape == (12, 15, 12)
        assert data["delivered_grip_extension"].shape == (12, 13, 15)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="artifact"):
        follow.load_followup(dest)


def test_rehashed_measurement_mismatch_fails_before_completion(archive):
    path = archive / "drive-fit-0-v1/complete.json"
    manifest = json.loads(path.read_text())
    row = manifest["rows"][0]
    src = path.parent / row["file"]
    with np.load(src, allow_pickle=False) as f:
        data = dict(f)
    data["success_tick"][0, 0] += 1
    np.savez_compressed(src, **data)
    row["sha"] = follow.sha(src)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Deadline mismatch.*success_tick"):
        follow.run(archive, "contact-fit-v1", archive / "broken", 1)
    assert not (archive / "broken/complete.json").exists()


def test_additional_panels_fail_before_loading_sources(tmp_path):
    with pytest.raises(ValueError, match="frozen"):
        follow.run(tmp_path, "unknown-panel", tmp_path / "out", 1)
