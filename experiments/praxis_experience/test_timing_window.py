"""Test the twelve-tick boundary, physical feedback, exact controls and retention."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from test_timing_replay import episode
import timing_window as window


def collect(episode, *, n=60, friction=1.):
    sim, source, panel = episode(n)
    fixed = window.replay.evaluate(sim, source, panel, friction)
    data, row = window.evaluate(sim, source, panel, friction, fixed)
    return sim, source, panel, data, row, fixed


@pytest.mark.parametrize("friction", (1., .35, 1.6))
def test_all_cells_preserve_first_window_and_apply_measured_delay_at_step_thirteen(episode, friction):
    sim, source, panel, data, row, fixed = collect(episode, friction=friction)
    assert row["first"] == 21 and row["remaining"] == 39 and row["steps"] == 25 * 39
    assert row["matching_continuations"] == row["exact_diagonal"] == 5
    assert data["hand"].shape == (5, 5, 36, 11) and data["obj"].shape == (5, 5, 36, 1, 3)
    assert data["touch"].shape == (5, 5, 36, 1) and data["valid"].all()
    assert data["prior_obj"].shape == (7, 1, 3) and data["size"].shape == (1, 3)
    assert data["past"].shape == (6, 13) and data["requested"].shape == (12, 13)
    np.testing.assert_array_equal(data["estimate"], np.repeat(np.arange(5)[:, None], 5, axis=1))
    np.testing.assert_array_equal(data["errors"].argmin(-1), data["estimate"])
    np.testing.assert_array_equal(data["success12"], fixed["success12"])
    np.testing.assert_array_equal(np.diag(data["hits"]), np.diag(fixed["hits"]))
    np.testing.assert_array_equal(data["conditions"], data["conditions_full"][..., :36])
    np.testing.assert_array_equal(sim.model.geom_friction, 1.)
    with np.load(source, allow_pickle=False) as z:
        u = z["original"].astype("f4")
    with np.load(panel, allow_pickle=False) as z:
        for key in ("prior_hand", "prior_obj", "touch0", "past"):
            np.testing.assert_array_equal(data[key], z[key][0])
    np.testing.assert_array_equal(data["requested"], u[21:33])
    for delay in range(5):
        for offset in range(5):
            actual = data["physical"][delay, offset]
            np.testing.assert_array_equal(actual[:, :12], u[21-delay:57-delay, :12])
            np.testing.assert_array_equal(actual[:12, 12], u[21-offset:33-offset, 12])
            np.testing.assert_array_equal(actual[12:, 12], u[33-delay:57-delay, 12])
            np.testing.assert_allclose(data["hand_delta"][delay, offset],
                                       data["hand"][delay, offset, :, :7] - data["prior_hand"][-1, :7],
                                       atol=1.e-8)
            np.testing.assert_allclose(data["obj_delta"][delay, offset],
                                       data["obj"][delay, offset] - data["prior_obj"][-1], atol=1.e-8)
    # The original tape first closes at relative tick ten. Here the first
    # twelve commands stay open and the thirteenth command uses measured lag zero.
    assert fixed["hits"][0][4] == 14 and data["hits"][0, 4] == 13
    assert data["success24"].all() and data["success"].all()


def test_future_is_unavailable_to_estimator_and_incorrect_estimate_controls_the_fingers(episode, monkeypatch):
    estimate_lag = window.live.estimate_lag
    seen = []

    def estimate(original, hand, trigger):
        assert len(original) == trigger + 12 and len(hand) == trigger + 13
        result = estimate_lag(original, hand, trigger)
        seen.append(result["lag"])
        return dict(result, lag=4, errors=[1., 1., 1., 1., 0.])

    monkeypatch.setattr(window.live, "estimate_lag", estimate)
    _, _, _, data, row, fixed = collect(episode)
    assert seen == [v for v in range(5) for _ in range(5)]
    assert row["exact_diagonal"] == 1 and row["matching_continuations"] == 5
    np.testing.assert_array_equal(data["estimate"], 4)
    np.testing.assert_array_equal(data["physical"][0, 0, 11:14, 12], [1., 0., 1.])
    assert data["hits"][0, 0] == fixed["hits"][0][0] == 10
    assert data["retained"][0, 0] == 1 and data["continuous_retention"][0, 0] == 0


def test_censoring_never_turns_a_missing_retention_check_into_a_failure(episode):
    _, _, _, data, row, _ = collect(episode, n=45)
    assert row["valid_ticks"] == 24 and data["conditions_full"].shape == (5, 5, 24)
    assert data["late_success"].all() and data["success24"].all()
    np.testing.assert_array_equal(data["valid"], np.arange(36) < 24)
    for k in ("hand", "obj", "touch", "physical", "conditions", "hand_delta", "obj_delta"):
        assert not np.any(data[k][:, :, 24:])
    for k in ("retained", "continuous_retention"):
        np.testing.assert_array_equal(data[k], -1)
    _, _, _, data, _, _ = collect(episode, n=46)
    assert data["retained"][0, 0] == 1 and data["continuous_retention"][0, 0] == 1
    assert data["retained"][1, 1] == -1 and data["late_success"][1, 1]
    missed = window._outcome(-1, np.zeros(24, dtype=bool))
    assert missed["retained"] == -1 and not missed["success"] and not missed["late_success"]
    lost = window._outcome(9, np.array([True] * 23 + [False]))
    assert lost["retained"] == 0 and lost["continuous_retention"] == 0 and not lost["late_success"]


@pytest.mark.parametrize("when", (11, 12, 23, 36))
def test_corrupted_command_at_either_side_of_switch_fails_and_restores_surface(episode, monkeypatch, when):
    sim, src, panel = episode(60)
    fixed = window.replay.evaluate(sim, src, panel, .35)
    streams = window.live.streams

    def broken(u, tick, first, *args):
        issued, physical, c, d = streams(u, tick, first, *args)
        if tick - first == when:
            issued[12] = physical[12] = .25
        return issued, physical, c, d

    monkeypatch.setattr(window.live, "streams", broken)
    with pytest.raises(AssertionError):
        window.evaluate(sim, src, panel, .35, fixed)
    np.testing.assert_array_equal(sim.model.geom_friction, 1.)


@pytest.mark.parametrize("field", ("hits", "success12", "hand_mm12", "object_mm24"))
def test_fixed_control_detects_inconsistent_earlier_results(episode, field):
    sim, src, panel = episode(60)
    fixed = window.replay.evaluate(sim, src, panel, 1.6)
    idx = 4 if field in ("hand_mm12", "success12") else 0
    fixed[field][0][idx] = True if field == "success12" else 12345
    with pytest.raises((ValueError, AssertionError)):
        window.evaluate(sim, src, panel, 1.6, fixed)
    np.testing.assert_array_equal(sim.model.geom_friction, 1.)


def test_exact_reference_states_and_fixed_lineage_are_mandatory(episode, monkeypatch):
    sim, src, panel = episode(60)
    fixed = window.replay.evaluate(sim, src, panel, .35)
    with pytest.raises(ValueError, match="different recording"):
        window.evaluate(sim, src, panel, .35, dict(fixed, first=33))
    step = sim.step

    def drift(*args):
        obs = step(*args)
        if obs.tick == 54:
            sim.data.qvel[1] += 1.e-15
        return obs

    monkeypatch.setattr(sim, "step", drift)
    with pytest.raises(ValueError, match="tick 54"):
        window.evaluate(sim, src, panel, .35, fixed)


def test_complete_manifest_and_compact_numpy_artifact(episode, tmp_path, monkeypatch):
    from contextlib import nullcontext

    sim, src, panel = episode(45)
    fixed = window.replay.evaluate(sim, src, panel, .35)
    cfg = NS(task=NS(), scene=NS(), env_config=lambda: NS())
    monkeypatch.setitem(sys.modules, "praxis_sim.config", NS(SimConfig=object, from_dict=lambda *_: cfg))
    monkeypatch.setitem(sys.modules, "praxis_sim.env", NS(SimEnv=lambda spec: nullcontext(sim)))
    monkeypatch.setitem(sys.modules, "mujoco", NS(__version__="fixture"))
    monkeypatch.delenv("SLURM_JOB_GPUS", raising=False)
    monkeypatch.setenv("PRAXIS_SIM_CACHE", str(tmp_path))
    settings = tmp_path / "option-b-capture-v2/settings.json"
    settings.parent.mkdir()
    settings.write_text(json.dumps({"config": {}}))
    monkeypatch.setattr(window, "SETTINGS_SHA", window.sha(settings))
    monkeypatch.setattr(window.replay, "_jobs", lambda *_: [(src, panel)])
    report = dict(programs={}, rows=[fixed], source="source", panel="panel")
    monkeypatch.setattr(window, "_fixed", lambda *_: (settings, report))
    dest = tmp_path / "out"
    result = window.run(tmp_path, Path("contact-fit-v1"), dest, workers=1, friction=.35)
    manifest = json.loads((dest / "complete.json").read_text())
    assert manifest["eligible"] == 1 and result["missing36"] == [0]
    row, = manifest["rows"]
    assert row["sha"] == window.sha(dest / row["file"])
    with np.load(dest / row["file"], allow_pickle=False) as v:
        for k in v.files:
            assert v[k].dtype != object
        assert v["requested"].shape == (12, 13) and v["errors"].shape == (5, 5, 5)
        assert v["estimate"].dtype == np.int8 and v["valid"].sum() == 24
        assert v["source_file"].item() == src.name
    assert not list(dest.glob("*.partial"))
    with pytest.raises(ValueError, match="already exists"):
        window.run(tmp_path, Path("contact-fit-v1"), dest, workers=1, friction=.35)
