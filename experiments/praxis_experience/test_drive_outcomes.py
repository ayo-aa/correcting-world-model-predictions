"""Exercise drive scoring with synthetic layouts, actions, follow-up and sensor repeats."""
from contextlib import nullcontext
import json
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

import drive_outcomes as score
from paired_layouts import stratified
from test_drive_trials import box
from test_timing_replay import episode


def blank(n=4):
    data = {k: np.zeros((n, 12, 13)) for k in score.FIELDS}
    return dict(**data, scene=np.arange(n), task=np.where(np.arange(n) < n // 2, "a", "b"),
                role=np.repeat("test", n))


def fixed(k):
    return np.broadcast_to(np.eye(13)[k], score.SHAPE)


def test_recombination_requires_active_changes_on_both_sources():
    masks = score.assignment_masks()
    assert masks["all"].sum() == 96
    both = masks["recombination"]
    for i, (delay, regime) in enumerate(score.CANDIDATES[:-1]):
        for m in range(8):
            changes = [delay > 0, regime & 1, regime & 2]
            recipients = {(m >> bit) & 1 for bit, active in enumerate(changes) if active}
            assert both[i, m] == (recipients == {0, 1})
    np.testing.assert_array_equal(both.sum(1), [0, 0, 0, 4, 0, 4, 4, 6, 0, 4, 4, 6])


def test_validation_only_uses_tray_and_breaks_ties_by_smallest_index():
    t = blank(136)
    t["role"] = np.array(["fit"] * 120 + ["select"] * 16)
    t["task"] = np.array(["a"] * 120 + ["cube_in_tray"] * 16)
    t["success"][:120, :, 3] = 1
    t["success"][120:, :, [7, 10]] = 1
    assert score.fixed_choice(t) == 7
    t["success"][120, 3, 7] = 0
    assert score.fixed_choice(t) == 10
    t["task"][-1] = "a"
    with pytest.raises(ValueError, match="validation"):
        score.fixed_choice(t)
    t["task"][-1] = "cube_in_tray"
    t["role"][0] = "test"
    with pytest.raises(ValueError, match="validation"):
        score.fixed_choice(t)


def test_perfect_information_fixed_controls_and_censored_follow_up():
    t = blank(54)
    t["success"][:, np.arange(12), np.arange(12)] = 1
    t["confirmed"][:27] = t["success"][:27]
    t["late"][27:] = t["success"][27:]
    t["target_mm"][:] = np.arange(13)
    t["object_mm"][:] = np.arange(13) * 2
    t["pinch_mm"][:] = np.arange(13) * 3
    report = score.evaluate(t, dict(fixed=fixed(7), learned=fixed(9)), draws=50)
    json.dumps(report, allow_nan=False)
    assert report["task_counts"] == dict(a=27, b=27)
    for name, cases, original, chosen in (("all", 648, 1/12, 1/12), ("recombination", 216, 0., 6/32)):
        group = report[name]
        methods = group["methods"]
        assert group["cases"] == cases and group["assignment_cases"] == 8 * cases
        assert len(group["fixed_rates"]) == 13 and group["oracle_rate"] == pytest.approx(1.)
        assert methods["original"]["success_rate"] == pytest.approx(original)
        assert methods["robust"]["success_rate"] == 0.
        assert methods["fixed"]["success_rate"] == pytest.approx(chosen)
        assert methods["fixed_7"]["success_rate"] == pytest.approx(chosen)
        assert methods["fixed"]["target_mm"] == pytest.approx(7.)
        assert methods["fixed"]["object_mm"] == pytest.approx(14.)
        assert methods["fixed"]["pinch_mm"] == pytest.approx(21.)
        exact = methods["given_condition"]
        assert exact["expected_successes"] == cases
        assert exact["confirmed_bounds"] == pytest.approx([.5, 1.])
        assert exact["continuous_bounds"] == pytest.approx([0., .5])
        assert exact["endpoints"]["confirmed"]["by_task"] == pytest.approx(dict(a=1., b=0.))
        paired = exact["paired"]["original"]
        assert paired["rescues"] == paired["net"] == cases * (1 - original)
        assert paired["harms"] == 0
        assert paired["interval"] == pytest.approx([1 - original] * 2)
        assert paired["by_task"] == pytest.approx(dict(a=1 - original, b=1 - original))
    subset = report["recombination"]
    assert subset["best_fixed"] == 7
    assert subset["methods"]["fixed"]["by_condition"][0] is None
    assert subset["methods"]["fixed"]["by_condition"][7] == pytest.approx(1.)


def test_marginal_bounds_preserve_the_assignment_and_joint_source_pair():
    t = blank()
    t["success"][..., 0] = 1
    mixed = (fixed(0) + fixed(1)) / 2
    i, j, _, m = np.ogrid[:12, :12, :12, :8]
    use = np.broadcast_to((i + j + m) % 2, score.SHAPE[:-1])
    choices = dict(physical=mixed, learned=mixed, recent=np.eye(13)[use], whole=np.eye(13)[1 - use])
    report = score.evaluate(t, choices, draws=20)
    for name in ("all", "recombination"):
        methods, cases = report[name]["methods"], report[name]["cases"]
        vs = methods["learned"]["paired"]
        assert vs["physical"]["rescues"] is vs["physical"]["harms"] is None
        assert vs["physical"]["rescue_bounds"] == vs["physical"]["harm_bounds"] == [0., cases / 2]
        assert vs["original"]["harms"] == cases / 2 and vs["original"]["rescues"] == 0
        pair = methods["recent"]["paired"]["whole"]
        assert pair["rescues"] == pair["harms"] == cases / 2 and pair["mean"] == pytest.approx(0.)


def test_joint_bootstrap_matches_explicit_source_by_source_by_target_expectation():
    rng = np.random.default_rng(231)
    t = blank(5)
    y = t["success"] = rng.integers(2, size=(5, 12, 13))
    indices = rng.integers(13, size=(*score.SHAPE[:-1], 3))
    p = np.eye(13)[indices].mean(4)
    values = np.einsum("ijcak,nck->ijcan", p, y)
    seed, draws = 8912, 113
    report = score.evaluate(t, dict(learned=p), seed=seed, draws=draws)
    rng = np.random.default_rng(seed)
    left, right = (stratified(np.zeros(12), draws, rng)[1] for _ in range(2))
    target, weights = stratified(t["task"], draws, rng)
    for name, mask in score.assignment_masks().items():
        diff = values[:, :, mask, :].mean(2) - y[:, np.where(mask)[0], 0].mean(1)
        samples = np.einsum("bi,bj,bn,ijn->b", left, right, weights, diff)
        pair = report[name]["methods"]["learned"]["paired"]["original"]
        assert pair["mean"] == pytest.approx(diff.mean((0, 1)) @ target)
        np.testing.assert_allclose(pair["interval"], np.quantile(samples, [.025, .975]))
        for task in ("a", "b"):
            assert pair["by_task"][task] == pytest.approx(diff[..., t["task"] == task].mean())


def test_invalid_decisions_and_outcomes_fail_early():
    for key, value in (("bad", fixed(3)[0]), ("missing", fixed(3) * .9),
                       ("fixed", .5 * (fixed(0) + fixed(2))), ("original", fixed(4))):
        with pytest.raises(ValueError):
            score.evaluate(blank(), {key: value}, draws=2)
    t = blank()
    t["late"][0, 0, 0] = 1
    with pytest.raises(ValueError, match="outcome"):
        score.evaluate(t, {}, draws=2)


@pytest.fixture
def shards(episode, box, tmp_path, monkeypatch):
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
    for mod in (score.replay, score.trials_io):
        monkeypatch.setattr(mod, "SETTINGS_SHA", score.sha(settings))
    for directory in ("contact-scenes-v1", "contact-fit-v1"):
        folder = tmp_path / directory
        folder.mkdir()
        (folder / "complete.json").write_text("{}")
    monkeypatch.setattr(score.replay, "_jobs", lambda *_: [(src, sample)])
    dirs = []
    for i, (delay, regimes) in enumerate([(0, [2, 0]), (0, [3, 1]), (4, [2, 3, 0, 1]), (2, [3, 2, 1, 0])]):
        folder = tmp_path / f"shard{i}"
        score.trials_io.run(tmp_path, "contact-fit-v1", folder, delay, regimes, 1)
        dirs.append(folder)
    return dirs


def test_loader_reconstructs_an_unordered_grid_and_checks_artifacts(shards):
    t = score.load_trials(shards[::-1])
    assert t["role"].tolist() == ["fit"] and t["scene"].tolist() == [0]
    assert t["task"].tolist() == ["lift_cube"] and len(t["hashes"]["runs"]) == 4
    assert all(t[k].shape == (1, 12, 13) for k in score.FIELDS)
    assert t["success"][0, 0, 0] and t["confirmed"][0, 0, 0] and t["continuous"][0, 0, 0]
    assert not t["late"][0, 0, 0]
    np.testing.assert_allclose(t["pinch_mm"][0, :, 0], np.repeat([0., 2., 4.], 4))
    assert t["target_mm"][0, 1, 0] > t["target_mm"][0, 2, 0] == 0.
    with pytest.raises(ValueError, match="distinct"):
        score.load_trials(shards * 2)
    with pytest.raises(ValueError, match="twelve"):
        score.load_trials(shards[1:])
    path = shards[0] / "complete.json"
    manifest = json.loads(path.read_text())
    row = manifest["rows"][0]
    manifest["programs"]["drive_response.py"] = ""
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="filter"):
        score.load_trials(shards)
    manifest["programs"]["drive_response.py"] = score.sha(score.HERE / "drive_response.py")
    path.write_text(json.dumps(manifest))
    trial = shards[0] / row["file"]
    with np.load(trial, allow_pickle=False) as f:
        data = dict(f)
    for key, idx in (("delivered_grip", (0, 3, 12)), ("requested_grip", (1, 6)), ("retained", (1, 0))):
        old = data[key][idx].copy()
        data[key][idx] = 1. - old
        np.savez_compressed(trial, **data)
        with pytest.raises(ValueError, match="artifact"):
            score.load_trials(shards)
        row["sha"] = score.sha(trial)
        path.write_text(json.dumps(manifest))
        with pytest.raises(AssertionError):
            score.load_trials(shards)
        data[key][idx] = old
