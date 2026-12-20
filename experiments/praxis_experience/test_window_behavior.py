"""Synthetic timing outcomes for paired action, source and task comparisons."""
import json

import numpy as np
import pytest

from paired_layouts import Paired
import window_behavior as behavior


def fixture(n=6, shift=0):
    y = np.zeros((n, 5, 5, 3), dtype=bool)
    delays = np.arange(5)
    correct = (delays + shift) % 5
    y[:, delays, correct] = True
    predictive = np.broadcast_to(np.eye(5)[correct], (n, 5, 5)).copy()
    scores = dict(predictive=predictive, direct=np.zeros_like(predictive))
    layouts = np.r_[43000 + np.arange(12), 43100 + np.arange(12)]
    priors = {behavior.PRIMARY: np.broadcast_to(np.eye(5), (len(layouts), 5, 5)).copy()}
    tasks = np.array([f"task_{i % 3}" for i in range(n)])
    return y, np.repeat(y[:1], 16, 0), scores, layouts, priors, tasks


def primary(result, group="all"):
    return result[group]["estimated"][behavior.PRIMARY]


def test_perfect_knowledge_and_uniform_controls_share_target_layouts():
    result = behavior.summarize(*fixture(), repetitions=80)
    group = result["all"]
    record = primary(result)
    cases = 6 * 15
    assert result["source_layouts"] == 24 and result["layouts"] == 6
    assert group["bounds"]["cases"] == cases
    assert group["bounds"]["fixed"] == [18] * 5
    assert group["bounds"]["best_delay_fixed"] == group["bounds"]["layout_delay"] == cases
    assert group["bounds"]["common"] == 18 and group["bounds"]["mixed"] == cases
    assert group["bounds"]["layout_delay_surface"] == cases
    assert record["matched"] == group["truth"]["counts"]["predictive"] == cases
    assert record["counts"]["direct"] == record["counts"]["native"] == record["counts"]["erased"] == 18
    assert record["counts"]["derangement"] == 0
    assert record["counts"]["independent"] == record["counts"]["exchanged"] == 18
    for name in ("sync", "direct_sync", "perfect", "validation_lookup"):
        assert record["counts"][name] == cases
        assert record["comparisons"][name]["gains"] == record["comparisons"][name]["harms"] == 0
    direct = record["comparisons"]["direct"]
    assert direct["gains"] == direct["changed"] == 72 and direct["harms"] == 0
    assert direct["interval"] == pytest.approx([.8, .8])
    assert record["counts_by_task"]["predictive"] == pytest.approx({f"task_{i}": 30. for i in range(3)})
    assert direct["by_task"] == pytest.approx({f"task_{i}": .8 for i in range(3)})
    assert direct["without_one_task"] == pytest.approx([.8] * 3)
    assert result["criteria"] == dict(physical_observation=False, predictive_supervision=True)
    json.dumps(result, allow_nan=False)


def test_observation_criterion_requires_both_gains_and_learned_prior_is_separate():
    args = fixture(shift=1)
    p = args[4]
    p["exact_recurrent_learned"] = p[behavior.PRIMARY][:, ::-1]
    result = behavior.summarize(*args, repetitions=100)
    assert all(result["criteria"].values())
    earlier = result["all"]["estimated"]["exact_recurrent_learned"]
    assert earlier["matched"] == 18 and earlier["counts"]["direct_first"] == 90
    assert earlier["comparisons"]["direct_first"]["harms"] == 72
    assert earlier["comparisons"]["direct_first"]["gains"] == 0
    assert earlier["counts"]["sync"] != earlier["counts"]["direct_sync"]


def test_withheld_and_reverse_surfaces_use_distinct_validation_and_hindsight_rules():
    args = fixture()
    y, validation, scores, *_ = args
    y[:] = validation[:] = False
    # Low arm delay four and high arm delay two form the withheld pairs.
    y[:, 4, 1, 1] = validation[:, 4, 1, 1] = True
    y[:, 2, 1, 2] = validation[:, 2, 1, 2] = True
    y[:, 2, 3, 1] = validation[:, 2, 3, 1] = True
    y[:, 4, 4, 2] = validation[:, 4, 4, 2] = True
    validation[:, :, 0, 0] = True
    scores["predictive"][:] = 0.
    scores["predictive"][:, :, 1] = 1.
    result = behavior.summarize(*args, repetitions=30)
    held, reverse = primary(result, "held"), primary(result, "reverse")
    assert result["held"]["cells"] == [["low", 4], ["high", 2]]
    assert held["matched"] == 12 and reverse["matched"] == 0
    assert result["held"]["validation"]["fixed"] == 0
    assert result["held"]["validation"]["group_fixed"] == 1
    assert result["held"]["validation"]["held_lookup"] == [0, 0, 1, 0, 1]
    assert result["reverse"]["validation"]["group_lookup"] == [0, 0, 3, 0, 4]
    assert reverse["counts"]["validation_group_lookup"] == held["counts"]["validation_held_lookup"] == 12
    assert reverse["counts"]["validation_held_lookup"] == 0
    assert result["reverse"]["bounds"]["best_fixed"] == 3
    assert result["all"]["bounds"]["best_fixed"] == 1
    assert result["all"]["bounds"]["native_rescuable"] == 24
    assert primary(result, "cross")["matched"] == 12


def test_common_estimate_identifies_wins_even_when_marginal_success_rates_match():
    y, v, scores, src, policies, tasks = fixture()
    y[:] = False
    y[:, :, 0] = True
    scores["direct"][:] = scores["predictive"][:, [1, 0, 2, 3, 4]]
    p = policies[behavior.PRIMARY]
    p[:] = [.5, .5, 0., 0., 0.]
    policies["noise_recurrent_first"] = p.copy()
    result = behavior.summarize(y, v, scores, src, policies, tasks, repetitions=40)
    record = primary(result)
    assert record["counts"]["direct"] == record["matched"] == 45
    direct = record["comparisons"]["direct"]
    assert direct["gains"] == direct["harms"] == 45
    assert direct["interval"] == [0., 0.] and direct["changed"] == 90
    # Exact pairing uses the same estimate for synchronization.
    sync = record["comparisons"]["sync"]
    assert sync["gains"] == sync["harms"] == sync["changed"] == 0
    # The bank stores marginals for the other delays and noisy estimators.
    for kind, upper in (("derangement", 45), ("independent", 36), ("exchanged", 36)):
        pair = record["comparisons"][kind]
        assert pair["gains"] is pair["harms"] is None and pair["mean"] == 0
        assert pair["gain_bounds"] == pair["harm_bounds"] == [0., upper]
    alternative = result["all"]["estimated"]["noise_recurrent_first"]["comparisons"]["direct_sync"]
    assert alternative["gains"] is None and alternative["harms"] is None
    assert alternative["gain_bounds"] == alternative["harm_bounds"] == [0., 45.]


def test_bootstrap_averages_draws_inside_each_of_24_practice_layouts():
    rng = np.random.default_rng(39)
    y, v, scores, src, policies, tasks = fixture(54)
    tasks = np.repeat(np.array([f"task{i}" for i in range(9)]), 6)
    y[:] = rng.integers(2, size=y.shape)
    scores = {k: rng.normal(size=(54, 5, 5)) for k in scores}
    draws = rng.integers(5, size=(24, 16, 5))
    draws[:12, :, 0] = 1
    policies["noise_direct_first"] = np.eye(5)[draws].mean(1)
    result = behavior.summarize(y, v, scores, src, policies, tasks, repetitions=2048)
    rows = np.arange(54)[None, None, :]
    gains = harms = 0.
    paired = np.zeros((24, 54))
    for d in range(5):
        # Directly enumerate every recorded draw, all three surfaces and both actions.
        def outcome(name):
            actions = scores[name].argmax(-1)[rows, draws[:, :, d, None]]
            return y[rows, d, actions].astype(float)
        a, b = outcome("predictive"), outcome("direct")
        paired += (a-b).mean((1, 3)) / 5.
        gains += (a * (1.-b)).sum() / (24 * 16)
        harms += ((1.-a) * b).sum() / (24 * 16)
    expected = Paired(src // 100, tasks, repetitions=2048).report(paired)
    got = result["all"]["estimated"]["noise_direct_first"]["comparisons"]["direct"]
    assert got["by_task"] == pytest.approx(expected["by_task"])
    assert got["interval"] == pytest.approx(expected["interval"])
    assert got["mean"] == pytest.approx(expected["mean"])
    assert got["gains"] == pytest.approx(gains) and got["harms"] == pytest.approx(harms)
    assert got["net"] == pytest.approx(gains - harms)


def test_erasure_maximizes_mean_score_before_choice_and_ties_use_smallest_offset():
    y, v, scores, src, policies, tasks = fixture()
    y[:] = False
    y[:, :, 0] = True
    z = scores["predictive"]
    z[:] = 0.
    z[:, :, 1] = 1.
    z[:, 0, 0] = 5.
    report = primary(behavior.summarize(y, v, scores, src, policies, tasks, repetitions=40))
    assert report["counts"]["erased"] == 90 and report["counts"]["independent"] == 18
    assert report["comparisons"]["erased"]["harms"] == 72


@pytest.mark.parametrize("bad", ["draw", "score", "missing", "duplicate", "binary"])
def test_fail_closed_on_misalignment_and_invalid_probabilities(bad):
    args = fixture()
    y, _, scores, src, policies, _ = args
    if bad == "draw":
        policies[behavior.PRIMARY][0, 0] = .1
    if bad == "score":
        scores["direct"][0, 2, 0] = np.nan
    if bad == "missing":
        policies.clear()
    if bad == "duplicate":
        src[1] = src[0]
    if bad == "binary":
        corrupt = y.astype(float)
        corrupt[0, 0, 0] = .1
        args = corrupt, *args[1:]
    with pytest.raises(ValueError):
        behavior.summarize(*args, repetitions=10)
