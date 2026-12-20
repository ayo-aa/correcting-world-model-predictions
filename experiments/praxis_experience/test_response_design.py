"""Verify action-difference losses, observation masks and policy sequencing."""
import numpy as np
import pytest

from test_response import example
import response_data as d
import response_memory as m
import response_value as val
import response_one as one
import response_pairs as pair
import response_score as s


def test_contrast_loss():
    u = np.random.default_rng(126)
    v = u.normal(size=(5, 8, 24, 3))
    goal = u.normal(size=(5, 7, 3))
    truth = u.normal(size=(5, 24, 3))
    loss = m.distances_to_goal(truth[:, None], goal)[:, 0]
    result, _ = s.assess(truth, loss, v, m.distances_to_goal(v, goal))
    np.testing.assert_allclose(result[..., s.MEASURES.index("effect")], one.structure(v-truth[:, None]))


def test_identifying_measurement_is_preferred_when_variance_disagrees():
    y = np.zeros((1, 4, 24, 3))
    y[0, :, ::2, 0] = np.array([-3., -3., 3., 3.])[:, None]
    z = np.zeros((1, 4, d.Q, 1))
    z[0, :, 1, 0] = [-5, -5, 5, 5]
    z[0, :, 2, 0] = [-20, 20, -20, 20]
    bank = m.Memory(np.full((1, 4), .25), z, y, np.arange(4)[None])
    u = np.random.default_rng(124341)
    p = example(1, u, 0)
    policy, scores = one.selectors(bank, p)
    assert policy["effects"][0] == 1 and policy["spread"][0] == 2
    # Arm contrasts contribute half the loss. All grip contrasts are zero.
    cross_mass = (1.+10.**2/4.)**(-2.5)
    reduction = 1.5*(1.-2.*cross_mass/(1.+cross_mass))
    assert scores["expected_reduction"][0, 1] == pytest.approx(reduction)
    assert scores["expected_reduction"][0, 2] == pytest.approx(0.)


def test_overlap_ids():
    assert len(pair.PAIRS) == 15 and pair.PAIRS[pair.OPEN_CLOSE] == (2, 3)
    np.testing.assert_array_equal(pair.LOOKUP, pair.LOOKUP.T)
    np.testing.assert_array_equal(pair.LOOKUP.diagonal(), -1)
    for i, (first, second) in enumerate(pair.PAIRS):
        assert pair.LOOKUP[first, second] == i


@pytest.mark.parametrize("sensor", ["grip", "marker", "camera"])
def test_two_stage_policy_hides_unselected_data(sensor):
    u = np.random.default_rng(442237)
    n = 9
    source, test = example(30, u, 50), example(n, u, 0)
    frames = dict(motion=u.normal(size=(n, d.Q, 2, 2)), seen=np.ones((n, d.Q, 2), bool),
                  initially=np.ones(n, bool))
    dist = m.distances(m.inputs(test), m.inputs(source))["forecast"]
    bank, first, picks, single, both = pair.study(source, test, dist, sensor, frames)
    other_bank, choices, _, weights = one.infer(source, test, dist, sensor, frames)
    np.testing.assert_array_equal(choices["effects"], first)
    np.testing.assert_array_equal(bank.weight, other_bank.weight)
    np.testing.assert_array_equal(single, weights)
    # Keep only the two selected measurements. Changing all unselected
    # measurements cannot change the choice, weights or final predictions.
    active = picks["adaptive"]
    idx = np.arange(n)
    keep = np.zeros((n, len(d.TRIALS)), bool)
    for k in range(2):
        keep[idx, np.array(pair.PAIRS)[active, k]] = True
    assert keep[idx, first].all() and np.all(keep.sum(1) == 2)
    test["sensor"][~keep] = -100.
    if sensor == "marker":
        test["displacement"][~keep] = -1000.
    else:
        test["displacement"][:] = np.nan
    frames["motion"][~keep[:, :d.Q]] = 177.
    _, first2, picks2, single2, both2 = pair.study(source, test, dist, sensor, frames)
    np.testing.assert_array_equal(first2, first)
    for key in ("adaptive", "precommit", "joint", "expected"):
        np.testing.assert_array_equal(picks2[key], picks[key])
    np.testing.assert_array_equal(both[idx, active], both2[idx, active])
    np.testing.assert_array_equal(single2[idx, first], single[idx, first])
    test["sensor"][:] = 5.
    test["displacement"][:] = 377.
    frames["motion"][:] = 9.
    _, first3, picks3, _, _ = pair.study(source, test, dist, sensor, frames)
    np.testing.assert_array_equal(first3, first)
    for key in ("precommit", "joint", "expected"):
        np.testing.assert_array_equal(picks3[key], picks[key])


def test_preselected_move_does_not_need_original_observation():
    u = np.random.default_rng(557)
    source, test = example(30, u, 30), example(8, u, 0)
    dist = m.distances(m.inputs(test), m.inputs(source))["forecast"]
    _, choice, results = val.predictions(source, test, dist, "marker")
    for key in ("sensor", "displacement"):
        test[key][:, 0] = 100.
    _, choice2, results2 = val.predictions(source, test, dist, "marker")
    np.testing.assert_array_equal(choice, choice2)
    for key in ("second", "neither", "assume_first", "assumed"):
        np.testing.assert_array_equal(results[key], results2[key])
    assert not np.allclose(results["first"], results2["first"])


def test_duplicate_is_ignored():
    u = np.random.default_rng(557)
    source, test = example(30, u, 30), example(8, u, 0)
    for key in ("grip", "request", "sensor", "displacement"):
        test[key][:, 1] = test[key][:, 0]
    dist = m.distances(m.inputs(test), m.inputs(source))["images"]
    _, _, picks, single, both = pair.study(source, test, dist, "marker", None)
    np.testing.assert_array_equal(both[:, 0], single[:, 0])
    for v in picks.values():
        assert (v != 0).all()
