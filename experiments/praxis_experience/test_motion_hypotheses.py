"""Test that every forecast uses only candidate commands and the selected history."""
import numpy as np
import pytest

import motion_hypotheses as mix
import motion_evaluation as evaluation
from continuation_sanity import targets
from hypothesis_score import assess
from response_memory import distances_to_goal
from test_measured_feedback import setup


def test_anchor_ties_and_ambiguous_outcomes():
    p = setup()
    z = mix.prepare(p)
    r = z.endpoints[0, 13]
    assert r[0, 2] < -10. and r[2, 2] == 0.
    y = np.stack([r[0], r[2], .5*(r[0]+r[2])])
    options = np.repeat(r[None], 3, axis=0)
    x = mix.evidence(options, y)
    np.testing.assert_array_equal(x.argmax(-1), [0, 1, 0])
    probabilistic = mix.evidence(options, y, "near")
    np.testing.assert_allclose(probabilistic.sum(-1), 1.)
    assert probabilistic[1, 2] == probabilistic[1, 1]
    with pytest.raises(ValueError):
        mix.prepare(dict(p, future=y))


def test_decision_under_several_outcomes():
    # Action zero has equiprobable outcomes at 0 and 12 mm. Action one ends at 4 mm.
    endpoints = np.zeros((1, 2, 2, 3))
    endpoints[0, 0, 1, 0] = 12.
    endpoints[0, 1, :, 0] = 4.
    w = np.full((1, 2, 2), .5)
    goals = np.array([[[6., 0., 0.]]])
    mean = mix.expected(endpoints, w)
    expected_cost = mix.price(endpoints, w, goals)
    np.testing.assert_allclose(expected_cost, [[[6., 2.]]])
    assert distances_to_goal(mean[:, None], goals).argmin() == 0
    assert expected_cost.argmin() == 1


def test_both_scoring_implementations():
    v = setup(12)
    x = mix.prepare(v)
    ii = np.arange(12)
    a = ii*2
    train = x.take(ii, a)
    net = mix.fit(train, train.endpoints[:, 0], np.ones(len(ii)), 20261, trees=5)
    w = mix.estimates(net, x)
    y = mix.expected(x.endpoints, w)
    np.testing.assert_allclose(y, x.endpoints[:, :, 0])
    goals = targets(v)
    q = dict(displacement=x.endpoints[:, :, 2], flags=np.zeros((12, 25, 4), bool))
    prices = {k: mix.price(x.endpoints, w, v) for k, v in goals.items()}
    np.testing.assert_allclose(assess(q, y, goals, prices), evaluation.assess(q, y, goals))
    with pytest.raises(ValueError):
        mix.fit(x, train.endpoints[:, 0], np.ones(len(ii)), 101, trees=4)
