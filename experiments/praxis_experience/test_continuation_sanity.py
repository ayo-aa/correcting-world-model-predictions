"""Check direct policies, the independent goals and reference scoring."""
import numpy as np

from continuation_learning import rules
from continuation_sanity import direct, evaluate, fall, targets
from test_continuation_learning import mock_panel


def test_secondary_goals_ignore_the_proposal():
    p = mock_panel(9)
    goals = targets(p)
    np.testing.assert_allclose(np.linalg.norm(goals["independent"][:, 1:], axis=2), 30.)
    np.testing.assert_allclose(goals["independent"][:, 0], 0.)
    np.testing.assert_allclose(goals["original"][:, 1:], p["request"][:, 1:7, -1], atol=.0001)
    p["request"] += 11.
    np.testing.assert_array_equal(targets(p)["independent"], goals["independent"])


def test_direct_grip_and_direction():
    p = mock_panel(4)
    p["pinch"][:, -1, 2] = [.135, .010, .155, .149]
    p["hand"][:, -1, 7] = [.45, .45, .09, .95]
    choices = direct(p, targets(p)["original"])
    np.testing.assert_array_equal(choices["direct"][:, 0] >= 18, [True, False, False, False])
    for k, a in choices.items():
        np.testing.assert_array_equal(a[:, 1:], np.broadcast_to(np.arange(18, 24), (4, 6)))
    assert np.all(choices["closed"][:, 0] >= 18)
    assert np.all(choices["release"][:, 0] < 18)


def test_fall_when_releasing():
    p = mock_panel(4)
    p["pinch"][:, -1, 2] = [.135, .010, .155, .149]
    p["hand"][:, -1, 7] = [.45, .45, .09, .95]
    rule = rules(p)["gated"]
    pred = fall(p)
    np.testing.assert_allclose(pred[0, 13:19, 2], -105.)
    np.testing.assert_array_equal(pred[1:], rule[1:])
    np.testing.assert_array_equal(pred[:, 19:], rule[:, 19:])


def test_perfect_choice_has_no_regret():
    p = mock_panel(5)
    truth = rules(p)["gated"]
    q = dict(**p, flags=np.zeros((len(truth), 25, 4), bool), displacement=truth)
    for goal in targets(p).values():
        score = evaluate(q, {"perfect": truth[None]}, goal)
        np.testing.assert_allclose(score["perfect"]["decision"], 0.)
        np.testing.assert_allclose(score["perfect"]["effect"], 0.)
        assert (score["direct"]["decision"] >= 0.).all()
