"""Match the command schedules independently of any forecast evaluation."""
import numpy as np

from continuation_inquiry import basis
from inquiry_controls import permute, alternatives, trial, STRATEGIES, ALL
from test_continuation_learning import mock_panel


def test_permutation_keeps_task_and_assignments():
    labels = np.tile(["A", "B"], 8)
    ix = permute(labels, 377)
    np.testing.assert_array_equal(labels[ix], labels)
    np.testing.assert_array_equal(np.sort(ix), np.arange(len(labels)))
    assert np.sum(ix != np.arange(len(ix))) > 8
    assert len(set(ALL)) == 25


def test_video_reassignment_preserves_the_commands():
    p = mock_panel()
    n = len(p["hand"])
    z = alternatives(p, np.arange(n))
    np.testing.assert_allclose(z["contrast"][0], z["wrong-video"][0])
    np.testing.assert_array_equal(z["camera"][0], basis(p, False)[0])
    p["dream"][:, 1, 0, 2] += np.arange(n)
    z = alternatives(p, np.arange(n)[::-1])
    ref = z["contrast"][0].reshape(n, 25, 7, 9)
    changed = z["wrong-video"][0].reshape(n, 25, 7, 9)
    np.testing.assert_array_equal(ref[..., :7], changed[..., :7])
    np.testing.assert_array_equal(ref[::-1, 0, 0, 7:], changed[:, 0, 0, 7:])
    assert not np.array_equal(ref, changed)
    assert np.array_equal(z["motion"][2], z["contrast"][2])


def test_same_counts_and_only_training_labels_used():
    p = mock_panel()
    p.update(task=np.repeat(["pick", "stack"], 6), scene=np.tile([1, 1, 2, 2, 3, 3], 2),
             split=np.repeat("train", 12), displacement=p["request"][:, :, -1],
             flags=np.zeros((12, 25, 4), bool))
    t = dict(p, scene=p["scene"]+3, split=np.repeat("eval", 12))
    moves, scores = trial(p, t, 301, 3)
    for k in ["pick", "stack"]:
        m = p["task"] == k
        for i, j in [("wrong-state", "contrast"), ("wrong-expected", "expected")]:
            np.testing.assert_array_equal(np.sort(moves[i][m]), np.sort(moves[j][m]))
    second = trial(p, dict(t, displacement=-t["displacement"]), 301, 3)
    assert set(scores) == set(STRATEGIES)
    for k in scores:
        np.testing.assert_array_equal(moves[k], second[0][k])
        assert np.isfinite(scores[k]).all()
