"""Regression tests for zero-padding, action selection and event direction."""
import numpy as np
import pytest
import torch
from learned_response import H, READ, signature
from timing_transfer import schedule
from timing_transfer_score import METRICS, evaluate_control, evaluate_predictions, features, task_wins


def test_metric_direction_and_ties():
    a = np.zeros((3, len(METRICS)))
    b = np.full_like(a, 0.5)
    a[0] = 1.
    expected = [2] * len(METRICS)
    expected[METRICS.index("task_event_by_12")] = 1
    assert task_wins(a, b) == expected
    assert not any(task_wins(a, a + 5.e-7))
    with pytest.raises(ValueError):
        task_wins(a[:, :-1], b)


def test_first_command_clamping_and_gripper_timing():
    commands = np.arange(H * 13, dtype=float).reshape(H, 13) + 1
    u = schedule(commands, 7, 7)
    np.testing.assert_array_equal(u[:, 12], commands[:, 12])
    np.testing.assert_array_equal(u[:8, :12], np.repeat(commands[:1, :12], 8, 0))
    np.testing.assert_array_equal(u[8:, :12], commands[8:, :12])
    delayed = schedule(commands, 7, 0)
    x = torch.tensor(commands[None, :, :3]).float()
    y = torch.tensor(delayed[None, np.array(READ)-1, :3]).float()
    torch.testing.assert_close(signature(x, y), features(x, y, False, False))
    assert features(x, y).view(3, H+1)[:, 7].eq(0).all()
    assert signature(x, y).view(3, H+1)[:2, 7].gt(0).all()


def test_branch_indexing_controls_and_exact_prediction():
    v = torch.zeros(2, 3, H+1)
    v[:, :, 2] = 1.
    commands = torch.arange(2*4*H*3).float().reshape(2, 4, H, 3)
    targets = commands[:, :, -3, :]
    scores = evaluate_predictions(commands, targets, v)
    assert scores.shape == (2, 3, 2, 3)
    assert not scores.count_nonzero()
    branches = torch.arange(2*9*7).reshape(2, 9, 7)
    v[0, 2] = v[0, 2].roll(10)
    lead, actual = evaluate_control(v, branches)
    assert lead.tolist() == [[2, 2, 8], [2, 2, 2]]
    torch.testing.assert_close(actual[0, 2], branches[:, 8])
    torch.testing.assert_close(actual[1, 1], branches[:, 2])
