"""Check time indexing, the physical goal and paired command comparisons."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from loop_audit import spans, inspect_events
from loop_physics import SPECIAL, detail
from loop_matched import METHODS, N, command, stats


def test_interrupted_contact_and_reset_counter():
    x = np.zeros((11, 7))
    x[:, 2:4] = 1
    x[[0, 1, 2, 3, 5, 6, 7, 8, 10], 4:6] = 1
    a = inspect_events(x, 10, 4, 8)
    assert a["goal"] == dict(steps=8, spans=[[1, 3], [5, 8], [10, 10]])
    with pytest.raises(ValueError, match="hold counter"):
        inspect_events(x, 10, 4, 3)
    x[9, 5] = 1
    with pytest.raises(ValueError, match="components"):
        inspect_events(x, 10, 4, 8)
    assert spans(np.array([], bool)) == []
    assert spans(np.ones(4, bool)) == [[0, 3]]
    with pytest.raises(ValueError, match="Boolean"):
        spans(np.ones(4))


def test_bowl_relative_heights_and_goal_membership():
    placement = lambda d: np.array([.14, 0., .025])
    a = NS(name=SPECIAL[0], cfg=NS(table_top_z=0., cube_size=.05), bowl_xy=np.zeros(2),
           cube_pos=placement, out_distance=.13, free=lambda data: False,
           condition=lambda data, grip: False)
    np.testing.assert_allclose(detail(a, None, .2), [140., 0., 1, 1, 0, 0, .2])
    a.name = SPECIAL[1]
    a.target, a.rest = "blue", {"blue": .025}
    a.in_bowl = lambda pos: False
    a.free_of = lambda data, target: target == "blue"
    a.goal = lambda data: False
    np.testing.assert_allclose(detail(a, None, .1), [140., 0., 0, 1, 1, 0, .1])
    a.name = "lift_cube"
    assert detail(a, None, .1) is None


def test_same_pose_response_and_command_bound():
    p = np.zeros((15, 12))
    p[:, 3:] = np.eye(3).ravel()
    p[:, 0] = np.linspace(.45, .62, 15)
    original = p.copy()
    b = np.array([3., -4., 0., 0., 0., 0.])
    np.testing.assert_allclose(command(p, np.zeros(6), b), 5.)
    np.testing.assert_allclose(command(p, b, b), 0., atol=1.e-10)
    np.testing.assert_allclose(command(p, 10.*b, 10.*b), 10.)
    np.testing.assert_array_equal(p, original)


def test_layouts_stay_within_their_tasks():
    x = np.ones((2, N, len(METHODS)))
    x[0, :, METHODS.index("raw")] += 1
    x[1, :, METHODS.index("raw")] -= 1
    s = stats(x)["raw__minus__anchor_active"]
    assert s["layouts_better"] == s["layouts_worse"] == N
    assert s["tasks_tied"] == N and s["interval"] == [0., 0.] and s["p"] == 1.
    with pytest.raises(ValueError):
        stats(x[:1])
    x[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        stats(x)
