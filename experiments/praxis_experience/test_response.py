"""Check candidate alignment, independence, acquisition and episode weights."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import response_data as d
import response_memory as m
import response_score as s
from contact_sweep import schedule, GRID


def commands(n=24):
    u = np.random.default_rng(3421)
    return np.column_stack((u.normal(size=(n, 3)), Rotation.random(n, random_state=u).as_matrix().reshape(n, 9),
                            u.uniform(-.1, 1.05, n)))


def test_candidate_alignment():
    x = commands()
    shift, req = d.requested(x)
    u, g = schedule(x[:, :12], x[:, 12])
    for i, row in enumerate(d.SELECT):
        grip, pose = GRID[row]
        np.testing.assert_allclose(req[i], g[grip].clip(0., 1.))
        ref = u[pose, :, :3]+d.PINCH*u[pose, :, 3:].reshape(-1, 3, 3)[:, :, 2]
        np.testing.assert_allclose(shift[i], ref, atol=1.e-12)
    assert len(set(d.SELECT)) == len(d.TRIALS)
    with pytest.raises(ValueError):
        d.requested(x[:12])


def example(n, rng, offset):
    qty = len(d.TRIALS)
    palm = np.zeros((n, 8))
    palm[:, 3] = 1.
    palm[:, :3] = rng.uniform(.1, .23, (n, 3))
    return dict(palm=palm, now=rng.uniform(0., 255., (n, 36)),
                dream=rng.uniform(0., 255., (n, 3, 36)),
                request=rng.normal(size=(n, qty, d.H, 3))*40., grip=rng.uniform(size=(n, qty, d.H)),
                displacement=rng.normal(size=(n, qty, 2, 3))*50., task=np.full(n, "s"),
                scene=np.arange(n)+offset, sensor=rng.uniform(size=(n, qty, 2)))


@pytest.mark.parametrize("sensor", m.SENSE)
def test_pre_action_and_probe_isolation(sensor):
    rng = np.random.default_rng(21137)
    train = example(40, rng, 50)
    target = example(8, rng, 0)
    dist = m.distances(m.inputs(target), m.inputs(train))["forecast"]
    mem, weights, choices, val, sd = m.infer(train, target, dist, sensor)
    ii = choices["active"]
    ref = m.selected(weights, ii)
    # Replace all hidden answers, including the unselected experimental arms.
    # The initial, one-shot and selected posterior must be invariant.
    for k in ("displacement", "sensor"):
        hidden = np.ones((8, len(d.TRIALS)), bool)
        if not (k == "displacement" and sensor == "grip"):
            hidden[:, 0] = False
            hidden[np.arange(8), ii] = False
        target[k][hidden] = 10000.
    dist2 = m.distances(m.inputs(target), m.inputs(train))["forecast"]
    mem2, weights2, choices2, val2, sd2 = m.infer(train, target, dist2, sensor)
    for x, y in ((ref, m.selected(weights2, ii)), (weights[:, 0], weights2[:, 0]),
                 (mem.weight, mem2.weight), (val, val2), (sd, sd2), (ii, choices2["active"])):
        np.testing.assert_array_equal(x, y)
    with pytest.raises(ValueError):
        m.reading(target, np.full(8, d.Q), sensor)


def test_information_about_the_goal_can_differ_from_reading_variance():
    y = np.broadcast_to(np.array([-1, -1, 1, 1])[None, :, None, None], (1, 4, 24, 3))
    z = np.zeros((1, 4, d.Q, 1))
    z[0, :, 1, 0] = [-5, -5, 5, 5]
    z[0, :, 2, 0] = [-20, 20, -20, 20]
    mem = m.Memory(np.full((1, 4), .25), z, y, np.arange(4)[None])
    gain, uncertainty = m.acquisition(mem, mem.weight)
    assert gain[0, 0] > 2.9 and gain[0, 1] < 1.e-10
    assert uncertainty[0, 0] < uncertainty[0, 1]


def test_compare_means_and_decisions():
    rng = np.random.default_rng(3112)
    truth = rng.normal(size=(2, 24, 3))
    goals = rng.normal(size=(2, 7, 3))
    oracle = m.distances_to_goal(truth[:, None], goals)
    perfect, _ = s.assess(truth, oracle[:, 0], truth[:, None], oracle)
    np.testing.assert_array_equal(perfect[0, 0, :-1], 0.)
    assert perfect[0, 0, -1] == 1.
    same_move = truth[:, None]+np.array([1., 0., 0.])
    metric, _ = s.assess(truth, oracle[:, 0], same_move, oracle)
    np.testing.assert_allclose(metric[0, 0, :4], [1., 0., 0., 0.], atol=1.e-10)


def test_resampling_gives_equal_weight_to_unequal_episode_lengths():
    p = dict(task=np.array(list("abbabbba")), scene=np.array([0, 0, 0, 1, 1, 1, 1, 1]),
             split=np.full(8, "eval"))
    x = np.array([6., 2., 2., 12., 0., 0., 0., 12.])
    z = s.describe(p, {"gain": x})["gain"]
    assert z["mean"] == pytest.approx(5.)
    assert z["per_unit"] == {"0": 4., "1": 6.}
    assert z["interval"] == [4., 6.]
