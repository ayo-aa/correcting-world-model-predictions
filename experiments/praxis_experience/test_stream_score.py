"""Check comparison labels, holdout logic, and interpretation in physical units."""
import numpy as np

from stream_design import prior
from stream_policy import Source, process, METHODS
from stream_score import choices, score_case, SCORES, bootstrap, LABELS, shuffled
from stream_worlds import alternatives
from calibration_probes import free_pose, POSES
from calibration_map import transmit


def test_decision_regret():
    # Two candidate endpoints for each of two worlds and three goals.
    obs = np.array([[[[0., 0.]], [[10., 0.]]], [[[1., 0.]], [[12., 0.]]]])
    goals = np.array([[0., 0.], [5., 0.], [12., 0.]])
    pred = np.stack((obs, obs[:, ::-1]), axis=1)
    r, a, b, error = choices(pred, obs, goals)
    np.testing.assert_allclose(r[:, 0], 0.)
    np.testing.assert_allclose(r[:, 1], [20./3., 25./3.])
    np.testing.assert_allclose(r, a-b)
    np.testing.assert_allclose(error[:, 1], [2./3., 1.])


def test_constant_offset_invariance_and_calibration():
    motion = free_pose(*POSES[2])
    query = alternatives(np.concatenate([motion, np.repeat(motion[-1:], 6, axis=0)]))
    beta = np.array([[3., -4., 0., 0., 0., 0.], [0., 0., 10., 0., 5., -6.]])
    truth = np.array([transmit(query[:, :, :12], b) for b in beta])
    control = np.stack([np.zeros_like(beta), beta], axis=1)
    scores = score_case(np.zeros((19, 3)), control, np.zeros(3), query, truth)
    np.testing.assert_allclose(scores[:, 1, :7], 0., atol=1.e-9)
    np.testing.assert_allclose(scores[0, 0, SCORES.index("effect_rms")], 0., atol=1.e-9)
    np.testing.assert_allclose(scores[0, 0, SCORES.index("hand_mm")], 5., atol=1.e-9)
    assert scores[1, 0, SCORES.index("effect_rms")] > 0.


def test_selection_cannot_see_alternate_readings():
    # Replace every possible second reading by a different sensor value.
    moves = np.stack([free_pose(*p) for p in (POSES[1], *POSES, POSES[6])])
    moves = np.concatenate([moves, np.repeat(moves[:, -1:], 18, axis=1)], axis=1)
    rng = np.random.default_rng(175572)
    h = np.repeat(moves[None, :, :, :7], 8, axis=0)
    eps = rng.normal(0., .7, (3, 36, 2))
    g = {"effect": np.eye(6), "position": np.eye(6)}
    def run(trace):
        s = Source("test", 0, np.zeros(3), moves, trace, eps, "demo")
        return process(s, np.zeros((19, 3)), g, {"fixed": 5, "pair": (7, 9)}, dense=False)
    a = run(h)
    other = h.copy()
    other[:, 1:, :, :2] += rng.normal(0., .008, other[:, 1:, :, :2].shape)
    b = run(other)
    for j in (1, 2, 3):
        np.testing.assert_array_equal(a[j], b[j])
    # First-only estimates and policies that repeat the first trial also match.
    for method in ("raw", "offset", "single", "repeat"):
        i = METHODS.index(method)
        np.testing.assert_array_equal(a[0][:, i], b[0][:, i])
    i = METHODS.index("active")
    assert not np.array_equal(a[0][:, i], b[0][:, i])
    assert np.isfinite(prior().variance()).all()


def test_paired_bootstrap_recomputes_rms():
    x = np.full((4, len(LABELS)), 4.)
    x[:, LABELS.index("precommit")] = [0., 0., 16., 16.]
    y = bootstrap(x, np.arange(4), "effect_rms")
    d = y["precommit-to-active"]
    assert d["wins"] == d["losses"] == 2
    np.testing.assert_allclose(d["estimate"], np.sqrt(8.)-2.)
    assert d["bounds"] == [-2., 2.]


def test_conditional_permutation():
    names = np.array(["m", "n", "m", "n"])
    ix = np.full((4, 8), 3, dtype=int)
    ix[0, 1:5] = 7
    ix[3, 0] = 10
    w = shuffled(names, ix)
    np.testing.assert_array_equal(w[0, :, :], w[2, :, :])
    assert w[0, 2, 6] == .5 and w[0, 0, 6] == 0
    assert w[3, 0, 9] == .5 and w[1, 4, 6] == 0
