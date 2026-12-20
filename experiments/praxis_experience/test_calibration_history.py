import numpy as np

from calibration_identification import ambiguity
from calibration_map import regime, transmit
from calibration_probes import POSES, free_pose
from calibration_stream import response, noise, nominal
from tempo_memory import LAGS
from timing_specificity import target, stats, adjust


def motions():
    items = np.stack([free_pose(*p) for p in ((100, 10, 25), *POSES)])
    return np.concatenate([items, np.repeat(items[:, -1:], 18, axis=1)], axis=1)


def test_ambiguity_is_limited_to_the_selected_measurements():
    m = motions()
    b, s = ambiguity(m)
    assert len(s) == 4
    a, c = [transmit(m[:, :, :12], x) for x in b]
    np.testing.assert_allclose(a[[7, 8], -1], c[[7, 8], -1], rtol=0., atol=1.e-12)
    assert np.linalg.norm(a[9, -1, :2]-c[9, -1, :2]) > .015
    assert np.linalg.norm(a[7, 4, :2]-c[7, 4, :2]) > .01


def test_path_response_is_the_exact_derivative_of_the_forward_model():
    rng = np.random.default_rng(144)
    model = rng.normal(0., .2, size=(1+3*LAGS, 3))
    u = motions()[7, :, :12]
    base, jac = response(model, u[0, :3], u)
    b, _ = regime(7342, "mixed")
    true = nominal(model, u[0, :3], transmit(u, b))
    np.testing.assert_allclose(base+np.einsum("tij,j->ti", jac, b), true, atol=1.e-9, rtol=0.)
    shifted = u.copy()
    shifted[4:, :3] += .05
    q, v = response(model, u[0, :3], shifted)
    np.testing.assert_array_equal(q[:4], base[:4])
    np.testing.assert_array_equal(v[:4], jac[:4])


def test_common_random_numbers_and_identical_endpoint_measurements():
    endpoints = np.arange(6).reshape(3, 2)
    a = noise(11917, endpoints)
    np.testing.assert_array_equal(a[:, -1], endpoints)
    np.testing.assert_array_equal(noise(11917, endpoints), a)
    assert not np.array_equal(a[:, :-1], noise(11918, endpoints)[:, :-1])


def test_timing_specificity_rejects_a_pure_translation_and_trend():
    t = np.linspace(0., 1., 21)
    base = np.column_stack([t*.1, t**2*.1, t*.2])
    goal = target(base, False)
    drift = .5*base[:, [0]]+np.array([[.020, -.012, .007]])
    delta = stats(drift, np.zeros_like(drift), goal, "linear")
    assert abs(delta["net"]) < 1.e-10
    assert stats(drift+.65*goal, np.zeros_like(drift), goal, "linear")["net"] > .649999
    np.testing.assert_allclose(adjust(goal+drift, "anchors"), goal, atol=1.e-12)
