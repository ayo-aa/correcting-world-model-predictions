"""Numerical checks for learning and planning from a whole movement."""
import numpy as np
import pytest
import calibration_belief as original
from calibration_map import regime
from calibration_probes import POSES, free_pose
from stream_design import (compress, update, prior, risk, variance, predict, uncertainty,
                           total_information, rule, second_precommit)
from stream_worlds import identity, SPANS, alternatives, CONDITIONS, distortion


@pytest.mark.parametrize("pooled", [False, True])
@pytest.mark.parametrize("rank", [2, 4, 6])
def test_sufficient_measurement(pooled, rank):
    rng = np.random.default_rng(150315)
    x = rng.normal(size=(36, 2, 6))
    x[..., rank:] = 0.
    U = x.reshape(-1, 6)
    p = compress(x)
    np.testing.assert_allclose(U.T@U, p.design.T@p.design, atol=1.e-11)
    np.testing.assert_allclose(p.basis@p.design, U, atol=1.e-11)
    b, direct = prior(pooled), prior(pooled)
    for j in range(2):
        y = x@np.array([1., -.9, .6, -1., 0., 0.])+rng.normal(size=(36, 2))
        b = update(b, p.design, p.transform(y), sigma=1.2)
        for item, obs in zip(x, y, strict=True):
            direct = original.update(direct, item, obs, 1.2)
        for key in b._fields:
            np.testing.assert_allclose(getattr(b, key), getattr(direct, key), atol=1.e-8, rtol=1.e-9)


def test_design_ignores_time_order_for_independent_noise():
    rng = np.random.default_rng(395853)
    x, y = rng.normal(size=(3, 36, 2, 6)), rng.normal(size=(3, 36, 2))
    # A rank-deficient trace can choose a different basis for its null space.
    p = compress(x)
    q = compress(x[:, ::-1])
    np.testing.assert_allclose(p.design, q.design, atol=1.e-11)
    np.testing.assert_allclose(p.transform(y), q.transform(y[:, ::-1]), atol=1.e-11)


def test_sampling_and_pooled_risk():
    x = np.random.default_rng(834533).normal(size=(10, 36, 2, 6))
    d = compress(x).design
    v = variance(prior(True), d)
    expected = predict(prior(True), d, 1.4).posterior[:, 0]
    np.testing.assert_allclose(v, expected, atol=1.e-12)
    ref = risk(v, np.eye(6))
    assert np.all((ref > 0) & (ref < prior(True).risk(np.eye(6))))
    assert (total_information(prior(), d) > 0).all()
    assert (uncertainty(prior(), d) > 0).all()
    np.testing.assert_array_equal(rule(32), rule(128)[:32])
    with pytest.raises(ValueError):
        rule(33)


def test_no_information_and_integration():
    z = np.zeros((1, 6, 6))
    b = prior()
    np.testing.assert_allclose(variance(b, z)[0], b.variance(), atol=1.e-12)
    np.testing.assert_allclose(update(b, z[0], np.zeros(6)).probability, b.probability, atol=1.e-12)
    assert np.linalg.eigvalsh(variance(b, np.eye(6)[None])).min() > 0
    # An independent Monte Carlo integral checks the expected conditional risk.
    rng = np.random.default_rng(4108)
    d = np.diag([.7, .2, .8, .5, .25, .1])
    v = variance(b, d[None], samples=4096)[0]
    from stream_design import conditional
    p = predict(b, d[None], 1.4)
    risk_draws = []
    for k in range(len(b.probability)):
        y = p.mean[0, k]+np.einsum("ki,ji->kj", rng.normal(size=(12000, 6)), np.linalg.cholesky(p.cov[0, k]))
        w, mu = conditional(b, p, y[None])
        center = np.einsum("nk,nkj->nj", w[0], mu[0])
        within = np.trace(p.posterior[0], axis1=1, axis2=2)
        loss = ((mu[0]-center[:, None])**2).sum(-1) + within[None]
        risk_draws.append(np.mean(np.sum(w[0]*loss, axis=1)))
    assert abs(float(np.trace(v))-np.mean(risk_draws)) < .4


def test_command_only_design():
    rng = np.random.default_rng(1043)
    x = rng.normal(size=(12, 36, 2, 6))
    design = second_precommit(x)
    for k in range(10):
        d = np.concatenate((x[0], x[k+1])).reshape(-1, 6)
        np.testing.assert_allclose(design[k].T@design[k], d.T@d, atol=1.e-11)


def test_disjoint_trials_and_symmetry():
    ids = {m: [identity(s, m) for s in SPANS[m]] for m in SPANS}
    for j in (0, 1, 3):
        assert not set(x[j] for x in ids["development"]) & set(x[j] for x in ids["test"])
    for m in ("development", "test"):
        task = [x[2] for x in ids[m]]
        assert len(set(task)) == 16
        assert all(task.count(t) == len(task)//16 for t in set(task))
        assert all(a.rsplit("-", 1)[0] != b and a != c for a, c, b, _ in ids[m])
    u = free_pose(*POSES[6])
    u = np.concatenate((u, np.repeat(u[-1:], 6, 0)))
    alt = alternatives(u)
    np.testing.assert_allclose(alt[1::2, :, :3]+alt[2::2, :, :3], np.broadcast_to(2*u[:, :3], (3, 24, 3)))
    r = alt[:, :, 3:12].reshape(-1, 3, 3)
    np.testing.assert_allclose(np.linalg.det(r), 1., atol=1.e-10)
    np.testing.assert_array_equal(distortion(12, "normal", u[:, :12]), u[:, :12])
    assert len(CONDITIONS) == 8
    assert regime(5, "radial")[1]
