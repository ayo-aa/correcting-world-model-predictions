"""Analytic integration and synthetic system-identification checks."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr
import joint_identify as physical
import joint_mixture as mixture


def example(family='both',noise=True):
    rng=np.random.default_rng(523)
    q=np.cumsum(rng.normal(0.,.024,(13,7)),axis=0)
    theta=np.zeros((2,7))
    if family in ('offset','both'): theta[0]=np.linspace(-.010,.010,7)
    if family in ('damping','both'): theta[1]=np.linspace(-.3,.5,7)
    initial=q[0]+rng.normal(0.,.002,7)
    y=np.vstack((initial,physical.predict(q,initial,theta)))
    if noise: y[1:]+=rng.normal(0.,mixture.NOISE,(12,7))
    return q,y,theta


@pytest.mark.parametrize('a,b',[(-4.,-2.),(-.1,.1),(3.,5.),(30.,31.),(-31.,-30.)])
def test_interval_log_is_stable_in_both_tails(a,b):
    value=mixture.log_interval(a,b)
    assert np.isfinite(value)
    assert value==pytest.approx(mixture.log_interval(-b,-a),abs=1.e-12)
    if abs(a)<10:
        assert np.exp(value)==pytest.approx(ndtr(b)-ndtr(a),rel=1.e-7)


@pytest.mark.parametrize('center',[-.025,-.004,0.,.008,.025])
def test_bias_integral_and_mean_match_independent_quadrature(center):
    weights=1-np.exp(-np.arange(1,13)/1.5)
    residual=center*weights
    logz,mean=mixture.bias_integral(residual,weights)
    # Scale out the peak likelihood to keep extreme-support checks numerical.
    peak=np.clip(center,-mixture.B,mixture.B)
    shift=np.sum((residual-weights*peak)**2)/(2*mixture.NOISE**2)
    def integrand(b):
        return np.exp(-np.sum((residual-weights*b)**2)/(2*mixture.NOISE**2)+shift)
    z=quad(integrand,-mixture.B,mixture.B,epsabs=1.e-14)[0]
    first=quad(lambda b:b*integrand(b),-mixture.B,mixture.B,epsabs=1.e-14)[0]
    assert logz==pytest.approx(np.log(z/(2*mixture.B))-shift,abs=1.e-8)
    assert mean==pytest.approx(first/z,abs=1.e-10)


@pytest.mark.parametrize('family',mixture.FAMILIES)
def test_identification_has_valid_posterior_and_recovers_synthetic_response(family):
    q,y,truth=example(family)
    theta,p=mixture.infer(q,y,return_family=True)
    assert theta.shape==(2,7) and p.shape==(4,)
    assert p.sum()==pytest.approx(1.) and np.all(p>=0.)
    assert np.max(np.abs(theta[0]))<=mixture.B
    assert np.max(theta[1])<=mixture.G_HIGH and np.min(theta[1])>=mixture.G_LOW
    assert np.mean(np.abs(theta[0]-truth[0]))<.0015
    assert np.mean(np.abs(theta[1]-truth[1]))<.06


def test_nominal_and_damping_are_unidentifiable_from_an_exact_hold():
    q=np.zeros((13,7));theta,p=mixture.infer(q,q,return_family=True)
    assert p[0]/p[2]==pytest.approx(mixture.PRIOR[0]/mixture.PRIOR[2])
    assert np.max(np.abs(theta[0]))<1.e-14


def test_quadrature_convergence_on_a_separate_deterministic_trace():
    q,y,_=example('both')
    a=mixture.infer(q,y,nodes=161);b=mixture.infer(q,y,nodes=321)
    np.testing.assert_allclose(a,b,rtol=0.,atol=1.e-8)


def test_chunking_and_batch_dimensions_preserve_estimates(monkeypatch):
    q,y,_=example();u=np.broadcast_to(q,(2,3,13,7));z=np.broadcast_to(y,u.shape)
    a=mixture.infer(u,z)
    monkeypatch.setattr(mixture,'CHUNK',1)
    b=mixture.infer(u,z)
    np.testing.assert_allclose(a,b,rtol=0.,atol=1.e-12)
    assert a.shape==(2,3,2,7)


def test_parameters_only_use_the_current_observed_motion():
    q,y,_=example();a=mixture.infer(q,y)
    q2=q.copy();q2[-1]+=.03
    b=mixture.infer(q2,y)
    assert np.max(np.abs(a-b))>.001


def test_training_mixture_has_the_sampler_probabilities():
    np.testing.assert_allclose(mixture.PRIOR,[.12,.88/4,.88/4,.88/2])
    assert mixture.NOISE==.001 and (mixture.B,mixture.G_LOW,mixture.G_HIGH)==(.012,-.4,.6)


@pytest.mark.parametrize('shape',[(12,7),(13,6),(0,13,7)])
def test_invalid_shapes_fail(shape):
    with pytest.raises((ValueError,IndexError)):
        mixture.infer(np.zeros(shape),np.zeros(shape))
