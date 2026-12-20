"""Independent density integration and prefix-estimator parity checks."""
import os
from pathlib import Path
import numpy as np
import pytest
from scipy.integrate import quad, dblquad
from scipy.special import logsumexp
from scipy.stats import norm
import joint_mixture as full
import joint_prefix as prefix


def generate(n=3,k=12):
    rng=np.random.default_rng(905)
    q=np.cumsum(rng.normal(0.,.02,(n,k+1,7)),axis=1)
    y=q+rng.normal(0.,.004,q.shape)
    return q,y


def scalar_prediction(q,initial,b,g):
    rho=np.exp(-1/(1.5*(1+g))); e=initial-q[0]; out=[]
    for t in range(1,len(q)):
        e=rho*e+(1-rho)*(b-1.5*g*(q[t]-q[t-1]))
        out.append(q[t]+e)
    return np.array(out)


def direct_evidence(q,y,noise):
    """Integrate each continuous parameter independently with scipy quadrature."""
    family=np.zeros((7,4))
    for j in range(7):
        def density(b,g):
            pred=scalar_prediction(q[:,j],y[0,j],b,g)
            return np.exp(norm.logpdf(y[1:,j],loc=pred,scale=noise).sum())
        family[j,0]=density(0.,0.)
        family[j,1]=quad(lambda b:density(b,0.),-.012,.012,epsabs=1.e-9,epsrel=1.e-10)[0]/.024
        family[j,2]=quad(lambda g:density(0.,g),-.4,.6,epsabs=1.e-9,epsrel=1.e-10)[0]
        family[j,3]=dblquad(lambda b,g:density(b,g),-.4,.6,lambda _: -.012,lambda _: .012,
                            epsabs=1.e-8,epsrel=1.e-9)[0]/.024
    return logsumexp(np.log([.12,.22,.22,.44])+np.log(family).sum(0))


@pytest.mark.parametrize('k',[1,3])
def test_mixture_evidence_matches_independent_parameter_integration(k):
    q,y=generate(1,k)
    _,evidence=prefix.infer(q,y,noise=.02,return_log=True)
    assert evidence[0]==pytest.approx(direct_evidence(q[0],y[0],.02),abs=1.e-9)


def test_twelve_tick_estimates_reproduce_existing_estimator():
    q,y=generate(11)
    np.testing.assert_allclose(prefix.infer(q,y),full.infer(q,y),atol=1.e-13,rtol=0.)


@pytest.mark.parametrize('k',range(1,13))
def test_all_prefix_lengths_return_finite_shapes_and_evidence_bounds(k):
    q,y=generate(2,k)
    theta,evidence=prefix.infer(q,y,return_log=True)
    assert theta.shape==(2,2,7) and evidence.shape==(2,)
    assert np.isfinite(theta).all() and np.isfinite(evidence).all()
    assert np.max(np.abs(theta[:,0]))<=.012
    nominal=prefix.candidate_log_likelihood(q,y,np.zeros((2,1,2,7)),noise=.001)[:,0]
    assert np.all(evidence>=np.log(.12)+nominal-1.e-10)
    assert np.all(evidence<=-7*k*np.log(.001*np.sqrt(2*np.pi))+1.e-10)


@pytest.mark.parametrize('k',[1,5,12])
def test_candidate_density_matches_independent_recursion_and_gaussian_pdf(k):
    q,y=generate(2,k); rng=np.random.default_rng(11)
    candidates=np.empty((2,8,2,7));candidates[:,:,0]=rng.uniform(-.025,.025,(2,8,7))
    candidates[:,:,1]=rng.uniform(-.6,.85,(2,8,7))
    actual=prefix.candidate_log_likelihood(q,y,candidates,noise=.003)
    expected=np.zeros((2,8))
    for i in range(2):
        for m in range(8):
            for j in range(7):
                pred=scalar_prediction(q[i,:,j],y[i,0,j],*candidates[i,m,:,j])
                expected[i,m]+=norm.logpdf(y[i,1:,j],loc=pred,scale=.003).sum()
    np.testing.assert_allclose(actual,expected,atol=2.e-10,rtol=0.)


def test_candidate_normalization_counts_every_joint_and_post_measurement():
    q=np.zeros((2,8,7));candidates=np.zeros((2,4,2,7))
    first=prefix.candidate_log_likelihood(q,q,candidates,noise=.001)
    second=prefix.candidate_log_likelihood(q,q,candidates,noise=.002)
    np.testing.assert_allclose(first,-49*np.log(.001*np.sqrt(2*np.pi)),atol=1.e-12)
    np.testing.assert_allclose(second-first,-49*np.log(2),atol=1.e-12)


def test_initial_measurement_is_conditioned_and_has_no_separate_density():
    q=np.zeros((1,2,7)); y=q.copy(); y[:,0]=.1
    y[:,1]=.1*np.exp(-1/1.5)
    value=prefix.candidate_log_likelihood(q,y,np.zeros((1,1,2,7)),noise=.001)
    assert value[0,0]==pytest.approx(-7*np.log(.001*np.sqrt(2*np.pi)),abs=1.e-12)


def test_candidate_chunking_keeps_episode_candidate_associations(monkeypatch):
    q,y=generate(5,9);rng=np.random.default_rng(8)
    p=rng.uniform(-.01,.01,(5,13,2,7));p[:,:,1]*=20
    expected=prefix.candidate_log_likelihood(q,y,p,noise=.004)
    expected_theta=prefix.infer(q,y)
    monkeypatch.setattr(prefix,'CHUNK',2);monkeypatch.setattr(prefix,'CANDIDATE_CHUNK',3)
    np.testing.assert_array_equal(prefix.candidate_log_likelihood(q,y,p,noise=.004),expected)
    np.testing.assert_allclose(prefix.infer(q,y),expected_theta,atol=1.e-13,rtol=0.)


def test_noise_changes_mixture_posterior_and_proper_evidence():
    q,y=generate(1,4)
    a,la=prefix.infer(q,y,noise=.001,return_log=True)
    b,lb=prefix.infer(q,y,noise=.02,return_log=True)
    assert not np.allclose(a,b) and la[0]!=lb[0]


@pytest.mark.parametrize('noise',[0.,-1.,float('nan'),float('inf'),[.001]])
def test_invalid_noise_is_rejected(noise):
    q,y=generate(1,1)
    with pytest.raises(ValueError): prefix.infer(q,y,noise=noise)
    with pytest.raises(ValueError): prefix.candidate_log_likelihood(q,y,np.zeros((1,1,2,7)),noise=noise)


@pytest.mark.parametrize('shape',[(1,1,7),(1,14,7),(1,3,6),(3,7),(0,3,7)])
def test_invalid_prefix_shape_is_rejected(shape):
    with pytest.raises(ValueError): prefix.infer(np.zeros(shape),np.zeros(shape))


@pytest.mark.parametrize('bad',['shape','damping','nan'])
def test_invalid_candidates_fail(bad):
    q,y=generate(1,2);p=np.zeros((1,3,2,7))
    if bad=='shape':p=p[0]
    if bad=='damping':p[:,:,1]=-1.
    if bad=='nan':p[0,0,0,0]=np.nan
    with pytest.raises(ValueError):prefix.candidate_log_likelihood(q,y,p,noise=.001)


def test_real_practice_prefixes_and_full_estimator_parity():
    if not os.environ.get('JOINT_SCORE_T'):
        pytest.skip('Set JOINT_SCORE_T to check archived practice prefixes')
    path=Path(os.environ['JOINT_SCORE_T'])/'runs/joint-probe-practice-v1/practice-43000-lift_cube.npz'
    with np.load(path,allow_pickle=False) as z:
        q=np.broadcast_to(z['joint'][0],(25,13,7)).copy();y=z['observed'][:,0].copy()
    y[:,1:]+=np.random.default_rng(719).normal(0.,.001,(25,12,7))
    old=full.infer(q,y);new,log=prefix.infer(q,y,return_log=True)
    np.testing.assert_allclose(old,new,atol=1.e-12,rtol=0.)
    for k in [1,2,4,8]:
        theta,evidence=prefix.infer(q[:,:k+1],y[:,:k+1],return_log=True)
        assert theta.shape==(25,2,7) and np.isfinite(evidence).all()
        likelihood=prefix.candidate_log_likelihood(q[:,:k+1],y[:,:k+1],old[:,None],noise=.001)
        assert likelihood.shape==(25,1) and np.isfinite(likelihood).all()
