import numpy as np
import pytest
from calibration_belief import (
    prior,score,normal_rule,disagreement,predict,conditional,metric,update,NOISE
)
from calibration_probes import free_pose,POSES
from calibration_map import features


def bank():
    return features(np.stack([free_pose(*p)[-1,:12] for p in POSES]))


def test_prior_preserves_second_moments():
    np.testing.assert_allclose(prior().variance(),prior(True).variance())
    np.testing.assert_equal(prior().estimate(),np.zeros(6))


def test_measurement_update_is_exact_and_order_independent():
    b=prior()
    x=bank()
    y0,y1=np.array([8.,-11.]),np.array([8.3,-10.7])
    a=update(update(b,x[1],y1),x[0],y0)
    c=update(update(b,x[0],y0),x[1],y1)
    for v,w in zip(a,c,strict=True):np.testing.assert_allclose(v,w,atol=1.e-9)
    assert a.probability[1]>.95
    np.testing.assert_allclose(a.estimate()[:2],[8.15,-10.85],atol=.1)
    np.testing.assert_allclose(update(b,x[0],y0).mean[1,:2],y0*81./(81.+NOISE**2))
    assert np.linalg.eigvalsh(a.variance()).min()>-1.e-9


def test_single_model_risk_does_not_depend_on_future_reading():
    b=prior(True)
    x=bank()
    g=metric(x)
    expected=np.array([update(b,q,np.array([.33,1.])).risk(g) for q in x])
    np.testing.assert_allclose(score(b,x,g),expected)
    assert (score(b,x,g)<b.risk(g)).all()
    assert np.all(disagreement(b,x)>0.)


def test_risk_agrees_with_monte_carlo_integration():
    x=bank()
    g=metric(x)
    b=update(prior(),x[6],np.array([12.,4.]))
    q=x[[0,3,6]]
    rng=np.random.default_rng(325234)
    n=45000
    k=rng.choice(5,size=n,p=b.probability)
    pred=predict(b,q)
    perturb=np.einsum("cnij,nj->cni",np.linalg.cholesky(pred.cov)[:,k],rng.standard_normal((n,2)))
    w,m=conditional(b,pred,pred.mean[:,k]+perturb)
    center=np.einsum("cnk,cnki->cni",w,m)
    spread=m-center[:,:,None,:]
    cov=pred.posterior[:,None]+spread[...,None]*spread[...,None,:]
    result=np.einsum("cnk,cnkij,ij->cn",w,cov,g)
    np.testing.assert_allclose(score(b,q,g,order=25),result.mean(1),rtol=.06,atol=.25)


def test_quadrature_moments():
    pts,weights=normal_rule(9)
    np.testing.assert_allclose(np.einsum("n,ni,nj->ij",weights,pts,pts),np.eye(2),atol=1.e-12)
    with pytest.raises(ValueError):normal_rule(0)
