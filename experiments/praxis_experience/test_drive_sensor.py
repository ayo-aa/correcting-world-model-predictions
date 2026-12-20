import numpy as np
import pytest
import torch

import drive_evidence as belief
import drive_sensor as sensor
from drive_response import REGIMES, filter_commands


def fixture(n=3):
    rng=np.random.default_rng(331)
    past=rng.normal(size=(n,6,13))
    past[...,12]=rng.random(past.shape[:2])
    hand=rng.random((n,7,11))
    hand[...,4:7]=hand[...,:3]+[0.,0.,sensor.OFFSET]
    requests=rng.random((n,5,12,13))
    requests[...,3:12]=np.eye(3).reshape(9)
    return sensor.Proposals(past,hand,requests)


def test_unknown_parameters_do_not_enter_prediction():
    x=fixture()
    values=sensor.filtered(x)
    for i in range(len(x.past)):
        for j,r in enumerate(REGIMES):
            for k in range(5):
                obs=filter_commands(x.past[i,-1,-1],x.request[i,k,:,-1],r)
                np.testing.assert_array_equal(values[i,j,k],obs)
    np.testing.assert_allclose(sensor.pinch(x.request),x.request[...,:3]+[0.,0.,sensor.OFFSET])


def test_proposals_refuse_invalid_geometry():
    x=fixture()
    x.before[0,0,4]+=1
    with pytest.raises(ValueError):
        sensor.Proposals(x.past,x.before,x.request)


def test_shared_causal_history():
    x=fixture()
    y=np.concatenate([sensor.geometry(x)[:,0],sensor.filtered(x)[:,0,...,None]],-1)
    net=sensor.Closure().eval()
    rule=sensor.static_fit(x,y)
    first=sensor.predict(x,rule,[net])
    x.request[:,:,7:,-1]=0.
    last=sensor.predict(x,rule,[net])
    for k in first:
        np.testing.assert_array_equal(first[k][:,:,:,:7],last[k][:,:,:,:7])
    with pytest.raises(ValueError):
        sensor.static_fit(x,y[:,None])
    assert sum(p.numel() for p in net.parameters())==3553


def test_posterior_matches_explicit_assignments():
    a,b=np.random.default_rng(13).normal(size=(2,12))
    probs=belief.posterior(a,b)
    ref=[]
    for d in (0,4,8):
        for c,o in ((0,0),(1,0),(0,2),(1,2)):
            ref.append(sum(np.exp(a[d*i+c*j+o*k]+b[d*(1-i)+c*(1-j)+o*(1-k)])
                for i in (0,1) for j in (0,1) for k in (0,1)))
    np.testing.assert_allclose(probs,np.array(ref)/sum(ref))
    assert belief.BOTH.sum()==32
    np.testing.assert_array_equal(belief.SPLIT[7,5],[1,6])


def test_independent_episode_composition():
    y=np.eye(12)[None,:,None,:]*500.
    data=belief.decisions(np.broadcast_to(y,(24,12,2,12)),True)
    result=belief.accuracy(data)
    assert result["combined"]["joint"]["both"]==1.
    assert result["whole"]["joint"]["both"]==0.
    assert result["recent"]["joint"]["full"]==pytest.approx(.375)
    assert result["independent"]["joint"]["full"]==pytest.approx(1/12)
    np.testing.assert_array_equal(data["combined"],belief.constants(0)["informed"])
    data=belief.decisions(np.zeros((24,12,2,12)))
    np.testing.assert_array_equal(data["combined"],belief.constants(0)["original"])


def test_likelihood_is_squared_error_on_measured_fields():
    rng=np.random.default_rng(173)
    pred=rng.normal(size=(2,12,5,12,4))/.2
    obs=rng.normal(size=pred.shape)
    scale=np.array([1.,1.,2.,.5])
    eps=rng.normal(size=(2,12,4,1,12,4))
    scores=belief.log_scores(obs,pred,scale,eps)
    error=((obs[:,:,None,:,:,None,:]-pred.transpose(0,2,3,1,4)[:,None,None])*belief.SCALE+
           eps[...,None,:])/scale
    direct=-.5*(error**2).sum((-1,-3))
    np.testing.assert_allclose(scores,direct-direct.max(-1,keepdims=True),rtol=1.e-9,atol=1.e-5)


def test_active_probe_uses_forecast_variation_only():
    pred=np.zeros((2,12,5,12,4))
    pred[:,0,3]=1.
    choose=belief.planned_second(np.zeros((2,12,2,12)),pred,np.ones(4))
    assert np.all(choose==3)
