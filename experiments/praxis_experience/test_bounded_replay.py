"""Check decision timing, intervened sensors, probability bounds and two-way comparisons."""
import numpy as np
import pytest

import bounded_audit as audit
import bounded_scores as scoring
import bounded_stream as stream
from bounded_replay import Edit, METHODS, KEYS
from joint_response import inverse


def trace(model,u,z):
    ratio=np.full(7,.1)
    log=[]
    for i in range(len(z)-1):
        c=model(u[i],u[i+1],z[i],ratio)
        log.append([u[i],u[i+1],c,z[i],z[i+1]])
    return np.array(log)


def test_observation_times(monkeypatch):
    rng=np.random.default_rng(981237)
    n=43
    u,z=rng.normal(0,.011,(2,n,7))
    noise=rng.normal(0,.001,(13,7))
    noise[0]=0.
    early=rng.normal(0,.006,(2,7))
    late=-early
    def model(q,y,c,**kwargs):
        # At the next decision only issued commands, measured responses and earlier edits are available.
        np.testing.assert_array_equal(q[0],u[:13])
        np.testing.assert_array_equal(y[0],z[:13]+noise)
        np.testing.assert_allclose(c,audit.actions(u[None,:13],early[None,None])[:,0],rtol=0,atol=1e-16)
        return late[None]
    monkeypatch.setattr(audit.update,"infer",model)
    active=Edit("learned",early,noise)
    log=trace(active,u,z)
    np.testing.assert_array_equal(active.validate(log[:-15],u,z),[early,late])
    np.testing.assert_array_equal(log[:2,2],np.zeros((2,7)))
    for i in range(2,len(log)):
        expected=early if i<12 else late
        np.testing.assert_array_equal(log[i,2],inverse(expected,u[i+1]-u[i],np.full(7,.1)))
    fixed=Edit("learned_fixed",early,noise)
    static=trace(fixed,u,z)
    np.testing.assert_array_equal(static[:12],log[:12])
    assert np.any(static[12:,2]!=log[12:,2])
    delayed=Edit("wait",late,noise)
    delay=trace(delayed,u,z)
    assert not delay[:12,2].any()
    np.testing.assert_array_equal(log[12:],delay[12:])


def test_sensor_refit_uses_intervened_observations():
    rng=np.random.default_rng(537)
    n=2
    u,z,noise=rng.normal(0,.002,(3,n,13,7))
    noise[:,0]=0.
    theta=rng.normal(0,.002,(n,2,2,7))
    positions=np.broadcast_to(z[:,None,None,1:],(n,2,2,12,7)).copy()
    positions[:,:,:,2:]+=.003
    methods=("learned","learned_fixed")
    params=np.zeros((n,2,2,2,2,7))
    params[:]=theta[:,:,None,None]
    for i in range(n):
        for h in range(2):
            reader=Edit("learned",theta[i,h],noise[i])
            x=np.vstack([z[i,:1],positions[i,h,0],np.zeros((1,7))])
            trace(reader,np.vstack([u[i],np.zeros((1,7))]),x)
            params[i,h,0,1]=reader.theta
    assert audit.validate_sensor(u,z,noise,params[:,:,:,0],positions,params,methods=methods)
    positions[:,:,:,8,1]+=.002
    with pytest.raises(AssertionError):
        audit.validate_sensor(u,z,noise,params[:,:,:,0],positions,params,methods=methods)


def test_clip_fraction_and_invalid_event():
    a=np.zeros((1,2,len(METHODS),len(KEYS)))
    params=np.zeros((1,2,len(METHODS),2,2,7))
    a[...,4]=-1.
    a[...,8]=.075
    assert audit.validate_outcomes(a,a[0,0,0],params)==3
    a[...,8]=1.01
    with pytest.raises(ValueError):
        audit.validate_outcomes(a,a[0,0,0],params)
    a[...,8]=.01
    a[...,1]=1.
    with pytest.raises(ValueError):
        audit.validate_outcomes(a,a[0,0,0],params)


def test_alternating_replacement_and_shared_control():
    shape=(stream.BLOCKS,stream.Q,2,len(METHODS),len(KEYS))
    a=np.zeros(shape)
    j=METHODS.index("learned")
    a[:,0:8:2,0,j,0]=1
    a[:,1:8:2,1,j,0]=1
    a[:,8:,0,j,0]=1
    a[:,:,:,j,8]=.01
    stats=scoring.Paired(stream.design()["goal"],replicates=10)
    r=scoring.pairwise(a,stats,"success")
    for key,n in (("exact",3888),("drift",1296)):
        c=r[key]["comparisons"]["learned_minus_replaced"]
        assert c["mean"]==1. and c["wins"]==n and c["ties"]==c["losses"]==0
    for key in ("unrelated","recent","ordinary"):
        assert "learned_minus_replaced" not in r[key]["comparisons"]
        c=r[key]["comparisons"]["learned_minus_local"]
        assert c["mean"]==.5 and c["wins"]==c["ties"]==648 and c["losses"]==0
    f=scoring.pairwise(a,stats,"command_clipped")
    assert "wins" not in f["ordinary"]["comparisons"]["learned_minus_local"]
    assert np.isclose(f["ordinary"]["comparisons"]["learned_minus_local"]["mean"],.01)
