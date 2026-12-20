import numpy as np
import pytest

from drive_response import DELAYS, REGIMES, transmit, response, filter_commands
from drive_control import menu, response_loss, optimize, robust, HYPOTHESES


def task():
    rng=np.random.default_rng(533)
    u=rng.uniform(0.,1.,size=(67,13)).astype("f4")
    u[:21,12]=0.
    u[21:30,12]=1.
    u[30:39,12]=0.
    return u[:21],u[21:]


def test_response():
    past,plan=task()
    for d,r in HYPOTHESES:
        actual=transmit(past,plan,d,r)
        np.testing.assert_array_equal(actual[:,:12],np.concatenate([past,plan])[len(past)-d:len(past)-d+len(plan),:12])
        x=past[-1,12]
        for y,z in zip(plan[:,12],actual[:,12],strict=True):
            x=response(float(x),float(y),r)
            assert x==z
        assert actual[0,12]==r[0]
    np.testing.assert_array_equal(transmit(past,plan,0,(1.,1.)),plan)
    with pytest.raises(ValueError):
        transmit(past,plan,22,REGIMES[0])
    with pytest.raises(ValueError):
        response(0.,1.,(.25,0.))


def test_derivative():
    rng=np.random.default_rng(20261)
    u=rng.uniform(.05,.95,(12,12))
    g=rng.uniform(.05,.95,(12,12))
    rates=np.asarray([r for d,r in HYPOTHESES])
    y0=np.repeat(.25,12)
    cost,grad,f=response_loss(u,y0,rates,g)
    for k in range(12):
        eps=np.zeros_like(u)
        eps[:,k]=1.e-6
        delta=(response_loss(u+eps,y0,rates,g)[0]-response_loss(u-eps,y0,rates,g)[0])/2.e-6
        np.testing.assert_allclose(grad[:,k],delta,atol=1.e-8,rtol=1.e-6)
    for idx,r in enumerate(rates):
        assert f[idx]==filter_commands(y0[idx],u[idx],r)[-1]
    for shared in [True,False]:
        v,f=optimize(y0,rates,g,shared)
        assert (v>=0).all() and (v<=1).all()
        start=np.broadcast_to(g.mean(0),g.shape).copy() if shared else g
        cost0=response_loss(start,y0,rates,g)[0]
        c,_,last=response_loss(v,y0,rates,g)
        np.testing.assert_array_equal(f,last)
        if shared:
            assert c.mean()<=cost0.mean()
        else:
            assert (c<=cost0).all()


def test_inputs_and_chunk_boundary():
    p,u=task()
    result=menu(p,u)
    np.testing.assert_array_equal(result[0,0],u)
    for i,d in enumerate(DELAYS):
        np.testing.assert_array_equal(result[i,0,:,12],transmit(p,u,0,(1.,1.))[:,12] if d==0
                                     else np.r_[p[-d:,12],u[:-d,12]])
        for r in range(len(REGIMES)):
            np.testing.assert_array_equal(result[i,r,:,:12],u[:,:12])
    alt=u.copy()
    alt[12:,12]=1.-alt[12:,12]
    alt[12:,:12]+=1.
    for fn in (menu,robust):
        a,b=fn(p,u),fn(p,alt)
        np.testing.assert_array_equal(a[...,:12,:],b[...,:12,:])
        assert (a[...,12]>=0).all() and (a[...,12]<=1).all()
