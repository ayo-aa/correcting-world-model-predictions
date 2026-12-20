"""Check the command bounds, zero-goal invariance and search criterion."""
from dataclasses import replace
import numpy as np
import pytest

import retarget as m


def synthetic():
    s=np.zeros((2,m.H,13),dtype=np.float32)
    s[:,:,:3]=(.52,0.,.23)
    s[:,:,3:12]=np.eye(3).ravel()
    s[:,:,12]=.4
    now=np.zeros((2,2,2,3,8))
    movie=np.zeros((2,3,2,2,3,8))
    pose=np.tile(np.array([.52,0.,.23,1.,0.,0.,0.,.4]),(2,1))
    goal=np.zeros((2,3,2))
    goal[:,0]=np.array([[1.,-.5],[-1.,.5]])
    return m.Request(pose,now,movie,s,goal,np.tile(np.array([True,False,False]),(2,1)))


def test_bounds():
    a=synthetic()
    z=m.limit(np.random.default_rng(6).standard_normal((2,15,4))*2)
    q=m.commands(a.command,z)
    np.testing.assert_array_equal(q[:,:,0],np.broadcast_to(a.command[:,None,0],q[:,:,0].shape))
    np.testing.assert_array_equal(q[:,:,:,3:12],np.broadcast_to(a.command[:,None,:,3:12],q[:,:,:,3:12].shape))
    assert np.max(np.linalg.norm(q[...,:3]-a.command[:,None,:,:3],axis=-1))<=m.SCALE+1.e-7
    assert np.max(abs(q[...,12]-a.command[:,None,:,12]))<=m.GRIP+1.e-7
    with pytest.raises(ValueError):
        m.commands(a.command,np.ones((2,1,4)))


def test_landmark():
    x=synthetic()
    p,y=m.optimize(x,"hand",{})
    assert np.linalg.norm(y-x.goal)<.1
    np.testing.assert_allclose(p[:,3],0.,atol=1.e-12)
    for query in (replace(x,goal=x.goal*0.),replace(x,goal=x.goal*0.,included=x.included&False)):
        q,z=m.optimize(query,"hand",{})
        np.testing.assert_array_equal(q,0.)
        np.testing.assert_array_equal(z,0.)
    with pytest.raises(ValueError):
        replace(x,included=x.included&False).check()


def test_no_grip():
    x=synthetic()
    x.now[...,0]=1.
    x.now[...,1:3]=[200.,120.]
    w={"video-random":np.ones(35)}
    p,_=m.optimize(x,"video-random",w,close=False)
    np.testing.assert_array_equal(p[:,3],0.)
    with pytest.raises(ValueError):
        m.optimize(x,"unknown",w)
