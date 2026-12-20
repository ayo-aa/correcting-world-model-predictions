"""Check the calibrated comparison on an exact projection and missing colors."""
import numpy as np
from practice_effect import screen_paths,IDX
from reliability_contents import calibrated,inputs,VARIANTS
from test_practice_effect import synthetic


def test_gripper_projection():
    d,_=synthetic(4)
    arm=d["commands"][:,0]
    start,tip,first,_=screen_paths(d["hand"],arm[:,None])
    current=d["now"][:,0,0].copy()
    current[:,0,1:3]=start
    current[:,1,1:3]=tip[:,0,8]
    current[:,2,0]=0
    c=calibrated(d["hand"],arm,current)
    np.testing.assert_allclose(c[:,0,2],0.)
    np.testing.assert_allclose(c[:,1,3],0.)
    np.testing.assert_array_equal(c[:,2],0.)
    np.testing.assert_allclose(c[:,0,5],1.)
    np.testing.assert_allclose(c[:,0,-6:].reshape(4,3,2),(tip[:,0,IDX]-start[:,None])*first[:,None,None])


def test_geometry_ignores_future():
    d,_=synthetic(4)
    x=dict(call=np.arange(4),palm=d["hand"],now=np.zeros((4,14,52,3)),
           movement=np.zeros((4,3,2)),guess=np.zeros((4,3,14,52,3)),
           commands=np.pad(d["commands"][:,0],((0,0),(0,3),(0,0))))
    current=d["now"][:,0,0]
    movie=d["video"][:,:,0,0]
    a=inputs(x,current,movie)
    b=inputs(dict(x,movement=x["movement"]+15.,guess=x["guess"]+2.),current,movie+1.)
    assert tuple(a)==VARIANTS
    for k in VARIANTS:
        assert np.array_equal(a[k],b[k])==(k in ("basic","geometry"))
