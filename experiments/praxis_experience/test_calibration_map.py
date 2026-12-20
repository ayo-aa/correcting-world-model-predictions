import numpy as np
import pytest
from calibration_map import HOME,R0,UNIT,FAMILIES,regime,transmit,inverse,residual


def home():
    q=np.eye(3)
    q[:2,:2]=R0
    q[2,2]=-1
    return np.r_[HOME,.48,q.ravel()]


def test_home_and_independent_axes():
    q=home()
    b=np.arange(1,7)
    np.testing.assert_allclose(residual(q,b),[1.,2.],atol=1.e-12)
    q[0]+=UNIT
    np.testing.assert_allclose(residual(q,b),[4.,6.],atol=1.e-12)
    assert np.array_equal(transmit(home(),np.zeros(6)),home())


def test_inverse_recovers_nominal_trajectory():
    rng=np.random.default_rng(581)
    u=np.tile(home(),(40,1))
    u[:,:2]+=rng.uniform([0,-.2],[.29,.2],size=(40,2))
    t=rng.uniform(-.9,.9,40)
    u[:,3:].reshape(-1,3,3)[:,:2,:2]=np.stack([np.cos(t),-np.sin(t),
            np.sin(t),np.cos(t)],1).reshape(-1,2,2)@R0
    for name in FAMILIES:
        b,rad=regime(19,name)
        est=inverse(u,b,100.,rad)
        np.testing.assert_allclose(transmit(est,b,rad),u,atol=1.e-10)
        np.testing.assert_array_equal(est[:,2:],u[:,2:])
    with pytest.raises(ValueError):inverse(u,np.array([0,0,-200.,0.,0.,0.]))


def test_limit_bounds_each_command():
    raw=home()
    b=np.array([30,40,0,0,0,0])
    assert np.isclose(np.linalg.norm(inverse(raw,b,12.)-raw),.012)
    with pytest.raises(KeyError):regime(11,"incompatible")
