"""Verify binocular displacement, visibility and handling of duplicate movements."""
import numpy as np
import pytest

import stereo_observations as data
from sensor_geometry import pixels,fingers
from test_midpoint_update import rows
from goal_weighting import weights


def test_single_measurement_and_missing_endpoint():
    h,_,_,_ = rows()
    h[:,:,3:7] = [0.,1.,0.,0.]
    point = fingers(h)[:,:,None]+np.array([[0.,0.,-.04],[.01,0.,-.04],[0.,-.015,-.05]])
    change = np.linspace([0.,0.,0.],[.003,.001,.002],num=10)
    point = point+change[None,:,None]
    view = np.zeros((len(h),10,3,2,8))
    view[...,0] = 1.
    view[...,1:3] = pixels(np.broadcast_to(h[:,:,None],(*point.shape[:-1],8)),point)
    f = view.transpose(0,1,3,2,4)
    b = data.motion(h,f)
    assert b["valid"].all()
    np.testing.assert_allclose(b["change"],np.broadcast_to(1000.*change[None,1:,None],b["change"].shape),atol=1.e-7)
    f[0,0,1,2,0] = 0.
    f[1,2,1,1,0] = 0.
    z = data.motion(h,f)
    assert not z["valid"][0,:,2].any() and not z["valid"][1,1,1]
    assert z["valid"][1,2,1] and np.all(z["change"][0,:,2]==0.)
    with pytest.raises(ValueError):
        data.locate(h[:,:2],f)


def test_equal_weight_per_target_location():
    a = np.zeros((2,4,3,3))
    a[:,3,2,0] = 1.
    a[:,1,2,0] = .01
    p = weights(a,.1)
    np.testing.assert_allclose(p.sum(1),1.)
    np.testing.assert_allclose(p[0,:,2],[1/6,1/6,1/6,.5])
    np.testing.assert_allclose(p[...,1],.25)
    np.testing.assert_allclose(weights(a,0.),.25)
    with pytest.raises(ValueError):
        weights(a,-1.)
