import numpy as np
from arm_coupling import coefficient,tool,measured
from arm_limits import optimum,limits


def test_nonnegative_fraction_and_invalid_observation():
    arm=np.array([[10.,0.],[0.,10.]])
    obj=np.array([[[-15.,0.],[10.,0.]],[[4.,5.],[1.,25.]]])
    seen=coefficient(obj,arm)
    np.testing.assert_allclose(seen,[[0.,100/100.5],[50/100.5,1.]])
    missing=coefficient(obj,arm,valid=np.zeros((2,2),bool))
    np.testing.assert_array_equal(missing,0.)


def test_pose_formats_agree_for_rotation():
    # 90 degrees around the x-axis rotates the local tool axis to negative y.
    q=np.array([[1.,1.,.45,np.sqrt(.5),np.sqrt(.5),0.,0.,.1]])
    pose=np.array([[1.,1.,.45,1.,0.,0.,0.,0.,-1.,0.,1.,0.]])
    np.testing.assert_allclose(measured(q),tool(pose))


def test_floor_for_mixed_responses():
    q=np.array([[[[24.,0.,0.],[0.,24.,0.],[0.,0.,24.],[0.,0.,12.]]]])
    obj=q*np.array([-.5,1.,1.,1.])[None,None,:,None]
    z,k=limits(obj,q)
    np.testing.assert_allclose(k,1.,atol=1.e-6)
    np.testing.assert_allclose(z["common"].mean(),9.,atol=1.e-6)
    np.testing.assert_allclose(z["separate"].mean(),3.,atol=1.e-6)
    np.testing.assert_allclose(z["unrestricted"].mean(),0.,atol=1.e-6)
    k,cost=optimum(.3*q,q)
    np.testing.assert_allclose(k,.3,atol=1.e-6)
    np.testing.assert_allclose(cost,0.,atol=1.e-6)
