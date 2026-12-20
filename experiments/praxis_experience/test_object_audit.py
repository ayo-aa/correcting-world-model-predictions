import numpy as np
from object_audit import object_weights


def test_distance_ranking_requires_starting_detection():
    masks=np.array([[0,0,1],[1,1,1],[1,1,1],[1,1,1]],bool)
    valid=np.array([[0,0,1],[0,1,1],[0,0,0],[1,1,1]],bool)
    dist=np.array([[0.,0.,10.],[1.,8.,10.],[8.,5.,3.],[3.,2.,2.]])
    y=np.zeros((4,2,3,4,3))
    y[1,:,2,:,0]=2.
    w=object_weights(masks,dist,valid,y)
    a=w["visible_nearest"][:,0,:,0]
    np.testing.assert_allclose(a,[[0,0,1],[0,1,0],[1/3]*3,[0,.5,.5]])
    np.testing.assert_array_equal(w["most_affected"][1,0,:,0],[0,0,1])
    np.testing.assert_allclose(w["most_affected"][0,1,:,0],[0,0,1])
    z=object_weights(masks,dist,valid,-y[:,::-1,::-1])
    np.testing.assert_array_equal(z["visible_nearest"],w["visible_nearest"])
