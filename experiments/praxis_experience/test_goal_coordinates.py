"""Check the two camera directions, omitted depth, decision ties and goal accounting."""
import numpy as np
import pytest

import goal_coordinates as coord
from image_tracks import project
from midpoint_score import probability


def test_depth_preserves_projection_and_recovers_third_dimension():
    p = np.array([[.6,.1,.2],[.55,-.2,.04],[.3,0.,.35]])
    jac,inv,ray = coord.calibration(p)
    rng = np.random.default_rng(72147)
    act = rng.normal(0.,7.,(3,9,3,3))
    projected = coord.transform(jac,act)
    bias = rng.normal(0.,13.,(3,9,3,1))*ray[:,None,None]
    delta = coord.lift(projected,act,inv,ray)
    np.testing.assert_allclose(delta,act,atol=1.e-8)
    np.testing.assert_allclose(coord.lift(projected,act+bias,inv,ray),act+bias,atol=1.e-8)
    np.testing.assert_allclose(coord.transform(jac,delta+bias),projected,atol=1.e-8)
    s = p[:,None,None]+bias*.001
    np.testing.assert_allclose(project(s),np.broadcast_to(project(p)[:,None,None],s.shape[:-1]+(2,)),
                               atol=1.e-8)
    with pytest.raises(ValueError):
        coord.lift(projected[...,:1],act,inv,ray)
    with pytest.raises(ValueError):
        coord.calibration(p[:,:2])


def test_perfect_pixel_goal_can_be_far_away_in_depth():
    p = np.broadcast_to([.6,0.,.22],(1,3,3))
    ray = coord.normal(p-coord.EYE)
    right = coord.normal(np.cross(ray,[0.,0.,1.]))
    def observation(new):
        return dict(physical=new,mask=np.ones((1,3),bool),
                    truth=project(p[:,None]+.001*new)-project(p[:,None]))
    base = 1.*right
    choices = observation(np.stack((base,20.*ray),1))
    targets = observation(np.stack((base,0.*right),1))
    z,incidence = coord.bounds(choices,targets,p)
    np.testing.assert_allclose(z["pixel"],20.)
    np.testing.assert_allclose(z["original"],1.)
    np.testing.assert_allclose(z["physical"],1.)
    np.testing.assert_allclose(z["total"],z["parallel"],atol=1.e-8)
    np.testing.assert_array_equal(z["harm5"],1.)
    assert incidence[0]


def test_single_color_goals_and_ties():
    mm = np.zeros((2,4,6,3))
    mm[:,2,0,0] = 3.
    mm[:,3,0,0] = 5.
    p = np.zeros((2,4,3,3))
    p[:,2:,0] = [5.,0.,0.]
    goals = coord.goals(p)
    assert set(goals)==set(coord.GOALS)
    assert goals["axis5"].shape==(2,6,3,3)
    selected = coord.choose(p,goals["axis5"],mm,np.array([[1,0,0],[0,1,0]],bool))
    np.testing.assert_allclose(selected,[4./6.,0.])
    np.testing.assert_array_equal(probability(np.zeros_like(mm))[:,0],1.)
    with pytest.raises(ValueError):
        coord.choose(p[...,:2],goals["axis5"],mm,np.ones((2,3),bool))
