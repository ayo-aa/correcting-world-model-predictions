"""Check marginal information, candidate independence and dimensions."""
from unittest.mock import patch

import numpy as np
import pytest

from test_midpoint_update import rows
import midpoint_data as data
import stereo_update as update
import stereo_score as scoring
from image_tracks import project


def test_single_exposure_and_no_action_substitution():
    d = dict(task=["x"]*4,scene=np.arange(2100,2104),call=[0]*4,cell=[0]*4)
    a = update.exposure(d,17,"random")
    assert (a>0).all()
    selected = update.exposure(d,17,"native")
    np.testing.assert_array_equal(selected,0)
    src = dict(valid=np.ones((4,25,3),bool),change=np.zeros((4,25,3,3)))
    src["valid"][1,a[1],1] = False
    a1 = update.selected(src,a)
    src["change"][:] = 2.
    src["change"][np.arange(4),a] = 0.
    a2 = update.selected(src,a)
    for k in a1:
        np.testing.assert_array_equal(a1[k],a2[k])
    assert not a2["valid"][1,1]
    with pytest.raises(ValueError):
        update.selected(src,a+25)
    with pytest.raises(ValueError):
        update.exposure({**d,"scene":np.arange(2200,2204)},17,"random")


def test_action_specific_correction():
    axis = np.eye(3)*12.
    g = {"screen":np.repeat(axis[None,:,None],3,axis=2)}
    g["grip"] = g["drop"] = g["screen"]
    h = dict(err=np.ones((1,3,3)),local=np.ones((1,3))*.2,raw=np.zeros((1,3)),ok=np.ones((1,3),bool))
    fixed,y = update.candidates(g,h)
    np.testing.assert_allclose(y["local"][0,:,0],.2*axis)
    np.testing.assert_array_equal(y["shift"],1.)
    np.testing.assert_array_equal(fixed["follow"],0.)
    hand = np.array([10.,0.,0.])
    assert np.isclose(update.ratio(np.array([5.,8.,0.]),hand),50./136.)


def test_geometry_before_feedback_has_no_access_to_later_camera():
    h,p,s,v = rows()
    x = data.preview(h,p,s,v)
    with patch.object(data,"project",lambda z:z):
        q = data.actions(p,"large")
    path = q["tip"]
    q["tip"] = project(path)
    before = update.geometry(x,q,path,True)
    x["seen"][:,2] += 300.
    x["dream"][:] = 0.
    after = update.geometry(x,q,path,True)
    for k in before:
        np.testing.assert_array_equal(before[k],after[k])
    with pytest.raises(AssertionError):
        update.geometry(x,q,path+.01)


def test_truth_wins_all_specified_goals():
    r = np.random.default_rng(14)
    pos = r.normal(size=(4,25,3,3))
    truth = dict(mask=np.ones((4,3),bool),physical=pos)
    goals = scoring.goals.goals(r.normal(size=(4,23,3,3)))
    cost = scoring.goals.costs(pos,goals)
    z = scoring.evaluate(pos,truth,goals,cost,"large")
    assert np.allclose(z[:,:4],0.)
    for k in scoring.METRICS:
        np.testing.assert_allclose(z[:,scoring.OUTPUTS.index(k)],cost[k].min(1).mean((1,2)))
    np.testing.assert_allclose(z[:,scoring.OUTPUTS.index("damage")],0.)
