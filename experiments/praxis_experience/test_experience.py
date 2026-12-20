"""Unit tests for the experiment interfaces, independent of cluster access."""
from __future__ import annotations

import numpy as np
import pytest

from continuous_plan import Support, decisions, goal_draw, inputs, segments
from continuous_controls import ALL, full_plan
from continuous_score import RADIUS_MM, novel, score_hold
from continuous_physics import CALIBRATION, LAYOUTS, WORLDS, conditions
from grip_replay import calibrated
from grip_transfer import inverse, prefer_identity, UNCHANGED, COMMON
from image_tracks import project, between
from native_readout import lag
from surface_analysis import bootstrap, observe, QUERY, Q0


def test_disjoint_experiments():
    assert len(LAYOUTS)==len(set(LAYOUTS))==64
    assert set(CALIBRATION).isdisjoint(QUERY)
    assert len(set(QUERY+CALIBRATION))==len(ALL)
    for s in LAYOUTS:
        x=conditions(s)
        np.testing.assert_array_equal(x,conditions(s))
        assert x.shape==(WORLDS,2)
        assert (x[:,1]==.18).sum()==1
    goals=goal_draw(len(LAYOUTS)*WORLDS)
    assert np.all(goals[:,0,0]<goals[:,1,0])


def test_observer_reads_only_permitted_calibration_data():
    g=np.random.default_rng(945)
    x=Support(g.random((12,3)),np.arange(12),g.random((12,Q0,21,6)),g.random((12,Q0,2)))
    z=inputs(x,2)
    irrelevant=[k for k in range(Q0) if k not in (0,2)]
    x.trace[:,irrelevant]=np.nan
    x.endpoint[:,irrelevant]=np.nan
    np.testing.assert_array_equal(z,inputs(x,2))
    for p in (-1,Q0,Q0+3):
        with pytest.raises(IndexError):
            observe(x,p,"distance")


def test_projected_stroke_meets_linear_target():
    q=np.asarray(QUERY)
    truth=np.c_[q[:,0],np.zeros(len(q))]
    goals=np.array([[[86.25,0],[106.3,0]]])
    act,out=decisions(truth[None],goals,True)
    np.testing.assert_allclose(out,goals)
    np.testing.assert_allclose(act[0,:,0],goals[0,:,0])
    restricted,_=decisions(truth[None],goals,False)
    assert not novel(restricted).any()
    assert novel(act).all()
    i,j=segments()
    assert np.all(q[i,1]==q[j,1])
    assert np.all(q[i,0]<q[j,0])
    full=np.c_[ALL[:,0],np.zeros(len(ALL))]
    np.testing.assert_allclose(full_plan(full[None],goals,True)[...,0],goals[...,0])
    assert not novel(full_plan(full[None],goals,False)).any()


def test_duplicate_predictions_do_not_divide_by_zero():
    pred=np.ones((2,len(QUERY),2))
    chosen,x=decisions(pred,goal_draw(2),True)
    assert np.isfinite(chosen).all() and (x==1).all()


def test_hold_at_boundary_and_interference():
    r=RADIUS_MM
    target=np.zeros((3,2))
    y=np.array([[r,0.,0.],[r+1.e-5,0.,0.],[0.,0.,0.]])
    flags=np.zeros((3,5))
    flags[-1,2]=1
    _,ok=score_hold(y,flags,target)
    assert ok.tolist()==[True,False,False]
    y[0,2]=.1
    with pytest.raises(ValueError,match="ambiguous"):
        score_hold(y,flags,target)


def test_cluster_resampling_cannot_count_duplicates_as_independent():
    seed=np.array([0,1,2,3])
    d=np.array([-.2,.3,.5,.8])
    x=bootstrap(seed,d)
    z=bootstrap(seed.repeat(100),d.repeat(100))
    np.testing.assert_allclose(x,z)


def test_actuator_clips_both_before_and_after_gain():
    req=np.array([-.1,0.,.2,.9,1.1])
    np.testing.assert_allclose(calibrated(req,1.25,.8),[0,0,.2,.8,.8])
    assert np.max(calibrated(req,1.1,1.2))<=1.
    assert prefer_identity(np.ones(len(COMMON)))==UNCHANGED
    i=inverse(np.array([.88,1.,1.12]))
    np.testing.assert_allclose(COMMON[i],[1.10,1.,.90])


def test_projected_center_and_visibility():
    np.testing.assert_allclose(project(np.array([.58,0.,.16])),[207.5,111.5],atol=1.e-6)
    first=np.array([[1.,202.,120.,150.],[0,0,0,0]])
    later=np.array([[1.,205.,124.,175.],[1.,220.,129.,120.]])
    v=between(first,later)
    np.testing.assert_allclose(v[0,:4],[1.,3.,4.,5.])
    np.testing.assert_array_equal(v[1],np.zeros(5))


class ToyPanel:
    group=np.array([0,0,0,1,1])
    horizon=np.array([3,6,12,18])
    def __getitem__(self,k):
        return {"call":np.array([0,1,2,0,1]),"tick":np.array([0,21,45,0,21])}[k]


def test_no_history_across_episodes():
    x=np.array([7.,8.,99.,3.,4.])
    np.testing.assert_array_equal(lag(ToyPanel(),x),[0,7,8,0,3])
