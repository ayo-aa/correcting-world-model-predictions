"""Checks for temporal leakage, restoration scores and action conditioning."""
from types import SimpleNamespace
import numpy as np
import pytest
from effect_choice import index_for,choose
from effect_validation import geometric_median
from grip_replay import FIT,ALPHA,WORLDS,NOMINAL,UNCHANGED
from local_effects import targets,interpolate,command_match,object_error,pairs
from online_feedback import feedback,rls
from benefit import prior_targets
from probe_data import PROBES,DEFAULT,features
from probe_prediction import regret
from tray_challenge import midpoint
from tray_physics import PROBES as BRAKES,FIRST,reference_library
from tray_memory import Library
from tray_lookahead import Lookahead


def test_online_memory_cannot_access_a_current_or_future_target():
    rng=np.random.default_rng(2453)
    g=np.array([0,0,0,0,1,1])
    pred=rng.normal(size=(len(g),3,2))
    obs=rng.normal(size=pred.shape)
    flags=np.ones(pred.shape[:2],bool)
    phi=rng.normal(size=(len(g),3,5))
    for method,args in ((feedback,(.5,)),(rls,(phi,.05,.8))):
        base=method(g,pred,obs,flags,*args)
        modified=obs.copy()
        modified[2:4]+=17.
        other=method(g,pred,modified,flags,*args)
        test=[0,1,2,4,5]
        np.testing.assert_array_equal(other[test],base[test])
        assert not np.allclose(other[3],base[3])
        np.testing.assert_allclose(other[[0,4]],pred[[0,4]])


def test_gains_are_interpolated_with_correct_axes():
    t=np.zeros((1,len(WORLDS),len(ALPHA),3,3))
    for i,(pad,gain) in enumerate(WORLDS):
        t[0,i,:,:,0]=np.array(ALPHA)[:,None]*gain+pad
    y=targets(t)
    values=np.moveaxis(y["motion"],1,3)
    sampled=interpolate(values,np.array([[.88,1.12]]))
    assert sampled.shape==(1,2,5,3,3)
    expected=np.array([.88,1.12])[:,None]*np.array(ALPHA)[None]+1.
    np.testing.assert_allclose(sampled[0,:,:,0,0],expected)
    np.testing.assert_allclose(np.moveaxis(y["effect"],1,3).mean(2),0.,atol=1.e-8)
    np.testing.assert_allclose(prior_targets(t)["mm"][:,:,UNCHANGED],0.)
    b=t.copy();b[:,len(FIT):]=np.nan
    for k,val in targets(b).items():np.testing.assert_array_equal(val,y[k])
    assert NOMINAL==4


def test_action_losses():
    constant=np.zeros((3,4,5,3,3))
    constant[:,:,:,:,0]=np.arange(5)[:,None]
    true=pairs(constant)
    measured=object_error(true,np.ones((3,3),bool))
    np.testing.assert_allclose(measured,2.)
    same=constant+np.array([8.,-3.,1.])
    np.testing.assert_array_equal(true,pairs(same))
    a=command_match(np.array([[.3,.5,.6],[0.,0.,0.]]),np.array([[.88,1.12],[.88,1.12]]))
    np.testing.assert_array_equal(a,[[3,1],[2,2]])
    i,use=index_for(a)
    np.testing.assert_array_equal(use,[[True,True],[False,False]])
    assert i.shape==a.shape
    np.testing.assert_array_equal(choose(np.zeros_like(a),a,.5),np.full_like(a,2))
    np.testing.assert_array_equal(choose(np.ones_like(a),a,.5),a)


def test_geometric_median_and_regret():
    v=np.zeros((23,3,2,3));v[11]=np.array([8.,4.,1.])
    np.testing.assert_allclose(geometric_median(v),0.,atol=1.e-5)
    np.testing.assert_array_equal(regret(np.array([0.,1.,-1.,1.,-1.]),np.array([4.,4.,4.,-7.,-7.])),
                                  [2.,0.,4.,7.,0.])


def test_probe_information_is_local():
    rng=np.random.default_rng(46)
    t=SimpleNamespace(p=None,measured=rng.normal(size=(5,13,3,4)),obs=rng.normal(size=(5,13,3,3,2)),
            base=rng.normal(size=(5,3,2)),position=rng.normal(size=(5,13,3,3,3)),mask=np.ones((5,3),bool),
            geometry={k:rng.normal(size=(5,12)) for k in ("history","video")})
    rows=np.arange(5)
    worlds=np.arange(5)+3
    data={k:features(t,rows,worlds,DEFAULT,k) for k in ("history","video","error","privileged")}
    for signal in (t.obs,t.measured,t.position):
        used=np.zeros(signal.shape[:3],bool)
        used[rows,worlds,PROBES.index(DEFAULT)]=True
        signal[~used]=np.nan
    for k,before in data.items():
        np.testing.assert_array_equal(features(t,rows,worlds,DEFAULT,k),before)
    with pytest.raises(ValueError):features(t,rows,worlds,0,"error")
    with pytest.raises(ValueError):features(t,rows,worlds,1,"video")


def test_lookahead_reduces_to_original_second_choice():
    memory=Library(*reference_library())
    rule=Lookahead(memory)
    for row in memory.codes[::128,FIRST]:
        choice,scores=rule.second(FIRST,row)
        original=memory.choose(row)[1][:,0].copy()
        original[FIRST]=-1.
        np.testing.assert_allclose(scores,original,atol=1.e-11)
        if abs(original[choice]-original.max())>1.e-10:raise AssertionError(choice)
    for i in (FIRST,len(BRAKES)-1):
        assert (midpoint(i,memory.codes[:,i])!=i).all()
