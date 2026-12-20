"""Small analytical checks for support isolation, scoring and blocked inference."""
from types import SimpleNamespace
import numpy as np
import pytest

from arm_data import features
from arm_learning import delta,grid,labels
from arm_score import values,summarize,choose,transport
from arm_protocol import MODES,TEST


def toy():
    rng=np.random.default_rng(3027)
    n=6
    m=np.ones((n,3),bool)
    m[:3,:2]=False
    q=SimpleNamespace(common=rng.normal(size=(n,3,7)),forecast=rng.normal(size=(n,3,5)),
       marker=rng.normal(size=(n,13,3,3,2)),readings=rng.normal(size=(n,13,3,3,4)),
       support=rng.normal(size=(n,13,3,3,3)),expected=rng.normal(size=(n,3,3,5,3)),
       start=np.tile([.5,0.,.25],(n,1)),nominal=rng.normal(size=(n,3,2)),mask=m)
    q.readings[...,:3]=q.start[:,None,None,None]+q.readings[...,:3]*.02
    return q


def test_only_one_support_action():
    table=toy()
    n=len(table.mask)
    batch=grid(np.ones(n,bool),TEST,table.mask)
    idx=np.roll(np.arange(n),1)
    def collect():
        return {key:features(table,*batch,key,0,idx) for key in MODES}
    first=collect()
    for mode in MODES:
        assert first[mode].shape[0]==48
    for source in [table.readings,table.marker,table.support]:
        source[:,:,1:]+=13.
    second=collect()
    for k,v in first.items():np.testing.assert_array_equal(v,second[k])
    table.support[:,:,0]+=3.
    table.marker[:,:,0]+=55.
    third=collect()
    for k in ("prior","prior_video","proprio","proprio_video","matched_prior"):
        np.testing.assert_array_equal(first[k],third[k])
    for k in ("experience","experience_video","residual","perfect_observation"):
        assert not np.array_equal(first[k],third[k])
    with pytest.raises(ValueError):features(table,*batch,"residual",1,idx)
    table.readings[:,:,0]+=3.
    for k in ("prior","prior_video","matched_prior"):
        np.testing.assert_array_equal(first[k],collect()[k])


def test_pairwise_scores_and_tie_weights():
    rng=np.random.default_rng(17189)
    labels0=rng.normal(size=(5,4,8,3,3))
    mask=np.tile([False,False,True],(5,1))
    labels0[:,:,:,:2]=0.
    y=np.moveaxis(labels0,2,3)
    e,mag=labels(y.reshape(-1,8,3))
    np.testing.assert_allclose(e.reshape(5,4,3,4,3),delta(y))
    perfect=np.concatenate([e,mag],-1).reshape(5,4,3,20)
    s,policy=values(labels0,mask,perfect)
    for k,z in s.items():np.testing.assert_allclose(z,0.,atol=1.e-7)
    np.testing.assert_allclose(policy.sum(-1),1.)
    travel=np.linspace(.01,8.01,8)[None]
    loss,_,_,q=choose(np.zeros_like(travel),travel)
    np.testing.assert_allclose(q,1./8)
    np.testing.assert_allclose(loss,4.)


def test_four_condition_effect():
    p=SimpleNamespace(group=np.array([0,1,2,3]),meta=[
        dict(task=("a","b")[i%2],scene=i//2) for i in range(4)])
    z=np.ones((4,1))
    result,_=summarize(p,np.arange(4),
          dict(prior=z*12,prior_video=z*10,experience=z*9,experience_video=z*5))
    # Experience removes 5 mm with video and 3 mm without.
    np.testing.assert_allclose(result["all"]["interaction"]["interval"],[2,2,2])


def test_rigid_control_uses_only_observed_data():
    tr=toy()
    t=SimpleNamespace(trial=tr,arm=np.zeros((6,11,18,12)),h=12)
    x=transport(t,np.arange(6),0)
    assert x.shape==(6,4,3,20) and np.isfinite(x).all()
    np.testing.assert_array_equal(x[...,:12],0.)
    tr.marker[:,:,0]=0.
    np.testing.assert_array_equal(transport(t,np.arange(6),0),0.)
