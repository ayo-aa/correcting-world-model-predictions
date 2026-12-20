"""Verify matched practice and the contrast between two possible commands."""
import os
from pathlib import Path
import numpy as np
import pytest

import grip_pairs as m
import grip_pairs_study as s


def test_same_number_of_observations_and_camera_mask():
    i,others,kind=m.assignments(1020,114)
    assert not set(i)&set(others)
    assert sorted(np.bincount(kind).tolist())==[127,127,128,128]
    y=np.full((1020,10,3),np.nan)
    y[i[:,None],m.ACTIONS[kind]]=1.
    ok=np.ones((1020,10),bool)
    ok[i[3],m.ACTIONS[kind[3],1]]=False
    rows,k,z=m.read({"motion":y,"ok":ok},i,kind)
    assert len(rows)==509 and i[3] not in rows
    np.testing.assert_array_equal(z,1.)
    with pytest.raises(ValueError):
        m.read({"motion":y,"ok":ok},others,kind)


def test_orientation_cancels_ties():
    a=np.array([[0,1]*6,[0]*12,[1]*12,[.5]*12])
    b=np.array([[1,0]*6,[1]*12,[0]*12,[.5]*12])
    order=m.orientation(a,b)
    np.testing.assert_array_equal(order,[1,1,-1,0])
    np.testing.assert_array_equal(order,-m.orientation(b,a))


def test_scores_match_enumeration():
    rng=np.random.default_rng(738)
    x=rng.normal(size=(12,6,2,3))*3.
    y=rng.normal(size=x.shape)
    delta=lambda v:v[:,:,1]-v[:,:,0]
    scores=s.estimate_score(delta(x),delta(y))
    changes=[]
    for axis in range(3):
        for direction in (-1.,1.):
            actual=direction*x[:,:,:,axis]
            expected=direction*y[:,:,:,axis]
            best=np.take_along_axis(actual,expected.argmax(-1)[...,None],axis=-1)[...,0]
            changes.append(best-actual.mean(-1))
    np.testing.assert_allclose(scores["progress"],np.mean(changes,(0,2)))
    for scale,expected in [(0,0.),(1,1.),(-1,-1.)]:
        stats=s.estimate_score(delta(x),delta(x)*scale)
        np.testing.assert_allclose(stats["progress"],stats["maximum"]*expected)
    truth=s.mm(delta(x))>m.LIMIT
    perfect=s.event_score(truth,truth.astype(float))
    np.testing.assert_array_equal(perfect["brier"],0.)
    with pytest.raises(ValueError):
        s.event_score(truth,np.full(truth.shape,1.1))


def test_signed_difference_uses_both_positions():
    z=np.zeros((3,2,3))
    z[0,1,0]=8.
    z[1,1,0]=.2
    z[2,1,1]=6.
    alt=np.zeros((3,len(m.RULES),3))
    alt[:,2,0]=8.
    active,delta,probs=m.response(z,np.array([-1.,1.,1.]),alt)
    np.testing.assert_array_equal(active,[1.,0.,1.])
    np.testing.assert_array_equal(delta[0],[-8.,0.,0.])
    np.testing.assert_array_equal(probs.argmax(1),[2,0,0])


@pytest.fixture
def dataset():
    f=s.f
    root=Path(os.getenv("PRAXIS_RECORDINGS","."))
    if not (root/"feedback/spectrum/training.npz").exists():
        pytest.skip("Needs the verified camera archive")
    _,_,q=f.data(root,"pilot")
    t=f.gentle_data.dataset(root,"pilot",q)
    b,z=f.design.training(root,64)
    return b,z,t


def test_action_swap_and_masked_truth(dataset):
    b,z,t=dataset
    f=s.f
    proposal=f.audit.proposal(t)
    base=m.inputs(proposal)
    swap=m.inputs(proposal,m.menu(23)[:,::-1])
    np.testing.assert_array_equal(base.orientation,-swap.orientation)
    np.testing.assert_array_equal(base.core,swap.core)
    np.testing.assert_array_equal(base.alternative,-swap.alternative)
    train=m.inputs(f.audit.proposal(b))
    i,_,k=m.assignments(len(b["scene"]),125)
    r,j,y=m.read(z,i,k)
    w=f.weights(b["task"],b["scene"],r)
    masked=dict(t,displacement=np.full_like(t["displacement"],np.nan),
                contact=np.zeros_like(t["contact"]),body=np.full_like(t["body"],""))
    q=m.inputs(f.audit.proposal(masked))
    for view in ("geometry","video"):
        d=m.fit(train,r,j,y,w,{"base":base,"reversed":swap,"masked":q},13,view=view,trees=4)
        for key,v in d["base"].items():
            np.testing.assert_array_equal(d["masked"][key],v)
            np.testing.assert_allclose(d["reversed"][key],v if key=="probability" else -v,atol=1.e-9)
    with pytest.raises(AssertionError):
        m.inputs(proposal,np.array([[1,2]]))
