"""Check time ordering, matched practice and independent scoring."""
import os
from pathlib import Path
import numpy as np
import pytest

import finger_response as m
import finger_study as f
from grasp_records import Traces


def series(n=24,coefficient=.45,inertia=.12):
    rng=np.random.default_rng(19)
    prior=rng.uniform(.1,.25,size=(n,10))
    requested=rng.uniform(.2,.84,size=(n,12))
    state=prior[:,-1]
    velocity=prior[:,-1]-prior[:,-2]
    rows=[]
    for u in requested.T:
        velocity=coefficient*(u-state)+inertia*velocity
        state=state+velocity
        rows.append(state)
    return prior,requested,np.column_stack(rows)


def test_response_and_resistance():
    prior,requested,observed=series()
    learned=m.fit(prior,requested,observed)
    np.testing.assert_allclose([learned.response,learned.carry],[.45,.12],atol=1.e-10)
    assert not m.detect(prior,requested,observed,learned).any()
    assert m.opposed(requested,observed).any()
    blocked=m.detect(prior,np.ones_like(requested),np.full_like(observed,.4),learned)
    assert blocked[:,1:].all()
    with pytest.raises(ValueError):
        m.fit(prior,np.zeros_like(requested),observed)


@pytest.fixture
def pilot():
    root=Path(os.getenv("PRAXIS_RECORDINGS","."))
    if not (root/"feedback/recordings.npz").exists():
        pytest.skip("Needs the audited training tapes")
    _,_,q=f.data(root,"pilot")
    return root,q,f.audit.proposal(q)


def test_one_trajectory_and_no_simulator_labels(pilot):
    root,q,p=pilot
    trace=f.records.load(root,q,"large")
    n=len(q["scene"])
    choice=np.random.default_rng(999).integers(1,25,n)
    keep=np.full_like(trace.closure,np.nan)
    keep[np.arange(n),choice]=trace.selected(choice)
    sample=Traces(keep,None,None,None)
    clean,labels=m.reveal(p,trace,choice)
    masked,target=m.reveal(p,sample,choice)
    assert clean==masked
    for k in labels:
        np.testing.assert_array_equal(labels[k],target[k])
    with pytest.raises(ValueError):
        m.reveal(p,sample,(choice+1)%25)


def test_command_prefix_and_video_independence(pilot):
    root,q,p=pilot
    clean=m.encode(p)
    clone={k:np.copy(v) for k,v in p.paths.items()}
    clone["forecast"][:]=0.
    clone["request"][:,:,5:]=0.
    clone["finger"][:,:,5:]=.44
    test=m.encode(m.Proposal(clone,p.prior_control,p.prior_reading))
    np.testing.assert_array_equal(test[:,:,:5],clean[:,:,:5])
    assert not np.array_equal(test[:,:,5:],clean[:,:,5:])


def test_motion_boundaries_and_timing(pilot):
    root,q,p=pilot
    full=np.ones_like(p.paths["finger"])
    start=full[:,:,:1]
    np.testing.assert_allclose(m.integrate(p,full,start),p.paths["request"][:,:,-1],atol=1.e-10)
    np.testing.assert_array_equal(m.integrate(p,full*0.,start*0.),0.)
    middle=full*0.
    middle[:,:,4:8]=1.
    y=p.paths["request"]
    truth=.5*(y[:,:,7]+y[:,:,8]-y[:,:,3]-y[:,:,4])
    np.testing.assert_allclose(m.integrate(p,middle,start*0.),truth,atol=1.e-10)
    with pytest.raises(ValueError):
        m.integrate(p,full*2.)


def test_truth_and_actions(pilot):
    root,q,p=pilot
    for key,x in [("large",q),("small",f.gentle_data.dataset(root,"pilot",q))]:
        trace=f.records.load(root,x,key)
        truth=(trace.pads&3)==3
        forecast=truth[:,:,1:].astype(float)
        estimates={name:[forecast] for name in ("mix-model","mix-gap","native-model","shuffle")}
        a,b,hits=f.forecast(x,f.audit.proposal(x),truth,estimates)
        assert set(a)==set(f.OBS) and set(b)==set(f.MOVES)
        for k in ("all","first","end","duration","contrast"):
            np.testing.assert_array_equal(a["mix-model"][0][k],0.)
        np.testing.assert_array_equal(a["oracle"][0]["accurate"],1.)
        assert hits["ignore"][0]["predicted"]==0
        assert hits["ignore"][0]["actual"]>0


def test_no_feedback_no_transfer():
    with pytest.raises(ValueError):
        m.learn(np.ones((4,5,6)),np.zeros((4,5),bool),np.ones(4),42)
    prior,request,reading=series()
    with pytest.raises(ValueError):
        m.motion(prior[:,:9],request,reading)
    with pytest.raises(ValueError):
        m.motion(prior,request,reading+1.)
