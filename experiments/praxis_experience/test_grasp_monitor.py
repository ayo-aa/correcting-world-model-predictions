"""Audit the boundary between prior experience, proposed commands and contact labels."""
import os
from pathlib import Path
import numpy as np
import pytest

import grasp_monitor as m
import grasp_score as study
from inquiry_mix import crossed_interval
from response_score import grouped


def test_gap_and_timing():
    u=np.array([.6,-.5,2.,1.,.25])
    g=np.array([.6,0.,.99,.5,.03])
    np.testing.assert_array_equal(m.opposed(u,g),[False,False,False,True,True])
    with pytest.raises(ValueError):
        m.gap(u,g+1)
    with pytest.raises(ValueError):
        m.current(np.ones((3,10)),np.ones((3,11)))


def test_hidden_action_outcome():
    choices=np.arange(6)%3
    u=np.ones((6,3,12))*.7
    sensor=np.full((6,3,8),np.nan)
    sensor[np.arange(6),choices,7]=np.array([0.,.69,.69,.6,.6,.15])
    y=m.selected({"finger":u},sensor,choices)
    np.testing.assert_array_equal(y,[1.,0.,0.,0.,0.,1.])
    with pytest.raises(ValueError):
        m.selected({"finger":u},sensor,(choices+1)%3)


@pytest.mark.parametrize("n",[23,25])
def test_contacts_score(n):
    truth=np.zeros((9,n),bool)
    a,b=m.sample(truth,"grip")
    b[::2]=True
    a[1::2]=True
    t=(truth*3).astype("u1")
    bits=np.repeat(t[:,:,None],13,axis=2)
    bits[:,:,0]=4
    start,end=study.physical({"contact":bits|8})
    assert not start.any()
    np.testing.assert_array_equal(end,truth)
    for s,win in ((truth.astype(float),1.),(1.-truth,0.),(np.full(truth.shape,.5),.5)):
        y=m.metrics(s,end)
        np.testing.assert_array_equal(y["grip_correct"],win)
        np.testing.assert_array_equal(y["grip_progress"],win-.5)
        np.testing.assert_array_equal(y["grip_wrong"],1.-win)
        np.testing.assert_array_equal(y["arm_active"],0.)
    bits[0,1,0]=1
    with pytest.raises(AssertionError):
        study.physical({"contact":bits})


def test_pair_and_resampling():
    q=dict(task=np.repeat(["one","two"],6),scene=np.tile(np.repeat([0,1,2],2),2),
           split=np.repeat("eval",12))
    rng=np.random.default_rng(85)
    entries=rng.uniform(size=(3,12))
    a={"trial":[{"test":z} for z in entries],"same":[{"test":np.ones(12)}]}
    m1,units=study.aggregate(q,a,3,(("trial","same"),))
    k="trial__minus__same"
    grouped_rows=np.stack([grouped(q,(x-1.)[:,None])[1] for x in entries])
    np.testing.assert_allclose(m1[k]["test"]["interval"],crossed_interval(grouped_rows)[0])
    np.testing.assert_array_equal(units,[0,1,2])


def test_no_truth_in_training_or_query():
    root=Path(os.getenv("PRAXIS_RECORDINGS","."))
    if not (root/"feedback/spectrum/training.npz").exists():
        pytest.skip("Requires training recordings")
    _,_,q=study.data(root,"pilot")
    b,z=study.archive.training(root,64)
    plans,spec=study.archive.archive(root,64,b,z,study.archive.plan(root))
    test=study.gentle_data.dataset(root,"pilot",q)
    def run(train,examples):
        return {k:v["small"] for k,s,v in study.predictions(train,z,plans,{"small":examples},
                                                           seeds=study.SEEDS[:1],trees=4)}
    original=run(b,test)
    # Prohibit earlier unexecuted positions and outcome-related fields.
    masked={k:np.copy(v) for k,v in test.items()}
    masked["cmd"][:,9:]=np.nan
    masked["displacement"][:]=np.nan
    masked["contact"][:]=0
    masked["flags"][:]=1
    masked["body"][:]=""
    altered=run(dict(b,displacement=np.zeros_like(b["displacement"])),masked)
    for name in study.METHODS:
        np.testing.assert_array_equal(original[name],altered[name])
    p=study.proposal(test)
    before=m.encode(p)
    replacement=m.Proposal(dict(p.paths,forecast=np.zeros_like(p.paths["forecast"])),
                           p.prior_control,p.prior_reading)
    after=m.encode(replacement)
    for k in m.VIEWS:
        assert np.array_equal(before[k],after[k])==(k!="video")
