"""Check the acquisition experiment's time order and information boundaries."""
from pathlib import Path
import os
import numpy as np
import pytest

import choose_practice as c
import choose_study as s
import grip_pairs as g


def test_transfer_can_prefer_less_uncertainty():
    draws=np.array([[0,0,0,0],[1,0,0,0],[0,.5,.5,.5],[1,.5,.5,.5]])
    mu,uncertainty,gain=c.score(draws)
    np.testing.assert_array_equal(mu,[.5,.25,.25,.25])
    assert uncertainty.argmax()==0
    assert gain[0]==0 and (gain[1:]>0).all()
    shuffled=c.score(draws[:,[1,2,0,3]])[-1]
    np.testing.assert_allclose(gain[[1,2,0,3]],shuffled)
    with pytest.raises(ValueError):
        c.score(np.full((2,6),np.nan))


def test_separate_task_groups():
    tasks=np.array(["a"]*510+["b"]*510)
    scenes=np.tile(np.arange(510)%32,2)
    groups,_,_=c.order(tasks,scenes,12)
    assert len(groups)==64
    for i,group in enumerate(groups):
        assert set(tasks[group])=={("a","b")[i%2]}
        assert len(set(scenes[group]))==1
    np.testing.assert_array_equal(np.sort(np.concatenate(groups)),np.arange(1020))


def test_replay_with_unseen_readings_removed():
    root=Path(os.getenv("PRAXIS_RECORDINGS","."))
    if not (root/"feedback/spectrum/training.npz").exists():
        pytest.skip("Needs the verified camera archive")
    train,cam=s.base.f.design.training(root,64)
    x=g.inputs(s.base.f.audit.proposal(train))
    common=None
    choices=[]
    def collect(policy,z,kind=0):
        seen=[]
        def reader(rows,j):
            assert not np.isin(rows,seen).any()
            seen.extend(rows)
            ids,k,y=g.read(z,rows,np.full(len(rows),j))
            return ids,y
        return c.collect(x,train["task"],train["scene"],policy,s.SEEDS[0],reader,kind)
    for policy in c.MODES:
        table,selected,y=collect(policy,cam)
        assert len(selected)>0 and len(np.unique(table[:,0]))==64
        if common is None:
            common=table[:c.INITIAL]
        np.testing.assert_array_equal(table[:c.INITIAL],common)
        choices.append(table[:,0])
        if policy in ("transfer","video","mixed"):
            exposed=np.full_like(cam["motion"],np.nan)
            exposed[selected[:,None],g.ACTIONS[0]]=cam["motion"][selected[:,None],g.ACTIONS[0]]
            replay=collect(policy,dict(cam,motion=exposed))
            for a,b in zip((table,selected,y),replay,strict=True):
                np.testing.assert_array_equal(a,b)
    assert len(set(tuple(x) for x in choices))>=4
