"""Check that paired training folds exclude every selection layout."""
import json

import numpy as np
import pytest
import torch

import grip_logistic as gl


@pytest.fixture
def experiment():
    rows = [dict(role=r,scene=s,task=t) for r,t,s in gl.plan() if r in ("fit","select")]
    for i,row in enumerate(rows):
        row["index"] = i
    n = len(rows)
    valid = torch.ones(n,6,2,dtype=torch.bool)
    active = valid.clone()
    active[...,1] = False
    raw = torch.zeros(n,6,2,2,gl.CHANNELS)
    grip = torch.linspace(.1,.9,6)
    raw[:,:,:,0,12] = grip[None,:,None]
    raw[:,:,:,0,14] = grip[None,:,None]
    raw[:,:,:,1,14] = (1.-grip)[None,:,None]
    y = np.zeros((n,6,2))
    y[:,:3,0] = 1
    y[:,3:,1] = 1
    y[120:] = np.nan
    return (raw,valid,active),y,rows


def test_reversed_preferences_and_oracle_gap(experiment):
    pack,y,rows = experiment
    target = tuple(z[:4] for z in pack)
    p,d = gl.predict(pack,y,rows,target)
    assert isinstance(p,np.ndarray) and p.shape==(4,6,2)
    assert ((p>=0)&(p<=1)).all()
    assert (np.diff(p[:,:,0],axis=1)<0).all()
    assert (np.diff(p[:,:,1],axis=1)>0).all()
    assert d["parameters"]==20
    assert d["ridge"] in gl.RIDGE
    assert len(d["grid"])==len(gl.RIDGE)
    assert all(len(item["by_task"])==6 for item in d["grid"])
    assert d["in_sample"]["oracle_shared"]==d["in_sample"]["shared"]==120
    assert d["in_sample"]["oracle_known"]==d["held_task"]["known"]==240
    assert d["in_sample"]["friction_opportunity"]==120
    assert d["in_sample"]["constant"]==d["in_sample"]["geometry"]==120
    json.dumps(d,allow_nan=False)


def test_exclude_select_features_and_labels_before_scaling(experiment):
    pack,y,rows = experiment
    target = tuple(v[:2].clone() for v in pack)
    p,d = gl.predict(pack,y,rows,target)
    pack[0][120:] = torch.nan
    pack[1][120:] = False
    y[120:] = 12345.
    after,report = gl.predict(pack,y,rows,target)
    np.testing.assert_array_equal(p,after)
    assert d==report
    assert len(d["fit_scenes"])==120 and max(d["fit_scenes"])<42000
    y[0,0,0] = np.nan
    with pytest.raises(ValueError,match="binary"):
        gl.predict(pack,y,rows,target)


def test_training_fold_boundaries(experiment,monkeypatch):
    pack,y,rows = experiment
    # Encode each task as a distinct input and verify the exact training calls.
    pack[0][:120,:,:,0,2] = torch.arange(120)[:,None,None]//20
    original = gl._solve
    seen = []
    def record(x,y,ridge):
        seen.append(set(np.unique(x[...,0])))
        return original(x,y,ridge)
    monkeypatch.setattr(gl,"_solve",record)
    gl.predict(pack,y,rows,pack)
    full = set(range(6))
    assert seen[-1]==full
    for i in range(len(gl.RIDGE)):
        assert {tuple(full-t) for t in seen[6*i:6*(i+1)]}=={(v,) for v in full}


def test_reject_wrong_source_or_realism(experiment):
    pack,y,rows = experiment
    with pytest.raises(ValueError,match="index order"):
        gl.predict(pack,y,rows[::-1],pack)
    corrupted = [dict(r) for r in rows]
    corrupted[-1]["role"] = "fit"
    with pytest.raises(ValueError,match="selection layouts"):
        gl.predict(pack,y,corrupted,pack)
    pack[0][0,0,0,0,-1] = .5
    with pytest.raises(ValueError,match="direct"):
        gl.predict(pack,y,rows,pack)


def test_constant_labels_and_target_independence(experiment):
    pack,y,rows = experiment
    y[:120] = 0
    p,d = gl.predict(pack,y,rows,tuple(v[:1] for v in pack))
    assert np.isfinite(p).all() and np.all(p<.01)
    assert d["in_sample"]["mixed"]==d["in_sample"]["friction_opportunity"]==0
    target = tuple(v[:6].clone() for v in pack)
    target[0][1:,:,:,:,12] = 3.
    extended,report = gl.predict(pack,y,rows,target)
    np.testing.assert_array_equal(extended[:1],p)
    assert d==report
