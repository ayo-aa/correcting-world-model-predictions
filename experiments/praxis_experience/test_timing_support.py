"""Test calibration policy membership, delayed trajectories and sensor inputs."""
import json

import numpy as np
import pytest
import torch

from compare_feedback import lag_fit
from physical_gru import PhysicalGRU
from transition_panel import predictor_inputs, realized
import timing_support as ts


def example(n=3):
    a = {k:np.zeros((n,*shape),np.float32) for k,shape in ts.SHAPES.items()}
    a["tick"] = 21+12*np.arange(n)
    a["mask"][:,0] = 1
    a["prior_obj"][:,:,0,2] = .1
    a["size"][:,0] = .02
    a["prior_hand"][:,:,3] = .2
    a["past"][:,:,0] = .01*np.arange(-6,0)
    a["requested"][:,:,0] = .01*np.arange(12)
    a["requested"][:,:,12] = .1
    for i in range(n):
        for d in ts.DELAYS:
            paths = ts.deliver(a["past"][i],a["requested"][i],d)
            a["hand"][i,d,:,4:7] = paths[:,:3]
            a["hand"][i,d,:,3] = paths[:,12]
    return a


def test_command_separation_and_queue():
    a = example()
    p,u = a["past"][0],a["requested"][0]
    assert ts.separation(p,u)==pytest.approx(10.)
    assert ts.separation(p*0.,u*0.)==0.
    assert ts.separation(p,u*0.)==0.
    out = ts.deliver(p,u,4)
    np.testing.assert_array_equal(out[:4,:12],p[-4:,:12])
    np.testing.assert_array_equal(out[4:,:12],u[:-4,:12])
    np.testing.assert_array_equal(out[:,12],u[:,12])


def test_first_trigger_only_and_no_outcome_access():
    a = example()
    # The first row is too far away. The second qualifies. Poison the suffix.
    a["requested"][...,12] = .5
    a["requested"] = a["requested"][:,None]
    a["prior_obj"] = a["prior_obj"][:,:,:1]  # Raw panel stores valid objects only.
    a["prior_obj"][1,-1,:,2] = .01
    a["already"] = np.zeros(3,bool)
    a["requested"][2] = np.nan
    clean = {k:a[k] for k in ts.CANDIDATES}
    trigger,scores = ts.prefix(clean)
    assert trigger==33 and len(scores)==2
    a["hand"].fill(np.nan)
    a["obj"].fill(np.nan)
    assert ts.prefix(a)[0]==trigger
    np.testing.assert_array_equal(ts.prefix(a)[1],scores)
    a["already"][1] = True
    trigger,scores = ts.prefix(a)
    assert trigger==-1 and len(scores)==1


def test_uniform_and_ties_by_scene():
    a = dict(scene=np.array([2,1,2,2]),tick=np.array([45,21,33,21]),
             score_mm=np.array([4.,1.,4.,1.]),trigger=np.array([45,-1,45,45]))
    idx = ts.indices(a)
    np.testing.assert_array_equal(idx["first"],[1,3])
    np.testing.assert_array_equal(idx["pregrasp"],[1,0])
    np.testing.assert_array_equal(idx["informative"],[1,2])
    assert [r.tolist() for r in idx["uniform"]]==[[1],[3,2,0]]
    a["tick"][2] = 21
    with pytest.raises(ValueError,match="prefix"):
        ts.indices(a)


def test_sensor_units_and_memory_interface():
    a = example()
    ix,d = np.broadcast_arrays(np.array([[2],[0]]),np.arange(5))
    x,y = ts.sample(a,ix,d)
    torch.testing.assert_close(lag_fit(x,y),torch.tensor(d.flatten()))
    for val in x:
        torch.testing.assert_close(val[:5],val[:1].expand_as(val[:5]))
    # Compare to exactly the same requests and responses in the training format.
    bank = {k:torch.as_tensor(v) for k,v in a.items()}
    bank["requested"] = bank["requested"][:,None]
    for k in ("obj","hand"):
        bank[k] = bank[k][:,:,None]
    rows,delays = torch.tensor(ix.flatten()),torch.tensor(d.flatten())
    torch.testing.assert_close(x,predictor_inputs(bank,rows,rows*0))
    torch.testing.assert_close(y,realized(bank,rows,delays,rows*0))
    with torch.no_grad():
        arm,pad,_,_ = PhysicalGRU(width=16).observe(x,y)
        assert arm.shape==pad.shape==(10,4)
        assert torch.isfinite(arm).all() and torch.isfinite(pad).all()
    for i,delay in ((0,-1),(-1,0),(0,5),(0,.5),(3,0)):
        with pytest.raises(IndexError):
            ts.sample(a,i,delay)


def test_checked_loader(tmp_path):
    design = [(t,s) for r,t,s in ts.plan() if r=="practice"]
    a = example(len(design))
    a["tick"].fill(21)
    a.update(trigger=a["tick"],source=np.array([str(s) for t,s in design]),
             task=np.array([t for t,s in design]),scene=np.array([s for t,s in design]),
             score_mm=np.array([ts.separation(p,u) for p,u in zip(a["past"],a["requested"])]))
    data = tmp_path/"data.npz"
    np.savez_compressed(data,**a)
    meta = dict(verified=True,code=ts.version(),settings=ts.SETTINGS_SHA,
                delays=ts.DELAYS,sha=ts.sha(data),windows=len(design))
    (tmp_path/"complete.json").write_text(json.dumps(meta))
    out = ts.load(tmp_path)
    np.testing.assert_array_equal(ts.indices(out)["first"],np.arange(24))
    data.write_bytes(b"corrupt")
    with pytest.raises(ValueError,match="Unverified"):
        ts.load(tmp_path)
