"""Synthetic checks of prediction units, eligibility and matched aggregation."""
from pathlib import Path
import numpy as np
import pytest

torch=pytest.importorskip("torch")

from compare_feedback import metrics, select_memory, lag_fit, METRICS
from response_design import HISTORY, HORIZON as H, MAX_OBJECTS as K, WORLDS, RECOMBINE
from response_results import by_task, paired, read


def test_average_inside_scene_then_task():
    meta=dict(task=np.array(["a","a","a","b"]),scene=np.array([1,1,2,3]),
              index=np.array([[i,0,0] for i in range(4)]))
    a=np.array([1.,5.,7.,9.])
    b=np.array([np.nan,np.nan,2.,6.])
    v=by_task(meta,np.ones(4,dtype=bool),np.column_stack([a,b])[None])
    np.testing.assert_array_equal(v,[[[5.,2.],[9.,6.]]])
    assert paired(v[0,:,0],1000)["mean"]==7.


def test_moving_denominator(tmp_path):
    fields=["movement_count","moving_effect_mm"]
    np.savez(tmp_path/"one-all.npz",modes=["match"],index=[[0,7,0],[1,7,0]],
             task=["a","a"],method=["nominal","nominal"],scene=[1,1],tick=[21,45],
             columns=fields,source="",plan_sha="",program="",reference="",fit="test",
             seed=1,results=[[[0.,0.]],[[1.,3.]]])
    meta,data=read(tmp_path,"all")
    assert by_task(meta,np.ones(2,dtype=bool),data["test/match"])[0,0,1]==3.


def test_trajectory_units_and_pairs():
    h=torch.zeros(4,H,4)
    obj=torch.zeros(4,H,K,3)
    event=torch.zeros(4,H,K,4)
    x=(None,torch.zeros(4,1,11),torch.zeros(4,1,K,3),None,
       torch.tensor([[1,0,0,0,0]]*4),None)
    p=obj.clone()
    p[:,:,0,0]=torch.arange(4.)[:,None]
    values=metrics(x,(h,p,event),torch.zeros(1,dtype=torch.long),(h,obj,event),
                   (h,obj),torch.tensor([[0.,1.,1.,0.]]),torch.ones(1))
    d=dict(zip(METRICS,values[0].tolist(),strict=True))
    assert d["object_mm"]==pytest.approx(75.)
    assert d["effect_mm"]==pytest.approx(500./6)
    assert d["movement_count"]==0 and d["change_success"]==1


def test_swaps_change_one_code_at_a_time():
    codes=tuple(torch.arange(len(WORLDS))[None,:,None].float()+d for d in (0,10))
    w=torch.tensor(RECOMBINE)
    s=torch.zeros_like(w)
    a,b=select_memory(codes,s,w,"match")
    p,q=select_memory(codes,s,w,"swap_pad")
    r,t=select_memory(codes,s,w,"swap_arm")
    assert torch.equal(a,p) and torch.equal(b,t)
    assert torch.all(a!=r) and torch.all(b!=q)
    for original,moved in zip(a[:,0].int().tolist(),r[:,0].int().tolist(),strict=True):
        assert WORLDS[original][0]==WORLDS[moved][0]


def test_measured_delay():
    for lag in range(5):
        x=torch.arange(HISTORY+H)[None,:,None].expand(1,-1,13).float()*.002
        past=x[:,:HISTORY]
        future=x[:,HISTORY:]
        obs=(x[:,HISTORY-lag:HISTORY-lag+H,:3]-past[:,-1:,:3])*20
        assert lag_fit((past,past,None,None,None,future),(obs,None)).item()==lag
