"""Check the counterfactual path substitutions and the reported goal scores."""
from pathlib import Path
import itertools
import json
import os

import numpy as np
import pytest

from switch_controls import KEYS, MATRIX, LABELS, components, swap
from image_tracks import project
from reliability_contrast import bodies


def test_change_one_control():
    gen=np.random.default_rng(101)
    src=gen.normal(size=(4,3,15,13)).astype("f4")
    paths=swap(src,KEYS)
    assert paths.shape==(4,9,15,13)
    for a,b in itertools.product(range(3),repeat=2):
        j=3*a+b
        np.testing.assert_array_equal(paths[:,j,:,:12],src[:,a,:,:12])
        np.testing.assert_array_equal(paths[:,j,:,12],src[:,b,:,12])
    with pytest.raises(ValueError):
        swap(src[:,:,:10],KEYS)


def test_attribution_additive_and_interacting():
    arm,grip=np.array([1.,2.,3.]),np.array([0.,5.,10.])
    matrix=(arm[:,None]+grip[None,:]).ravel()
    r=components(matrix,"learned","prior")
    assert r["grip"]==5 and r["arm"]==1 and r["interaction"]==0
    matrix[-1]+=4
    z=components(matrix,"learned","prior")
    assert z["grip"]==7 and z["arm"]==3 and z["interaction"]==4 and z["total"]==10
    back=components(matrix,"prior","learned")
    for k in ("arm","grip","total"):
        assert back[k]==-z[k]


def path():
    p=os.environ.get("PRAXIS_RECORDINGS")
    if not p:
        pytest.skip("Set PRAXIS_RECORDINGS to a verified recording directory")
    return Path(p)


@pytest.mark.parametrize("number",[6,8])
def test_goal_metrics_by_nested_average(number):
    root=path()
    study=root/f"reuse/source-{number}.json"
    if not study.exists():
        pytest.skip(f"Expected {number} recorded source decisions")
    with np.load(study.with_suffix(".npz"),allow_pickle=False) as d:
        names=list(d["methods"])
        t,s,c=(d[k] for k in ("task","scene","call"))
    assert len(t)==number
    report=json.loads(study.read_text())["stats"]["action"]
    part={}
    for task,scene,call in zip(t,s,c,strict=True):
        name=f"{task}-{scene}-{call}.npz"
        with np.load(root/"cross"/name,allow_pickle=False) as f, np.load(
                root/"tested-source"/name,allow_pickle=False) as r:
            ids=bodies(f["objects"])
            ids=ids[ids>=0]
            goals=f["positions"][[2,3],15]
            measured=r["positions"][:2,:,-1]
            np.testing.assert_array_equal(measured[:,0],f["positions"][[0,1],15])
            function=lambda a,b:np.linalg.norm(a-b[:,None],axis=-1)[:,:,ids].mean((0,2))
            mm=1000.*function(measured,goals)
            pix=function(project(measured),project(goals))
            part.setdefault(task,{}).setdefault(scene,[]).append(np.stack((mm,pix)))
    means=np.mean([np.mean([np.mean(samples,0) for samples in cases.values()],0)
                   for cases in part.values()],0)
    for j,key in enumerate(names):
        np.testing.assert_allclose(means[:,j],[report[key][k]["mean"] for k in ("physical","pixel")],
                                   rtol=1.e-11,atol=1.e-11)


def test_temporal_summary():
    root=path()
    if not (root/"carry/eval.npz").exists():
        pytest.skip("Continuous history study is needed")
    stats=json.loads((root/"carry/eval.json").read_text())
    with np.load(root/"carry/eval.npz",allow_pickle=False) as f:
        task=f["task"]
        scene=f["scene"]
        assert len(task)==236
        keys=set(zip(task,scene,strict=True))
        assert len(keys)==16
        for key in ("prior","fixed","permuted","forecast","motion","joint","residual"):
            e=np.linalg.norm(f[key]-f["truth"],axis=-1)
            value=np.ma.array(e,mask=~f["ok"]).mean(1)
            mean=np.mean([float(value[(task==t)&(scene==s)].mean()) for t,s in keys])
            np.testing.assert_allclose(mean,stats["metrics"][key]["error"][0],atol=1.e-10)
