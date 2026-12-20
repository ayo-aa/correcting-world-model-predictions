"""Disjoint evaluation of surface prediction, practice choice and reuse."""
from __future__ import annotations

from pathlib import Path
import argparse
import json
import time

import numpy as np
import torch

from collect_response import sha
from contact_model import target
from contact_probe import ACTIONS, bootstrap, models, practice
from contact_results import aggregate, batch, opportunity, read, scores, tensors
from contact_scenes import plan

COLUMNS = ("signal_mm","predicted_mm","contrast_mm","path_mm","bias_z_mm","contrast_mse")


def check_panel(folder,role,scenes):
    info = json.loads((folder/"complete.json").read_text())
    assert info["roles"] == [role]
    assert info["specification"] == sha(Path(__file__).with_name("CONTACT_TRANSFER.md"))
    assert info["collector"] == sha(Path(__file__).with_name("contact_branches.py"))
    assert info["paths"] == sha(scenes/"complete.json")
    design = {(t,n) for r,t,n in plan() if r==role}
    records = read(folder)
    assert len(records) == len(design)
    hashes = {str(row["source"]) for row in records}
    source = json.loads((scenes/"complete.json").read_text())
    assert hashes == {row["sha"] for row in source["rows"] if row["role"]==role}
    assert all(sha(scenes/row["file"]) == row["sha"] for row in source["rows"] if row["role"]==role)
    assert {(str(row["task"]),int(row["scene"])) for row in records} == design
    a = batch(records)
    assert len(design) == len(np.unique(a["scene"]))
    return a


@torch.inference_mode()
def forecast(a,fits):
    """Keep per-seed predictions. No outcome field enters the model call."""
    data = tensors(a,"cpu")
    output = {"path":[],"contrast":[]}
    wanted = []
    for rows in torch.arange(len(a["tick"])).split(32):
        idx = rows.repeat_interleave(ACTIONS)
        act = torch.arange(ACTIONS).repeat(len(rows))
        x,_,pos,_ = target(data,idx,act)
        wanted.append(pos.view(len(rows),ACTIONS,2,*pos.shape[2:]))
        for kind,items in output.items():
            predictions = []
            for (name,_),net in sorted(fits.items()):
                if name != kind:
                    continue
                center,difference,_ = net(x)
                together = torch.stack((center-.5*difference,center+.5*difference),1)
                predictions.append(together.reshape(len(rows),ACTIONS,2,*pos.shape[2:]))
            items.append(torch.stack(predictions))
    result = {key:torch.cat(value,1) for key,value in output.items()}
    assert all(torch.isfinite(y).all() for y in result.values())
    return torch.cat(wanted),result


def stats(a,pred,y):
    """Average all commands in the provided subset after evaluating each pair."""
    count = y.shape[1]
    mask = torch.as_tensor(a["mask"]).repeat_interleave(count,0)
    measured = scores(pred.flatten(0,1),y.flatten(0,1),mask,count)
    return aggregate(a,measured.numpy())


def difference(x,y):
    d = np.asarray(x,dtype=float)-np.asarray(y,dtype=float)
    return dict(average=float(d.mean()), interval=bootstrap(d),
                smaller=int((d<0).sum()),larger=int((d>0).sum()),values=d.tolist())


def describe(a,predictions,y):
    by_task = {}
    for key,values in predictions.items():
        by_task[key] = np.stack([stats(a,z,y) for z in values]).mean(0)
        by_task[key+"_ensemble"] = stats(a,values.mean(0),y)
    mid = predictions["contrast"].mean((0,3),keepdim=True)[0]
    by_task["no_information"] = stats(a,mid.expand_as(y),y)
    at = COLUMNS.index("contrast_mm")
    sq = COLUMNS.index("contrast_mse")
    comparisons = {}
    for control in ("path","no_information"):
        for col in (at,sq):
            comparisons[f"explicit_minus_{control}_{COLUMNS[col]}"] = difference(
                by_task["contrast"][:,col],by_task[control][:,col])
    return dict(metrics={k:dict(zip(COLUMNS,map(float,v.mean(0)),strict=True))
                         for k,v in by_task.items()},paired=comparisons,
                by_task={k:v.tolist() for k,v in by_task.items()})


def mix_errors(initial,delta,weights,probability):
    """Expected norms for many posterior probabilities, sharing one target.

    A nonnegative quadratic gives the squared distance from center + (p-.5)*delta
    to the measured point. Average the norm and its square separately.
    """
    assert initial.shape == delta.shape == (len(weights),3)
    assert np.isclose(weights.sum(),1.) and (weights>=0).all()
    p = np.asarray(probability,dtype=np.float64)
    z,rev = np.unique(p.flatten(),return_inverse=True)
    z = z-.5
    assert np.max(abs(z))<=.5
    c = np.einsum("ij,ij->i",initial,initial)
    b = 2*np.einsum("ij,ij->i",initial,delta)
    a = np.einsum("ij,ij->i",delta,delta)
    mse = ((weights@a)*z+(weights@b))*z+(weights@c)
    absolute = np.zeros_like(z)
    for start in range(0,len(a),512):
        sl = slice(start,start+512)
        q = a[sl,None]*z[None,:]
        q += b[sl,None]
        q *= z[None,:]
        q += c[sl,None]
        np.maximum(q,0.,out=q)
        np.sqrt(q,out=q)
        absolute += np.einsum("i,ij->j",weights[sl],q)
    return np.stack([absolute[rev].reshape(p.shape), mse[rev].reshape(p.shape)],-1)


def point_weights(a):
    """Equal mass per layout, window, movement, time point and valid object."""
    sizes = a["mask"].sum(1)
    _,counts = np.unique(a["scene"],return_counts=True)
    n = {i:m for i,m in zip(np.unique(a["scene"]),counts,strict=True)}
    return 1./(len(n)*sizes*np.array([n[key] for key in a["scene"]]))


def transfer(a,pred,y,prob,policies):
    """Score each possible earlier observation before taking its expectation."""
    est = pred.numpy().astype(np.float64)*50.
    truth = y.numpy().astype(np.float64)*50.
    mid = est.mean(2)
    effect = est[:,:,1]-est[:,:,0]
    assert mid.shape==effect.shape
    _,actions,ticks,_,_ = mid.shape
    out = {key:[] for key in ("matched","swapped")}
    controls = {"prior":[],"label":[],"wrong":[]}
    for task in np.unique(a["task"]):
        ix = a["task"]==task
        local = {k:a[k][ix] for k in ("scene","mask")}
        keep = np.broadcast_to(a["mask"][ix,None,None,:],mid[ix].shape[:-1])
        weights = np.broadcast_to(point_weights(local)[:,None,None,None],keep.shape)[keep]/(actions*ticks)
        delta = effect[ix][keep]
        errs = {}
        for c in range(2):
            base = (mid[ix]-truth[ix,:,c])[keep]
            # Evaluate both matched and exchanged evidence under each target.
            settings = np.r_[.5,float(c),1.-float(c),prob.flatten()]
            values = mix_errors(base,delta,weights,settings)
            for i,name in enumerate(controls):
                controls[name].append(values[i])
            errs[c] = values[3:].reshape(*prob.shape,2)
        for key,flip in (("matched",0),("swapped",1)):
            values = np.stack([errs[c][:,:,c^flip] for c in (0,1)])
            out[key].append(values.mean((0,3)))
    def fmt(v):
        return {"path_mm":float(v[0]),"path_mse":float(v[1])}
    result = {name:fmt(np.mean(items,0)) for name,items in controls.items()}
    for kind,values in out.items():
        # Task x practice layout x action x metric.
        v = np.stack(values)
        for key,w in policies.items():
            assert v.shape[1:3]==w.shape and np.allclose(w.sum(1),1.)
            case = (w[None,:,:,None]*v).sum(2)
            item = fmt(case.mean((0,1)))
            item["mean_by_target_task"] = case.mean(1).tolist()
            item["mean_by_practice_layout"] = case.mean(0).tolist()
            result[kind+"/"+key] = item
    return result


def analyze(a,fits,probability,weights):
    truth,forecasts = forecast(a,fits)
    data = {}
    for name,group in (("original",slice(0,2)),("additional",slice(2,6))):
        y = truth[:,group]
        pred = {k:v[:,:,group] for k,v in forecasts.items()}
        result = describe(a,pred,y)
        values = transfer(a,pred["contrast"].mean(0),y,probability,weights)
        check = result["metrics"]["contrast_ensemble"]["path_mm"]
        np.testing.assert_allclose(values["label"]["path_mm"],check,atol=2.e-5)
        np.testing.assert_allclose(values["prior"]["path_mm"],
            result["metrics"]["no_information"]["path_mm"],atol=2.e-5)
        result["transfer"] = values
        data[name] = result
    return data


@torch.inference_mode()
def run(runs,folder,dest):
    torch.set_num_threads(2)
    fits = models(folder)
    src = runs/"contact-practice-v1"
    test = runs/"contact-test-v1"
    scenes = runs/"contact-scenes-v1"
    a = check_panel(src,"practice",scenes)
    assert len(np.unique(a["scene"]))==24
    evidence,probability,weights = practice(a,fits)
    print("Practice",evidence["qualified"],"of",evidence["count"],flush=True)
    panel = check_panel(test,"test",scenes)
    assert len(np.unique(panel["scene"]))==54
    assert not set(a["scene"]).intersection(panel["scene"])
    info = json.loads((folder/"settings.json").read_text())
    for group in ("training","validation"):
        for key in (a,panel):
            assert not set(info[group]["scenes"]).intersection(key["scene"])
    designs = [src,test,scenes,folder]
    report = dict(inputs={p.name:sha(p/"complete.json") for p in designs},
                  programs={n:sha(Path(__file__).with_name(n)) for n in
                           ("contact_probe.py","surface_results.py","CONTACT_PROBE.md")},
                  practice=evidence, task_order=sorted(np.unique(panel["task"]).tolist()),
                  query_windows=len(panel["scene"]),practice_windows=len(a["scene"]),
                  evaluation=analyze(panel,fits,probability,weights))
    for k,z in report["evaluation"].items():
        print(k,"contrasts",[(name,round(entry["contrast_mm"],4))
                            for name,entry in z["metrics"].items()],flush=True)
    dest.mkdir(exist_ok=False)
    np.savez_compressed(dest/"practice.npz",probability=probability,**weights)
    report["probabilities"] = sha(dest/"practice.npz")
    (dest/"summary.json").write_text(json.dumps(report,allow_nan=False,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("runs","folder","dest"):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
