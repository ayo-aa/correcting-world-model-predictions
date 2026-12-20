"""Check whether the model predicts the consequence of changing friction alone."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import torch

from collect_response import sha, SETTINGS_SHA
from compare_feedback import Past, load_model
from contact_panel import LEVELS, LABELS, TASKS
from physical_gru import apply_code, features
from response_design import MAX_OBJECTS as K
from transition_panel import pad

SUPPORT={"reach":0,"closure":4,"carry":5}
WORLD=(3,4)  # .35 and 1.60 without delay


def read(folder):
    info=json.loads((folder/"complete.json").read_text())
    assert sha(Path(__file__).with_name("contact_panel.py"))==info["program"]
    assert sha(Path(__file__).with_name("CONTACT_EVALUATION.md"))==info["design"]
    assert info["settings"]==SETTINGS_SHA
    records=[]
    for row in info["rows"]:
        file=folder/row["file"]
        assert sha(file)==row["sha"]
        with np.load(file,allow_pickle=False) as z:
            np.testing.assert_array_equal(z["settings"],LEVELS)
            assert tuple(z["menu"])==LABELS
            assert len(z["tick"])==row["ticks"]
            assert not z["flags"][...,3].any()
            q={k:z[k] for k in z.files if k not in ("settings","menu")}
            assert np.all(q["requested"][:,:,:,:12]==q["requested"][:,0:1,:,:12])
            assert (str(z["task"]) in TASKS)==(not info["training"])
        records.append(q)
    assert sum(len(x["tick"]) for x in records)==info["ticks"]
    return records


def batch(rows):
    columns={k:[] for k in ("task","scene","tick","past","prior_hand","prior_obj","size","mask",
                            "requested","obj","hand","touch","touch0","already","flags")}
    for row in rows:
        n=len(row["tick"])
        for k in columns:
            a=row.get(k)
            if k=="mask":
                a=np.repeat((np.arange(K)<len(row["size"]))[None],n,0)
            elif k in ("task","scene"):
                a=np.repeat(a,n)
            elif k=="size":
                a=np.repeat(pad(a,-2)[None],n,0)
            elif k in ("obj","prior_obj","touch","touch0"):
                a=pad(a,-1 if k.startswith("touch") else -2)
            columns[k].append(a)
    return {k:np.concatenate(z,0) for k,z in columns.items()}


def opportunity(a):
    """Information value against a fixed reference, using both potential outcomes."""
    obj=a["obj"]*1000.
    pinch=a["hand"][...,4:7]*1000.
    r=np.linalg.norm(a["prior_obj"][:,-1]-a["prior_hand"][:,-1,None,4:7],axis=-1)
    near=np.where(a["mask"],r,np.inf).argmin(1)
    n=np.arange(len(obj))
    pos=np.linalg.norm(obj[:,1:]-obj[:,0:1,0:1],axis=-1).mean(3)[n,:,:,near]
    arm=np.linalg.norm(pinch[:,1:]-pinch[:,0:1,0:1],axis=-1).mean(3)
    drift=(pos+arm)*.5
    success=a["flags"][:,1:,:,0].astype(float)
    delta=np.linalg.norm(obj[:,1]-obj[:,2],axis=-1)
    stats={}
    for name,which in (("original",slice(0,2)),("six",slice(None))):
        c=drift[:,:,which]
        y=success[:,:,which]
        aware=c.min(2).mean(1)
        common=c.mean(1).min(1)
        gain=common-aware
        feasible=y.max(2).mean(1)
        robust=y.mean(1).max(1)
        assert np.all(gain>=-1.e-4) and np.all(feasible>=robust)
        best=c.argmin(2)
        stats[name]=dict(impact=delta[:,which].max((1,2,3))>=5,
                         change=best[:,0]!=best[:,1],gain=gain,eligibility=~a["already"],
                         available=feasible-robust,possible=feasible,robust=robust,drift=aware)
    return stats


def tensors(a,device):
    return {k:torch.as_tensor(v,dtype=torch.float32,device=device) for k,v in a.items() if k!="task"}


def query(a,i,which):
    pair=i.repeat_interleave(len(which))
    k=which.repeat(len(i))
    x=tuple(a[key][pair] for key in ("past","prior_hand","prior_obj","size","mask"))+(a["requested"][pair,k],)
    h=a["hand"][pair,1:,k]-x[1][:,-1,None,None]
    h=torch.cat((h[...,4:7]*20.,h[...,3:4]),-1)
    y=(a["obj"][pair,1:,k]-x[2][:,-1,None,None])*20.
    return x,h,y


def scores(yp,y,mask,count):
    def norm(d):
        return (d.norm(dim=-1)*mask[:,None,:]).sum((1,2))*(50./d.shape[1])/mask.sum(1)
    target=y[:,1]-y[:,0]
    pred=yp[:,1]-yp[:,0]
    err=pred-target
    # Each contrast is a paired prediction for two values of c, holding action fixed.
    out=torch.stack((norm(target),norm(pred),norm(err),
                     .5*(norm(yp[:,0]-y[:,0])+norm(yp[:,1]-y[:,1])),
                     ((err[...,2]*mask[:,None,:]).mean(1).sum(1)/mask.sum(1))*50.,
                     (err.square().sum(-1)*mask[:,None,:]).mean(1).sum(1)/mask.sum(1)*2500.),-1)
    return out.view(-1,count,6).mean(1)


def forecast(model,x,h,arm,padcode,truth=False):
    n=len(x[0])
    codes=(arm.expand(n,-1),padcode.expand(n,-1))
    if truth:
        _,rel,relative,cmd,_=features(x)
        mean,b,_,_,_=model.contact_terms(rel,relative,cmd,h,x[4])
        return mean+apply_code(b,codes[1])
    return model(x,codes)[1]


def get_modes(model,variant,past,device):
    if variant in ("known_delay","known_both"):
        m=model.privileged_memory(torch.tensor(WORLD,device=device))
        return {"given":m}
    d={}
    for name,j in SUPPORT.items():
        args=past.sample(torch.tensor([j,j],device=device),torch.tensor(WORLD,device=device))
        arm,padcode=model.observe(*args)[:2]
        d[name]=arm,padcode
        if name=="closure":
            d["zero_contact"]=(arm,torch.zeros_like(padcode))
            d["wrong_contact"]=(arm,padcode.flip(0))
            d["wrong"]=(arm.flip(0),padcode.flip(0))
            d["fixed_arm"]=(arm.mean(0,keepdim=True).expand_as(arm),padcode)
    return d


@torch.no_grad()
def evaluate(a,past,models,device):
    store={}
    data=tensors(a,device)
    for folder in models:
        model,variant,seed=load_model(folder,device)
        if variant not in ("gru","balanced","known_both","known_delay"):
            raise ValueError(variant)
        modes=get_modes(model,variant,past,device)
        for menu,actions in (("original",[0,1]),("additional",[2,3,4,5])):
            which=torch.tensor(actions,device=device)
            for idx in torch.arange(len(a["tick"]),device=device).split(64):
                x,h,y=query(data,idx,which)
                for key,(arm,padcode) in modes.items():
                    truth_options=(False,True) if key in ("closure","zero_contact","given") else (False,)
                    for given in truth_options:
                        pred=torch.stack([forecast(model,x,h[:,j],arm[j],padcode[j],given) for j in (0,1)],1)
                        name=f"{menu}/{variant}/{key}"+("/given_hand" if given else "")
                        values=scores(pred,y,x[4],len(actions))
                        store.setdefault(name,{}).setdefault(seed,[]).append(values.cpu().numpy())
    result={}
    for name,values in store.items():
        assert sorted(values)==[1729,2718,3141]
        v=np.stack([np.concatenate(vals,0) for i,vals in sorted(values.items())],0)
        assert v.shape==(3,len(a["tick"]),6) and np.isfinite(v).all()
        result[name]=v
    return result


def aggregate(a,values,sample=None):
    if sample is None:
        sample=np.ones(len(a["task"]),bool)
    out=[]
    for name in np.unique(a["task"]):
        cases=(a["task"]==name)&sample
        ids=np.unique(a["scene"][cases])
        if len(ids):
            out.append(np.stack([values[cases&(a["scene"]==scene)].mean(0) for scene in ids]).mean(0))
    return np.stack(out)


def report(a,results):
    fields=("signal_mm","predicted_mm","contrast_mm","absolute_mm","bias_z_mm","contrast_mse")
    oracle=opportunity(a)
    summary={}
    for menu,z in oracle.items():
        selection=z["eligibility"]
        summary[menu]=dict(windows=len(a["tick"]),eligible=int(selection.sum()),impact=int(z["impact"].sum()),
                           changed=int(z["change"].sum()),gain_mm=float(aggregate(a,z["gain"]).mean()),
                           gain_mm_flat=float(z["gain"].mean()),gain_over_1mm=int((z["gain"]>1).sum()),
                           gain_success=float(aggregate(a,z["available"],selection).mean()),
                           success_windows=int((z["available"][selection]>0).sum()),
                           any_success=int((z["possible"][selection]>0).sum()))
    scores={}
    for key,x in results.items():
        vals=x.mean(0)
        t=aggregate(a,vals)
        out=dict(zip(fields,t.mean(0).tolist()))
        out["active"]=aggregate(a,vals,oracle["original"]["impact"]).mean(0).tolist()
        out["tasks"]=t.tolist()
        out["seeds"]=[aggregate(a,v).mean(0).tolist() for v in x]
        scores[key]=out
    return dict(comparison=scores,information=summary,task_order=np.unique(a["task"]).tolist())


def run(folder,dest,models,device):
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    a=batch(read(folder))
    assert set(a["task"])==set(TASKS)
    past=Past(folder.parent/"response-support-v1",device)
    results=evaluate(a,past,models,device)
    dest.mkdir(exist_ok=False)
    np.savez_compressed(dest/"contact.npz",task=a["task"],scene=a["scene"],tick=a["tick"],**results)
    r=report(a,results)
    r.update(program=sha(Path(__file__)),panel=sha(folder/"complete.json"),data=sha(dest/"contact.npz"),
             models={d.name:sha(d/"best.pt") for d in models})
    (dest/"summary.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    print(r["information"])
    for k,v in results.items():
        if k.startswith("original/"):
            print(k,aggregate(a,v.mean(0)).mean(0).round(4))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("models",type=Path,nargs="+")
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    run(**vars(p.parse_args()))
