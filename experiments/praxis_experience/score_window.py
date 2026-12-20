"""Read locked timing choices and evaluate unobserved motion and decision effects."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from collect_response import sha
from fit_window import save, verify, versions
from timing_behavior import bank
from window_behavior import summarize, GROUPS, PRIMARY
from window_data import inputs, physical, read
from window_gru import SEEDS, MODES, SCALE


def rank(scores,y,cells):
    """Preference among five initial offsets sharing the exact same initial state."""
    actual=np.stack([y[:,d,:,s] for d,s in cells],axis=1)
    z=np.stack([scores[:,d] for d,s in cells],axis=1)
    i,j=np.triu_indices(5,1)
    label=actual[:,:,i].astype(float)-actual[:,:,j]
    forecast=z[:,:,i]-z[:,:,j]
    info=label!=0
    sign=forecast[info]*label[info]
    q=z.argmax(2)
    value=np.take_along_axis(actual,q[:,:,None],axis=2)
    return dict(count=int(label.size), informative=int(info.sum()), correct=int((sign>0).sum()),
                reversed=int((sign<0).sum()), tied=int((sign==0).sum()),
                mean_margin=float(sign.mean()) if len(sign) else None,
                accuracy=float(np.mean(np.sign(sign)*.5+.5)) if len(sign) else None,
                choice_counts=np.bincount(q.ravel(),minlength=5).tolist(), value=int(value.sum()),
                delay_dependent=int((np.ptp(q,axis=1)>0).sum()))


def trajectory(prediction,truth,valid,cells):
    """Use 3D endpoint differences at each tick, then average within each layout."""
    z=np.stack([prediction[:,d] for d,s in cells],axis=1).astype(float)
    y=np.stack([truth[:,d,:,s] for d,s in cells],axis=1).astype(float)
    assert z.shape==y.shape and valid.shape==(len(y),y.shape[-2])
    i,j=np.triu_indices(5,1)
    result={}
    for t in (12,24,36):
        def average(v):
            mask=valid[:,None,None,:t]
            # Each layout has equal weight even when the recording stops early.
            return float(((v[...,:t]*mask).sum(-1)/mask.sum(-1)).mean())
        entry={}
        for key,k in (("pinch",0),("object",3)):
            p=z[...,k:k+3]*(1000./SCALE)
            x=y[...,k:k+3]*(1000./SCALE)
            direct=p-x
            effect=direct[:,:,i]-direct[:,:,j]
            def length(r):
                return np.linalg.norm(r,axis=-1)
            entry[key]=dict(absolute_mm=average(length(direct)),static_mm=average(length(x)),
                            effect_mm=average(length(effect)),
                            constant_effect_mm=average(length(x[:,:,i]-x[:,:,j])),
                            predicted_effect_mm=average(length(p[:,:,i]-p[:,:,j])))
        prob=1./(1.+np.exp(-z[...,6:]))
        entry["pad_brier"]=average(((prob-y[...,6:])**2).mean(-1))
        entry["zero_pad_brier"]=average(y[...,6:].mean(-1))
        entry["complete_windows"]=int(valid[:,t-1].sum())
        result[str(t)]=entry
    return result


def run(runs,folder,lock,choices,out):
    info,meta=verify(runs,folder)
    seal=read(lock/"complete.json")
    assert seal["fit"]==sha(folder/"complete.json") and seal["code"]==versions()
    assert seal["locked"]==sha(lock/"locked.npz") and seal["restricted"]==info["restricted"]
    a=inputs(runs,"test")
    assert a.manifest==seal["manifest"] and a.scenes.tolist()==seal["scenes"]
    with np.load(lock/"locked.npz",allow_pickle=False) as z:
        np.testing.assert_array_equal(a.scenes,z["scene"])
        locked={key:z[key] for key in z.files}
    val=inputs(runs,"fit")
    val_outcomes=physical(runs,val)
    assert val_outcomes.provenance==info["panels"]
    sel=val.roles=="select"
    practice,policies=bank(runs,choices)
    b=physical(runs,a)
    report=dict(seal=sha(lock/"complete.json"),code={k:sha(Path(__file__).with_name(k))
                for k in ("score_window.py","window_behavior.py","paired_layouts.py","timing_behavior.py")},
                practice=sha(choices/"complete.json"),test=b.provenance,restricted=info["restricted"],
                total=int(b.estimate.size), subsequent_exact=int((b.estimate==np.arange(5)[None,:,None,None]).sum()),
                selected={d["mode"]+str(d["seed"]):d["selection"]["selected"]["step"] for d in meta["fits"]})
    primary={k:locked["score_"+k].mean(0,dtype=np.float64) for k in MODES}
    report["behavior"]=summarize(b.success,val_outcomes.success[sel],primary,practice,policies,a.tasks)
    report["ranking"]={}
    report["motion"]={}
    for label,cells in GROUPS.items():
        ranking=report["ranking"][label]={}
        for name in MODES:
            rows=locked["score_"+name]
            assert rows.shape==(len(SEEDS),len(a.scenes),5,5)
            ranking[name]=dict(ensemble=rank(primary[name],b.success,cells),
                    by_seed=[rank(s,b.success,cells) for s in rows],
                    after_update=rank(locked["score_"+name+"_trained"].mean(0,dtype=np.float64),b.success,cells))
        report["motion"][label]=trajectory(locked["physical_predictive"].mean(0,dtype=np.float64),
                                           b.state,b.valid,cells)
    save(out,report)
    print(out.name,report["behavior"]["criteria"])
    for key in ("all","held","reverse"):
        a=report["behavior"][key]["estimated"][PRIMARY]
        print(key,{k:round(a["counts"][k],3) for k in
                   ("predictive","direct","erased","sync","validation","native","independent")})
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("runs","folder","lock","choices","out"):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))
