"""Assess whether recognizing influential actions helps select a correction.

A direct policy calibrates requested closure using a source episode. The
alternative leaves the gripper unchanged. Forecasts assign a probability
to these two actions ending more than 1 mm apart on any individual object.
The gate uses the maximum individual-object probability. It never sees the
test outcomes. Compare fixed gates, unconditional calibration and an oracle
that chooses between just these same two actions after seeing the outcome.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score

from effect_validation import SCOPE,METHOD
from local_effects import (load_data,load_targets,LO,HI,UNCHANGED,TEST,pairs,SENSITIVITY)
from native_readout import uncertainty
from surface_analysis import sha

CUTS=(.05,.10,.25,.50,.75)


def index_for(selected):
    lower=np.minimum(selected,UNCHANGED)
    upper=np.maximum(selected,UNCHANGED)
    match=(LO==lower[...,None])&(HI==upper[...,None])
    change=lower!=upper
    np.testing.assert_array_equal(match.sum(-1),change)
    return match.argmax(-1),change


def choose(prob,action,cut):
    return np.where(prob>=cut,action,UNCHANGED)


def eval_one(root,out,p,h):
    archive=root/"local-score"/f"h{h}"
    val=root/"validation"/f"h{h}"
    with np.load(archive/"scores.npz",allow_pickle=False) as f:
        index=f["index"]
        costs=f["cost"]
        nominal=f["raw_preserve"]
        proposed=f["gain_command_preserve"]
        action=f["selected"][...,list(f["methods"]).index("gain_command")]
    which,eligible=index_for(action)
    position,objects,_,_=load_targets(p,root/"local",h)
    effects=pairs(position[index][:,TEST])
    a=np.arange(len(index))[:,None],np.arange(len(TEST))[None,:]
    truth=np.linalg.norm(effects[(*a,which)],axis=-1).max(-1)*eligible
    event=truth>SENSITIVITY
    np.testing.assert_allclose(proposed,costs[(*a,action)])
    scores={}
    for scope in SCOPE:
        for method in METHOD:
            key=scope+"_"+method
            with np.load(val/(key+".npz"),allow_pickle=False) as f:
                np.testing.assert_array_equal(index,f["index"])
                per=f["prob"][(*a,which)]
                scores[key]=(per*objects[index,None]).max(-1)*eligible
    settings={"raw":np.full_like(action,UNCHANGED),"calibrate":action,
              "oracle":np.where(proposed<nominal,action,UNCHANGED)}
    for key,score in scores.items():
        for cut in CUTS:
            settings[f"{key}_{cut}"]=choose(score,action,cut)
    group=p.group[index]
    group_values=np.unique(group)
    scene=np.array([p.meta[g]["scene"] for g in group_values])
    def macro(vals):
        return np.array([vals[group==g].mean() for g in group_values])
    detections={}
    for name,score in scores.items():
        y=event[eligible]
        yhat=score[eligible]
        detections[name]=dict(auc=float(roc_auc_score(y,yhat)),ap=float(average_precision_score(y,yhat)),
              brier=float(((y-yhat)**2).mean()))
    methods={}
    for name,indices in settings.items():
        residual=costs[(*a,indices)]
        active=indices!=UNCHANGED
        methods[name]=dict(changes=int(active.sum()),changed_over_mm=int((active&event).sum()),
             better=int((residual<nominal-1.e-6).sum()),worse=int((residual>nominal+1.e-6).sum()),
             above_5mm=int((residual>5.).sum()),error=float(macro(residual).mean()),
             delta_vs_raw=uncertainty(scene,macro(residual-nominal)),
             delta_vs_direct=uncertainty(scene,macro(residual-proposed)))
    out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out/"scores.npz",index=index,action=action,changed=eligible,
          distance=truth,**scores)
    metrics=dict(h=h,trials=int(costs.size//costs.shape[-1]),opportunities=int(eligible.sum()),
             prevalence=float(event[eligible].mean()),contact_effects=int(event.sum()),
             source=sha(__file__),methods=methods,detection=detections)
    (out/"results.json").write_text(json.dumps(metrics,allow_nan=False,indent=2)+"\n")
    print(h,int(eligible.sum()),int(event.sum()),*[round(methods[k]["error"],3) for k in
               ("raw","calibrate","oracle","other_video_0.1","same_video_0.1","pooled_video_0.1")],flush=True)


if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("root",type=Path)
    q.add_argument("out",type=Path)
    a=q.parse_args()
    p=load_data(a.root/"audit")
    for h in [12,3,6,18]:eval_one(a.root,a.out/f"h{h}",p,h)
