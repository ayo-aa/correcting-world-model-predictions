"""Assess movement prediction before evaluating success in the simulator.

Each trial uses a different task and a different scene from the original
source movement. The physical transformation is known to the scorer. For
each original H100 command its intended horizontal position supplies the
target. For pairs of commands separated by 24 ticks we also score the
difference between their uncorrected physical targets. An additive offset
cannot change this difference. These scores evaluate the command interface.
The full simulator measures the executed hand motion and task success.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import numpy as np
from calibration_map import features,regime,residual,inverse,transmit,FAMILIES
from calibration_rollout import load,units,sha,SPEC,SOURCES
from calibration_probes import name_for
from native_readout import uncertainty

GAPS=(6,12,24,48)
NAMES=("position","effect6","effect12","effect24","effect48","after_inverse")
PAIRS=(("raw","constant"),("raw","single"),("raw","anchor_active"),
 ("repeat","anchor_active"),("anchor_fixed","anchor_active"),
 ("anchor_geometry","anchor_active"),("anchor_linear","anchor_fixed"),
 ("anchor_change","anchor_active"),("anchor_entropy","anchor_active"),
 ("anchor_active","anchor_active_21"),("anchor_active","pair_fixed"),
 ("pair_fixed","three_active"),("pair_fixed","pair_active"),
 ("three_fixed","three_active"),("three_active","three_active_21"),
 ("anchor_active","three_active"),("pair_linear","pair_fixed"))


def forecast(u,b,radial,coefs,oracle):
    actual=residual(u,b,radial)
    guess=np.einsum("tij,mj->mti",features(u),coefs)
    guess[oracle]=actual
    # Compare world changes before any corrective action is applied.
    miss=guess-actual
    def magnitude(e):
        return np.linalg.norm(e,axis=-1).mean(-1)
    errors=[magnitude(miss)]
    for gap in GAPS:
        assert gap<len(u)
        errors.append(magnitude(miss[:,gap:]-miss[:,:-gap]))
    executed=[]
    for m,v in enumerate(coefs):
        corrected=inverse(u,v,radial=radial and m==oracle)
        z=transmit(corrected,b,radial)
        executed.append(1000.*magnitude(z[:,:2]-u[:,:2]))
    errors.append(np.array(executed))
    return np.stack(errors,axis=-1)


def capture(root,data):
    oracle=data["methods"].index("oracle")
    schedule=units("recorded",data["targets"])
    tapes={}
    tasks=[];scenes=[];worlds=[];scores=[]
    for i,task,scene in schedule:
        seed=int(data["settings"][i])
        origin,layout=name_for(seed,"test")
        if origin==task or scene==layout:raise ValueError("Support and query overlap")
        k=(task,scene)
        if k not in tapes:
            with np.load(root/"tapes"/f"{task}-{scene}.npz",allow_pickle=False) as f:
                n=int(f["length"].sum())
                assert n==len(f["hand"])-1
                tapes[k]=f["pose"][:n].astype(float)
        by_family=[]
        for j,key in enumerate(FAMILIES):
            b,rad=regime(seed,key)
            by_family.append(forecast(tapes[k],b,rad,data["beta"][i,j],oracle))
        tasks.append(task);scenes.append(scene);worlds.append(i)
        scores.append(np.stack(by_family))
    assert len(tapes)==16
    a=np.stack(scores)
    assert np.isfinite(a).all()
    # A constant correction translates both choices equally.
    np.testing.assert_allclose(a[:,:,0,1:5],a[:,:,1,1:5],atol=1.e-10)
    return a,np.array(worlds),np.array(tasks),np.array(scenes)


def report(data,z,group,task):
    results={}
    methods=data["methods"]
    for label in ("all",*SOURCES):
        active=np.ones(len(group),bool) if label=="all" else task==label
        groups=np.unique(group[active])
        blocks=np.stack([z[(group==g)&active].mean(0) for g in groups])
        results[label]={}
        for fam in ("combined",*FAMILIES):
            ix=[1,2,3,4] if fam=="combined" else [FAMILIES.index(fam)]
            stats={}
            for j,name in enumerate(NAMES):
                values=np.take(blocks[...,j],ix,axis=1).mean(1)
                summary=dict(mean=dict(zip(methods,values.mean(0).tolist(),strict=True)))
                gains={}
                for a,b in PAIRS:
                    delta=values[:,methods.index(a)]-values[:,methods.index(b)]
                    gains[a+"-to-"+b]=dict(interval=uncertainty(groups,delta),
                              positive=int(np.sum(delta>1.e-8)),negative=int(np.sum(delta< -1.e-8)))
                stats[name]=dict(**summary,gains=gains)
            results[label][fam]=stats
    return results


def main(root,out):
    data=load(root/"cal-plan")
    z,group,task,scene=capture(root,data)
    summary=report(data,z,group,task)
    out.mkdir(exist_ok=False)
    result=dict(code=sha(__file__),spec=SPEC,rows=len(group),results=summary,
                scenes=len(set(zip(task,scene,strict=True))),pair_ticks=GAPS,
                units="millimeters at the command interface")
    (out/"metrics.json").write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")
    np.savez_compressed(out/"errors.npz",values=z,group=group,task=task,scene=scene,
              settings=data["settings"],fields=NAMES,methods=data["methods"],families=FAMILIES)
    for fam in ("combined","normal","radial"):
        for metric in ("effect24","position","after_inverse"):
            print(fam,metric,{k:round(v,4) for k,v in summary["all"][fam][metric]["mean"].items()})


if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("root",type=Path)
    q.add_argument("out",type=Path)
    a=q.parse_args()
    main(a.root,a.out)
