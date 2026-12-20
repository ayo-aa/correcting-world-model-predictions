"""Audit two-goal outcomes, setup costs and predictions of action differences."""
import argparse
import json
from pathlib import Path

import numpy as np
from surface_analysis import (NPROBE,Q0,GOALS,QUERY,load_panel,truth,
    bootstrap,observe,Experience,histories,run_selected,score)


def check_same(test,predictions,methods):
    """Give identical visible histories identical actions and predictions."""
    routine=observe(test,0,"trajectory")
    selected=predictions["chosen_probe"]
    motion=observe(test,selected,"trajectory")
    checks=[]
    for s in np.unique(test.seed):
        group=np.where(test.seed==s)[0]
        _,labels=np.unique(routine[group],axis=0,return_inverse=True)
        for j in np.unique(labels):
            assert np.ptp(selected[group[labels==j]])==0
        _,labels=np.unique(np.column_stack((routine,motion))[group],axis=0,return_inverse=True)
        for j in np.unique(labels):
            a=group[labels==j]
            if len(a)>1:
                for m in methods:
                    if m=="swapped":continue
                    # Frozen selection, fixed probes and displacement controls
                    # may have consumed a different experiment.
                    if m not in ("active","routine","prior","offset","scale","linear",
                                 "distance","endpoint","trees","trees_distance"):
                        continue
                    np.testing.assert_allclose(np.ptp(predictions[m][a],axis=0),0,atol=1.e-7)
                checks.append(len(a))
    return sum(checks)


def diagnostic(test,result):
    data=json.loads((result/"results.json").read_text())
    with np.load(result/"predictions.npz") as f:
        pred={k:f[k] for k in f.files}
    names=[k for k in data["methods"] if k!="random"]
    np.testing.assert_array_equal(pred["scene"],test.seed)
    np.testing.assert_array_equal(pred["world"],test.world)
    np.testing.assert_array_equal(pred["truth"],test.endpoint[:,Q0:])
    n=len(test.seed)
    i=np.arange(n)
    active=pred["chosen_probe"]
    fixed=data["params"]["trajectory"]["fixed_probe"]
    probes={name:active for name in names}
    for p in range(1,Q0):probes[f"probe_{p}"]=np.full(n,p)
    probes.update(fixed=np.full(n,fixed),prior=np.zeros(n,int),routine=np.zeros(n,int),
                  disagreement=1+pred["uncertainty"].argmax(1))
    _,_,hit,_=truth(test)
    summary={}
    joint={}
    invalid={}
    diff={}
    made={}
    qa,qb=np.triu_indices(len(QUERY),1)
    for m in names:
        k=probes[m]
        error=pred[m]-pred["truth"]
        diff[m]=np.linalg.norm(error[:,qa]-error[:,qb],axis=-1).mean(1)
        distance=np.linalg.norm(pred[m][:,None]-GOALS[None,:,None],axis=-1)
        selected=distance.argmin(2)
        made[m]=hit[i[:,None],np.arange(len(GOALS)),selected]
        joint[m]=made[m].all(1)
        invalid[m]=test.flags[i,k].any(1)|test.flags[:,0].any(1)
        if m=="prior":invalid[m][:]=False
        np.testing.assert_allclose(data["methods"][m]["both"],joint[m].mean())
        np.testing.assert_allclose(data["methods"][m]["success"],made[m].mean())
    for x in (joint,invalid,diff,made):
        x["random"]=np.mean([x[f"probe_{p}"] for p in range(1,Q0)],0)
    probes_active=[f"probe_{p}" for p in range(1,Q0)]
    strict={m:joint[m]&~invalid[m] for m in names}
    strict["random"]=np.mean([strict[m] for m in probes_active],0)
    for m in names+["random"]:
        if m=="swapped":
            penalty=None
        else:
            penalty=float(strict[m].sum())
        summary[m]=dict(joint=float(joint[m].sum()),joint_rate=float(joint[m].mean()),
            successes=made[m].sum(0).tolist(),incident_cases=float(invalid[m].sum()) if penalty is not None else None,
            joint_without_incidents=penalty,delta_error_mm=float(diff[m].mean()),
            active_minus_joint=bootstrap(test.seed,joint["active"].astype(float)-joint[m]),
            active_minus_strict=bootstrap(test.seed,strict["active"].astype(float)-strict[m]) if penalty is not None else None,
            active_minus_delta=bootstrap(test.seed,diff["active"]-diff[m]))
        if m!="random":
            summary[m].update(rescued=int(np.sum(joint["active"]&~joint[m])),
                              broken=int(np.sum(~joint["active"]&joint[m])))
    return dict(cases=n,scores=summary,independent_units="layouts",
                cases_indistinguishable_after_both=check_same(test,pred,names),
                cases_same_as_fixed=int(np.sum(active==fixed)),
                active_strict_hits=made["active"][~invalid["active"]].sum(0).tolist(),
                fixed_strict_hits=made["fixed"][~invalid["fixed"]].sum(0).tolist(),
                pairs_per_case=len(qa),unique_probes=np.unique(active).tolist())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("split",choices=["dev","test"])
    a=p.parse_args()
    result=a.root/f"surf-{a.split}-result"
    test=load_panel(a.root/f"surf-{a.split}",a.split)
    rows=diagnostic(test,result)
    (result/"diagnostics.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
    print("cases",rows["cases"],"probes",rows["unique_probes"],"ties left",rows["cases_indistinguishable_after_both"])
    for k in ("prior","routine","random","fixed","probe_3","active","trees_distance","swapped"):
        z=rows["scores"][k]
        print(k,z["joint"],z["joint_without_incidents"],round(z["delta_error_mm"],3),
            np.round(z["active_minus_joint"],4))
    print("Strict counts",rows["active_strict_hits"],rows["fixed_strict_hits"])


if __name__=="__main__":
    main()
