"""Verify and score the proposed movements after the physical trials complete."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import numpy as np

from continuous_physics import CALIBRATION, LAYOUTS, WORLDS, RADIUS_MM, publish
from surface_analysis import QUERY, bootstrap, sha


def score_hold(outcome,flags,goals):
    dist=np.linalg.norm(outcome[...,:2]-goals,axis=-1)
    valid=~flags.astype(bool).any(-1)
    # An endpoint outside the circle cannot satisfy the hold. An endpoint
    # inside with the entire drift radius inside certifies the complete hold.
    drift=outcome[...,2]
    if np.any(valid & (dist<=RADIUS_MM) & (dist+drift>RADIUS_MM)):
        raise ValueError("Hold ambiguous. Score this case over the substep trace")
    return dist,valid & (dist+drift<=RADIUS_MM)


def count(x):
    return int(np.sum(x))


def read(root):
    plan=json.loads((root/"plan.json").read_text())
    if sha(root/"decisions.npz")!=plan["decision_sha"] or sha(root/"forecasts.npz")!=plan["forecast_sha"]:
        raise ValueError("Frozen decisions or forecasts have changed")
    with np.load(root/"decisions.npz") as f:
        seed,goals,actions,probes,methods,predicted=(f[k] for k in (
            "layout","goals","actions","probes","methods","proposed_endpoints"))
    np.testing.assert_array_equal(seed,np.repeat(LAYOUTS,WORLDS))
    with np.load(root/"forecasts.npz") as d:
        np.testing.assert_array_equal(seed,d["layout"])
        forecasts={k:d[k] for k in d.files if k not in ("layout","relative_costs")}
    total=0
    chunks=[]
    for s in LAYOUTS:
        with np.load(root/"outcomes"/f"{s}.npz") as f,np.load(root/"physics"/f"{s}.npz") as g:
            assert str(f["decision_sha"])==plan["decision_sha"]
            np.testing.assert_array_equal(f["methods"],methods)
            chunks.append((f["measured"],f["flags"],f["original"],f["original_flags"],
                           g["flags"],g["worlds"]))
            total+=int(f["trials"])
    data=list(map(np.concatenate,zip(*chunks)))
    return plan,seed,goals,actions,probes,methods.tolist(),predicted,forecasts,total,*data


def pairwise(y):
    i,j=np.triu_indices(y.shape[1],1)
    return y[:,i]-y[:,j]


def novel(actions,minimum=.5):
    library=np.asarray(CALIBRATION+QUERY)
    same_duration=actions[...,None,1]==library[:,1]
    distance=np.abs(actions[...,None,0]-library[:,0])
    return (np.where(same_duration,distance,np.inf).min(-1)>=minimum)


def analyze(root):
    (plan,seed,goals,actions,probes,methods,pred,forecasts,total,actual,flags,original,
     original_flags,calibration_flags,worlds)=read(root)
    n=len(seed)
    rows=np.arange(n)
    nominal=worlds[:,1]==.18
    assert count(nominal)==len(LAYOUTS)
    old_d,old_ok=score_hold(original[:,None],original_flags[:,None],goals[:,:,None])
    attainable=old_ok.any(-1)
    dist,hit=score_hold(actual,flags,goals[:,None])
    active=probes>=0
    seen=probes.clip(0)
    routine_issue=calibration_flags[:,0].any(-1)
    probe_issue=calibration_flags[rows[:,None],seen].any(-1)
    bad_support=active & (routine_issue[:,None] | probe_issue)
    strict=hit & ~bad_support[...,None]
    new=novel(actions)
    joint=strict.all(-1)
    quantities=dict(strict=strict.mean(-1),joint=joint,goal_only=hit.all(-1),
                short=strict[:,:,0],long=strict[:,:,1],distance=dist.mean(-1),
                new=new.mean(-1),execution_error=flags.astype(bool).any(-1).mean(-1))
    stats={}
    for j,name in enumerate(methods):
        if name.endswith("_grid"):
            idx=(actions[:,j,:,None,:]==np.array(QUERY)).all(-1)
            assert (idx.sum(-1)==1).all()
            np.testing.assert_allclose(actual[:,j],original[rows[:,None],idx.argmax(-1)],rtol=0,atol=0)
            assert not new[:,j].any()
        stats[name]=dict(joint=count(joint[:,j]),individual=count(strict[:,j]),
            short=count(strict[:,j,0]),long=count(strict[:,j,1]),unpenalized_joint=count(hit[:,j].all(-1)),
            mean_distance_mm=float(dist[:,j].mean()),mean_grid_miss_mm=float(old_d.min(-1).mean()),
            calibration_flag=count(bad_support[:,j]),execution_flag=count(flags[:,j].any(-1)),
            new=count(new[:,j]),new_hit=count(new[:,j]&strict[:,j]),
            beyond=count(strict[:,j]&~attainable),joint_beyond=count(joint[:,j]&~attainable.all(-1)),
            nominal=count(nominal&joint[:,j]),changed=count(~nominal&joint[:,j]))
        if name!="direct_free":
            stats[name]["issued_mae_mm"]=float(np.linalg.norm(pred[:,j]-actual[:,j,:,:2],axis=-1).mean())
    q=original[:,:,:2]
    perf={}
    for k,y in forecasts.items():
        d=np.linalg.norm(y-q,axis=-1)
        diff=np.linalg.norm(pairwise(y)-pairwise(q),axis=-1)
        perf[k]=dict(absolute=d.mean(1),paired=diff.mean(1))
    comparisons=[
        ("fixed_free","fixed_grid"),("fixed_free","routine_free"),("fixed_free","prior_free"),
        ("fixed_grid","routine_grid"),("adaptive_free","fixed_free"),("adaptive_grid","fixed_grid"),
        ("adaptive_free","adaptive_grid"),("fixed_free","swapped_free"),
        ("fixed_free","distance_free"),("distance_free","direct_free"),
        ("fixed_free","direct_free"),("direct_free","fixed_grid"),("distance_free","distance_grid"),
        ("prior_free","prior_grid"),("routine_free","routine_grid")]
    changes={}
    for a,b in comparisons:
        i,j=methods.index(a),methods.index(b)
        changes[a+"_minus_"+b]=dict(
            **{k:bootstrap(seed,v[:,i].astype(float)-v[:,j]) for k,v in quantities.items()
               if k in ("joint","distance","strict","short","long")},
            rescued=count(joint[:,i]&~joint[:,j]),lost=count(joint[:,j]&~joint[:,i]),
            rescued_goals=count(strict[:,i]&~strict[:,j]),lost_goals=count(strict[:,j]&~strict[:,i]))
    pre={}
    for a,b in [("fixed","routine"),("fixed","prior"),("fixed","distance"),("fixed","swapped"),
                ("adaptive","fixed"),("routine","prior")]:
        pre[a+"_minus_"+b]={k:bootstrap(seed,perf[a][k]-perf[b][k]) for k in perf[a]}
    fixed=np.stack([joint[:,methods.index(f"p{p}_free")] for p in range(1,7)],axis=1)
    random=fixed.mean(1)
    for k in ["adaptive","fixed"]:
        changes[k+"_minus_uniform"]=bootstrap(seed,joint[:,methods.index(k+"_free")]-random)
    possible=attainable.all(-1)
    summary=dict(frozen=plan,layouts=len(LAYOUTS),cases=n,goals=2*n,hold_tolerance_mm=RADIUS_MM,
        possible=count(attainable),possible_joint=count(possible),calibration_trials=n*len(CALIBRATION),
        execution_trials=total,grid_valid=count(~original_flags.any(-1)),routine_flag=count(routine_issue),
        mean_uniform_joint=float(random.mean()),hindsight_probe_union=count(fixed.any(-1)),
        performance=stats,changes=changes,forecast_changes=pre,
        forecast={k:{f:float(t.mean()) for f,t in v.items()} for k,v in perf.items()})
    result=root/"score"
    result.mkdir(exist_ok=False)
    (result/"results.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    publish(result/"scores.npz",layout=seed,methods=methods,attainable=attainable,hit=hit,
             strict=strict,dist=dist,new=new,bad_support=bad_support,nominal=nominal,actual=actual,
             flags=flags,original=original,original_ok=old_ok)
    with (result/"decisions.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["layout","world","nominal","method","probe","calibration_issue","goal_mm",
                    "stroke_mm","ticks","new","distance_mm","hit","strict","outside_grid"])
        for i,s in enumerate(seed):
            for j,k in enumerate(methods):
                for g in range(2):
                    w.writerow([s,i%WORLDS,nominal[i],k,probes[i,j],bad_support[i,j],goals[i,g,0],
                                *actions[i,j,g],new[i,j,g],dist[i,j,g],hit[i,j,g],strict[i,j,g],not attainable[i,g]])
    for k,d in stats.items():
        print(k,*(d[f] for f in ["joint","individual","new","beyond","nominal","calibration_flag"]))
    print("Grid-possible",count(attainable),count(possible),"unique execution trials",total)
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    analyze(p.parse_args().root)
