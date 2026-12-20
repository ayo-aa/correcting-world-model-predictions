"""Audit independent supplemental replay and decompose learned matching into its two operations."""
from __future__ import annotations
from pathlib import Path
from argparse import ArgumentParser
import json
import numpy as np

import bounded_audit as audit
import bounded_inputs as inputs
import bounded_stream as study
import bounded_supplement as supplement
from bounded_scores import KEYS,METHODS
from bounded_forecasts import direction,SECTIONS
from bounded_stats import Paired
from joint_response import require
from collect_response import sha
import joint_update as update

EXTRA=supplement.POLICIES
COMPARE=(("learned","diagonal_physical"),("learned","diagonal"),
         ("learned","physical_read"),("learned","learned_read"),
         ("learned_read","scales"),("physical_read","scales"),
         ("diagonal","diagonal_physical"),("diagonal_physical","scales"),
         ("diagonal_physical","local"),("diagonal_physical","original"),
         ("diagonal_physical","wait"),("diagonal_physical","wait001"))
TERMS=("write","read","interaction")


def decompose(data):
    # g denotes the learned matcher and s the physical likelihood. Writer comes first.
    gg,gs,sg,ss=(data[k] for k in ("learned","physical_read","learned_read","scales"))
    write=.5*((gg-sg)+(gs-ss))
    read=.5*((gg-gs)+(sg-ss))
    interaction=gg-gs-sg+ss
    np.testing.assert_allclose(write+read,gg-ss,rtol=0,atol=1.e-12)
    return write,read,interaction


def files(base):
    records={}
    reports=[]
    for p in range(supplement.SPLITS):
        directory=base/"runs"/f"bounded-cross-{p}-v1"
        report=json.loads((directory/"complete.json").read_text())
        rows=report.pop("rows")
        reports.append(dict(job=report.pop("job"),part=p,sha=sha(directory/"complete.json")))
        require(len(rows)==108//supplement.SPLITS and report==supplement.protocol(p)
                and json.loads((directory/"plan.json").read_text())==report,"Changed supplementary protocol")
        for item in rows:
            f=item["file"]
            require(f==Path(f).name and f not in records and sha(directory/f)==item["sha"],"Invalid scene archive")
            records[f]=p,directory/f,item
    require(len(records)==108,"Missing scenes")
    return records,reports


def validate_edits(commands,z,noise,theta,observed,late):
    n=len(z)
    h,m=theta.shape[1:3]
    require(h==2 and m==len(EXTRA) and theta.shape==late.shape==(n,h,m,2,7)
            and observed.shape==(n,h,m,12,7),"Invalid correction log")
    np.testing.assert_array_equal(observed[...,:2,:],np.broadcast_to(z[:,None,None,1:3],(n,h,m,2,7)))
    for j in range(m):
        edits=audit.actions(commands,theta[:,:,j])
        first=np.broadcast_to(z[:,None,:1],(n,2,1,7))
        y=np.concatenate((first,observed[:,:,j]),2)+noise[:,None]
        fit=update.infer(commands.repeat(h,axis=0),y.reshape(-1,13,7),edits.reshape(-1,12,7),
                         noise=.002,nodes=321)
        np.testing.assert_allclose(fit.reshape(n,h,2,7),late[:,:,j],rtol=0,atol=1.e-9)


def validate_outcomes(values):
    require(values.ndim==4 and values.shape[1:]==(2,len(EXTRA),len(KEYS)) and np.isfinite(values).all(),
            "Unexpected outcome data")
    a={k:values[...,i] for i,k in enumerate(KEYS)}
    require(all(np.isin(a[k],[0,1]).all() for k in ("success","confirmed","continuous","late_hit","off_table"))
            and np.all(a["continuous"]<=a["confirmed"]) and np.all(a["confirmed"]<=a["success"])
            and np.all((a["hit"]>=0)==a["success"]) and not np.any(a["late_hit"]*a["success"])
            and np.min(values[...,5:])>=0. and a["command_clipped"].max()<=1.
            and a["peak_edit_mrad"].max()<=120.+1.e-9,"Invalid supplementary event or command")


def verify(base,main):
    require(tuple(main["methods"])==METHODS and main["reference"]==supplement.MAIN
            and main["program"]==sha(Path(audit.__file__)),"Unexpected primary results")
    primary,sources=audit.schedule(base)
    require(sources==main["sources"],"Altered primary replay")
    records,reports=files(base)
    design,entries=study.assignments(base/"runs")
    u,_,z=inputs.load(base,"query")
    noise=inputs.query_noise()
    theta=supplement.estimates(base)
    values=np.full((study.BLOCKS,study.Q,2,len(METHODS)+len(EXTRA),len(KEYS)),np.nan)
    seen=np.zeros((study.BLOCKS,study.Q),int)
    trials=0
    for bank,e,ids in entries:
        if bank!="query":
            continue
        k=tuple(ids.T)
        _,previous,ref=primary.pop(e["file"])
        part,path,row=records.pop(e["file"])
        require(all(row[i]==ref[i] for i in ("source","sensor","panel","scene","task")) and
                np.all(design["goal"][k]%supplement.SPLITS==part),"Mismatched layouts")
        with np.load(path,allow_pickle=False) as a, np.load(previous,allow_pickle=False) as b:
            np.testing.assert_array_equal(a["ids"],ids)
            np.testing.assert_array_equal(b["ids"],ids)
            np.testing.assert_array_equal(a["initial"],theta[k])
            np.testing.assert_array_equal(a["nominal"],b["nominal"])
            require(int(a["scene"])==row["scene"] and str(a["task"])==row["task"],"Unexpected trial identity")
            validate_edits(u[k],z[k],noise[k],theta[k],a["positions"],a["final"])
            val=a["values"]
            validate_outcomes(val)
            count=sum(len({tuple(t.ravel()) for t in x.reshape(-1,2,7)}) for x in theta[k])
            require(count==int(a["count"])==row["count"],"Wrong branch count")
            trials+=count
            values[k]=np.concatenate((b["values"],val),axis=2)
            seen[k]+=1
    require(not records and not primary and np.all(seen==1) and np.isfinite(values).all(),
            "Gap or overlap in paired results")
    return values,dict(sources=reports,branch_count=trials,assigned=study.BLOCKS*study.Q*2*len(EXTRA))


def effect(values,stats,field):
    raw={label:values[:,:,:,i,KEYS.index(field)] for i,label in enumerate((*METHODS,*EXTRA))}
    x={label:direction(y) for label,y in raw.items()}
    direct=[x[a]-x[b] for a,b in COMPARE]
    delta=np.stack([*direct,*decompose(x)],axis=-1)
    names=[a+"_minus_"+b for a,b in COMPARE]+list(TERMS)
    groups={}
    for key,cols in SECTIONS.items():
        shared=min(cols)>=8
        flags=[not shared]*len(direct)+[False]*len(TERMS)
        report=dict(zip(names,stats.summarize(delta,cols,binary=flags),strict=True))
        totals={}
        for label in raw:
            sample=raw[label][:,cols] if shared else x[label][:,cols]
            totals[label]=dict(trials=int(sample.size),total=int(sample.sum()),mean=float(sample.mean()))
        for (a,b),name in zip(COMPARE,names):
            out=report[name]
            if shared:
                d=raw[a][:,cols]-raw[b][:,cols]
                out.update(wins=int((d>0).sum()),losses=int((d<0).sum()),ties=int((d==0).sum()))
            require(np.isclose(out["mean"],totals[a]["mean"]-totals[b]["mean"])
                    and out["wins"]-out["losses"]==totals[a]["total"]-totals[b]["total"]
                    and out["wins"]+out["losses"]+out["ties"]==totals[a]["trials"],
                    "Inconsistent means or discordances")
        groups[key]=dict(totals=totals,comparisons=report,queries=study.BLOCKS*len(cols),
                         averaged_histories=shared)
    return groups


def run(base,out):
    origin=base/"bounded-task-results-v2.json"
    main=json.loads(origin.read_text())
    values,meta=verify(base,main)
    stats=Paired(study.design()["goal"])
    results={}
    for field in ("success","confirmed","continuous","off_table"):
        results[field]=effect(values,stats,field)
        for group,r in results[field].items():
            for name in METHODS:
                require(main["effects"][field][group]["totals"][name]==r["totals"][name],
                        "Primary results changed")
        print(field,results[field]["exact"]["totals"],flush=True)
    report=dict(**meta,format="bounded-attribution-v1",effects=results,primary=sha(origin),
                source=sha(Path(__file__)),bootstrap=sha(Path(__file__).with_name("bounded_stats.py")))
    with out.open("x") as f:
        json.dump(report,f,allow_nan=False,indent=2,sort_keys=True)
        f.write("\n")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("out",type=Path)
    run(**vars(p.parse_args()))
