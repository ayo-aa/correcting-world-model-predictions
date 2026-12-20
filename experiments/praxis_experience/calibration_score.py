"""Evaluate the frozen calibration comparison with paired scene resampling.

There are 32 independent settings. Four known families share an observation
noise draw and a target layout within one setting. Resampling carries those
families, all tasks and all methods together. Additional estimates evaluate
uniform random movements exactly and shuffle the choice of experiment among
identical H100 starting commands. Only the experiment index is shuffled.
Every estimate still uses the measurements from its own world.
"""
from __future__ import annotations
import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from calibration_map import FAMILIES
from calibration_probes import name_for,SETS
from calibration_rollout import (
    FIELDS,SOURCES,SPEC,HASHES,BANK_HASH,units,filename,with_options,sha,code
)
from calibration_forecast import capture,NAMES

CONDITIONS={"usual":(1,2,3,4),**{v:(i,) for i,v in enumerate(FAMILIES)}}
DERIVED=("random","context","matched")
BASELINES=("raw","constant","single","repeat","ordinary","random","anchor_fixed","context",
    "matched","anchor_geometry","anchor_change","anchor_entropy","anchor_active","anchor_linear",
    "pair_fixed","pair_linear","pair_active","three_fixed","three_active",
    "anchor_active_21","three_active_21","oracle")
PAIRS=(
    ("raw","single"),("raw","anchor_fixed"),("raw","anchor_active"),("raw","pair_fixed"),
    ("raw","three_active"),("single","anchor_active"),("repeat","anchor_active"),
    ("ordinary","anchor_active"),("random","anchor_active"),("anchor_fixed","anchor_active"),
    ("context","anchor_active"),("matched","anchor_active"),
    ("anchor_linear","anchor_fixed"),("anchor_geometry","anchor_active"),
    ("anchor_entropy","anchor_active"),("anchor_change","anchor_active"),
    ("anchor_active","pair_fixed"),("anchor_active","three_active"),
    ("pair_fixed","pair_active"),("pair_linear","pair_fixed"),("pair_fixed","three_active"),
    ("three_fixed","three_active"),("anchor_active","anchor_active_21"),
    ("three_active","three_active_21"),("raw","oracle"))


def memory(root):
    return with_options(root/"cal-plan",root/"cal-alternatives"/"alternatives.npz")


def match_distribution(m):
    """Condition on source command with all candidate choices exchangeable.

    Within the four shifted families a given H100 command occurs in two
    independent settings, each with four conditions. Average over eight
    possible indices, the expected value over all label permutations. For
    normal and radial validation, pair only draws from their own family.
    """
    choice=m["probes"][:,:,m["methods"].index("anchor_active"),1]
    keep=np.arange(1,11)
    if not np.isin(choice,keep).all():raise ValueError("Unexpected anchor choice")
    src=[name_for(int(s),"test") for s in m["settings"]]
    counts=np.zeros((*choice.shape,len(keep)))
    for i,row in enumerate(src):
        src_rows=np.flatnonzero([k==row for k in src])
        assert len(src_rows)==2
        for g in ((0,),(1,2,3,4),(5,)):
            options=choice[src_rows][:,list(g)].ravel()
            counts[i,list(g)]=(options[:,None]==keep).mean(0)
    np.testing.assert_allclose(counts.sum(-1),1.)
    return counts


def variants(m,index,v):
    """Add policies by recombining experiments after all outcomes are scored."""
    current=m["methods"]
    valid=[current.index(f"option_{k}") for k in range(1,11)]
    source=v[:,:,valid]
    ctx=m["context"].argmin(1)[index]
    values={k:v[:,:,current.index(k)] for k in current}
    values["random"]=source.mean(2)
    values["context"]=source[np.arange(len(v)),:,ctx]
    w=match_distribution(m)[index]
    values["matched"]=np.einsum("nfk,nfkp->nfp",w,source)
    for k in ("anchor_fixed","anchor_active","anchor_geometry","anchor_entropy","anchor_change"):
        selected=m["probes"][index,:,current.index(k),1]-1
        assert np.min(selected)>=0
        truth=source[np.arange(len(v))[:,None],np.arange(len(FAMILIES))[None,:],selected]
        np.testing.assert_allclose(values[k],truth,rtol=0.,atol=1.e-10)
    return np.stack([values[k] for k in BASELINES],axis=2)


def gather(root,folder,mode,m):
    if mode=="forecast":
        v,i,t,s=capture(root,m)
        return v,i,t,s,NAMES,dict()
    schedule=units(mode,m["targets"])
    expected={filename(*j) for j in schedule}
    if {f.name for f in folder.glob("*.npz")}!=expected:
        raise ValueError(f"Expected exactly {len(expected)} complete blocks")
    rows=[];raw={};total=0;source={};seen={}
    for ix,task,scene in schedule:
        path=folder/filename(ix,task,scene)
        with np.load(path,allow_pickle=False) as f:
            for k,val in (("index",ix),("task",task),("scene",scene),("mode",mode),("verified",True),
                         ("setting",int(m["settings"][ix])),("methods",m["methods"]),("families",FAMILIES),
                         ("fields",FIELDS),("bank",BANK_HASH),("memory",HASHES),("spec",SPEC),("smoke",False)):
                np.testing.assert_array_equal(f[k],val)
            if json.loads(str(f["code"]))!=code():raise ValueError(f"Code changed for {path.name}")
            v=f["values"]
            assert v.shape==(len(FAMILIES),len(m["methods"]),len(FIELDS)) and np.isfinite(v).all()
            assert np.isin(v[:,:,0],[0.,1.]).all()
            assert np.all(v[:,:,5]==v[0,0,5]) and v[0,0,5]>0
            np.testing.assert_array_equal(v[0,0,:6],f["nominal"])
            np.testing.assert_array_equal(v[:,:,FIELDS.index("interactions")],(m["probes"][ix]>=0).sum(-1))
            assert v[0,0,FIELDS.index("hand_mm")]==0.
            assert v[0,0,FIELDS.index("execute_mm")]==0.
            tag=(task,scene)
            if tag not in seen:seen[tag]=(str(f["raw_sha"]),f["nominal"])
            if seen[tag][0]!=str(f["raw_sha"]):raise ValueError("Changed original trajectory")
            np.testing.assert_array_equal(seen[tag][1],f["nominal"])
            if mode=="recorded":
                with np.load(root/"tapes"/f"{task}-{scene}.npz",allow_pickle=False) as tape:
                    assert str(f["source"])==str(tape["original_sha"])
                    assert f["nominal"][5]==int(tape["length"].sum())
                    assert int(f["nominal"][0])==int(json.loads(str(tape["info"]))["success"])
            else:assert str(f["source"])=="ScriptedPick"
            source[path.name]=sha(path)
            raw[path.name]=str(f["raw_sha"])
            total+=len(np.unique(f["reuse"]))
            rows.append(v)
    g,t,s=map(np.array,zip(*schedule,strict=True))
    return np.stack(rows),g,t,s,FIELDS,dict(files=source,tapes=raw,unique_executions=total,trajectories=len(seen))


@lru_cache(maxsize=12)
def weights(n,repeats=20000):
    draws=np.random.default_rng(40123).integers(0,n,size=(repeats,n))
    counts=np.zeros((repeats,n),dtype="f8")
    np.add.at(counts,(np.arange(repeats)[:,None],draws),1./n)
    return counts


def summarize(blocks,columns):
    """Take paired differences of pre-averaged measurements within settings."""
    ix=np.array([(BASELINES.index(a),BASELINES.index(b)) for a,b in PAIRS])
    diff=blocks[:,ix[:,0]]-blocks[:,ix[:,1]]
    if "success" in columns:diff[:,:,columns.index("success")]*=-1.
    desc=[]
    for i,(a,b) in enumerate(PAIRS):
        for j,k in enumerate(columns):desc.append((a,b,k,i,j))
    conf=np.empty((*diff.shape[1:],2))
    for j in range(len(columns)):
        sampled=np.einsum("si,ic->sc",weights(len(blocks)),diff[:,:,j])
        conf[:,j]=np.quantile(sampled,[.025,.975],axis=0).T
    result={k:{} for k in columns}
    for a,b,k,i,j in desc:
        samples=diff[:,i,j]
        result[k][a+"-to-"+b]=dict(estimate=float(samples.mean()),bounds=conf[i,j].tolist(),
              wins=int(np.sum(samples>1.e-9)),losses=int(np.sum(samples< -1.e-9)),groups=len(blocks))
    return result


def tabulate(v,groups,columns,paired):
    # Dimensions are episodes, hidden settings, policies and measures.
    unique=np.unique(groups)
    all_vals=np.stack([v[groups==g].mean((0,1)) for g in unique])
    means=all_vals.mean(0)
    result=dict(groups=len(unique),blocks=len(v),cases=int(np.prod(v.shape[:2])),
        mean={k:dict(zip(BASELINES,means[:,j].tolist(),strict=True)) for j,k in enumerate(columns)})
    if paired:
        show=[c for c in ("success","position","effect24","after_inverse","predict_mm","hand_mm","execute_mm") if c in columns]
        result["paired"]=summarize(all_vals[:,:,[columns.index(s) for s in show]],show)
    if "success" in columns:
        hit=v[...,columns.index("success")]
        assert (hit>=0).all() and (hit<=1.+1.e-9).all()
        result["changes"]={}
        for k in ("raw","anchor_fixed","pair_fixed","anchor_active"):
            original=hit[:,:,BASELINES.index(k)]
            assert np.isin(original,[0.,1.]).all()
            table={}
            for j,m in enumerate(BASELINES):
                h=hit[:,:,j]
                table[m]=dict(success=float(h.sum()),rescues=float(((1.-original)*h).sum()),
                              losses=float((original*(1.-h)).sum()))
            result["changes"][k]=table
    return result


def analyze(root,mode,folder,out):
    m=memory(root)
    v,i,t,s,columns,meta=gather(root,folder,mode,m)
    values=variants(m,i,v)
    keep=~np.isin(t,SOURCES) if mode=="scripted" else np.ones(len(v),bool)
    n=16 if mode=="scripted" else 7
    assert np.array_equal(np.bincount(i[keep]),np.repeat(n,len(SETS["test"])))
    results={}
    for label in ("primary","all",*np.unique(t)):
        if label=="primary":good=keep
        elif label=="all":good=np.ones(len(v),bool)
        else:good=t==label
        results[label]={}
        for fam,idx in CONDITIONS.items():
            z=values[good][:,list(idx)]
            results[label][fam]=tabulate(z,i[good],columns,label=="primary")
    out.mkdir(exist_ok=False)
    data=dict(mode=mode,labels=BASELINES,fields=columns,spec=SPEC,code=sha(__file__),
          blocks=len(v),methods=len(m["methods"]),cases=len(v)*len(FAMILIES),results=results,
          unique_executions=meta.get("unique_executions"),trajectories=meta.get("trajectories"))
    (out/"summary.json").write_text(json.dumps(data,allow_nan=False,indent=1)+"\n")
    np.savez_compressed(out/"paired.npz",values=values,index=i,task=t,scene=s,primary=keep,fields=columns,
       labels=BASELINES,families=FAMILIES,settings=m["settings"])
    if meta:(out/"inputs.json").write_text(json.dumps(meta,indent=1)+"\n")
    with (out/"task_metrics.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["task","condition","method","cases",*columns])
        for key,d in results.items():
            for fam,record in d.items():
                for method in BASELINES:
                    w.writerow([key,fam,method,record["cases"],*[record["mean"][k][method] for k in columns]])
    print(mode,len(v),data["unique_executions"])
    key="effect24" if mode=="forecast" else "success"
    for fam in ("usual","normal","radial"):
        r=results["primary"][fam]
        print(fam,r["cases"],{k:round(v,4) for k,v in r["mean"][key].items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("mode",choices=("recorded","scripted","forecast"))
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    analyze(a.root,a.mode,a.folder,a.out)
