"""Paired task results with altered histories and response-aware updates.

All visits for both directions remain together when estimating uncertainty.
For a control with two equally legitimate histories, summarize their mean per
query and count discordances over both possible histories separately.
"""
from __future__ import annotations
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
from collect_response import sha
from joint_response import require
from bounded_replay import KEYS,METHODS
from bounded_forecasts import direction,SECTIONS
from bounded_audit import verify
from bounded_stream import design
from bounded_stats import Paired

COMPARISONS=(
    ("learned","replaced"),("learned","local"),("learned","scales"),("learned","wait"),
    ("learned","wait001"),("learned","original"),("learned","learned_fixed"),
    ("local","local_fixed"),("local","wait"),("local","original"),("scales","scales_fixed"),
    ("learned_fixed","local_fixed"),("learned_fixed","replaced_fixed"),
    ("learned_fixed","scales_fixed"),("learned_fixed","wait"),("learned_fixed","wait001"),
    ("scales","local"),("scales_fixed","local_fixed"),("wait","wait001"),("wait","original"))
FIELDS=("success","confirmed","continuous","off_table","pinch_mm","object_mm","offset_mrad","command_clipped")


def select(values,j):
    arrays={key:values[:,:,:,i,j] for i,key in enumerate(METHODS)}
    arrays["replaced"]=arrays["learned"][:,:,::-1]
    arrays["replaced_fixed"]=arrays["learned_fixed"][:,:,::-1]
    return arrays


def pairwise(values,stats,field):
    raw=select(values,KEYS.index(field))
    names=list(raw)
    # Shared controls (unrelated, recent and ordinary) average two histories for inference.
    x={name:direction(r) for name,r in raw.items()}
    binary=field in ("success","confirmed","continuous","off_table")
    delta=np.stack([x[a]-x[b] for a,b in COMPARISONS],axis=-1)
    groups={}
    for k,cols in SECTIONS.items():
        shared=min(cols)>=8
        group={"n":len(values)*len(cols),"both_histories":shared}
        valid=[j for j,(a,b) in enumerate(COMPARISONS) if not (shared and b.startswith("replaced"))]
        scores=stats.summarize(delta[:,:,valid],cols,binary=binary and not shared)
        comparisons={}
        totals={}
        for name in names:
            if shared and name.startswith("replaced"):
                continue
            tally=raw[name][:,cols] if shared else x[name][:,cols]
            totals[name]=dict(mean=float(tally.mean()),trials=tally.size)
            if binary:
                totals[name]["total"]=int(tally.sum())
            require(abs(tally.mean()-x[name][:,cols].mean())<1.e-10,"Averaging changed the estimand")
        for j,row in zip(valid,scores,strict=True):
            a,b=COMPARISONS[j]
            direct=totals[a]["mean"]-totals[b]["mean"]
            require(np.isclose(row["mean"],direct),"Paired effect does not match totals")
            if binary and shared:
                effect=raw[a][:,cols]-raw[b][:,cols]
                row.update(wins=int((effect>0).sum()),losses=int((effect<0).sum()),ties=int((effect==0).sum()))
            if binary:
                require(row["wins"]-row["losses"]==totals[a]["total"]-totals[b]["total"]
                        and row["wins"]+row["losses"]+row["ties"]==totals[a]["trials"],
                        "Discordances do not match raw outcomes")
            comparisons[a+"_minus_"+b]=row
        group.update(totals=totals,comparisons=comparisons)
        groups[k]=group
    return groups


def summarize(arrays):
    study=design()
    stats=Paired(study["goal"])
    outputs={}
    for field in FIELDS:
        outputs[field]=pairwise(arrays,stats,field)
        s=outputs[field]["exact"]["comparisons"]
        a=s["learned_minus_replaced"]
        b=s["learned_minus_local"]
        print(field,"vs replacement",round(a["mean"],5),np.round(a["ci95"],5),
              "vs current",round(b["mean"],5),np.round(b["ci95"],5),flush=True)
    return outputs


def run(base,out):
    arrays,info=verify(base)
    print("Valid branches",info["executions"],flush=True)
    scores=summarize(arrays)
    info.update(format="bounded-task-results-v2",effects=scores,methods=METHODS,
                fields=dict(off_table="Simulator failure flag, including distractor failures",
                            command_clipped="Fraction of commands with a joint exceeding a control limit"),
                analysis=sha(Path(__file__)),statistics=sha(Path(__file__).with_name("bounded_stats.py")))
    with out.open("x") as f:
        json.dump(info,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("out",type=Path)
    run(**vars(p.parse_args()))
