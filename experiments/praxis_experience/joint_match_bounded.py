"""Supplementary forecast comparison of frozen matching rules in eight slots.

Names give the writer first, followed by the reader. The GRU observer writes
the same 14 physical estimates for all rules. No task outcome enters this study.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import bounded_forecasts as bf
import bounded_inputs as bi
import bounded_predict as bp
import bounded_store as store
import bounded_stream as design
from bounded_stats import Paired
from collect_response import sha
import joint_match_control as control
import joint_model as observer
import joint_prefix as physical
from joint_response import require

HERE = Path(__file__).resolve().parent
CONTROL = "c4029123136b63a66ed6cfd0cc52810e5a05ac8ea46b5503448d8716507f9e12"
BASELINE = "a06fc222356e7fcc4da45e06bb77190486d26a46deac02241d4920a77d9ee163"
EXISTING = {"gg":"learned","gs":"physical_read","sg":"learned_read","ss":"scales"}
FILES = ("joint_match_bounded.py","bounded_forecasts.py","bounded_stats.py","joint_match_control.py")


def reference(base):
    path = base/"bounded-accuracy-v2.json"
    require(sha(path)==BASELINE and sha(base/"fit-match-control-v1/complete.json")==CONTROL,
            "Supply the locked comparison and observer.")
    ref = json.loads(path.read_text())
    require(ref["program"]==sha(HERE/"bounded_forecasts.py") and ref["bootstrap"]==sha(HERE/"bounded_stats.py")
            and ref["reference"]==bf.REFERENCE, "Changed score or bootstrap.")
    return ref


def write_banks(base,dest,models,archive):
    """Recreate the reference writer and persist the new bank before queries."""
    u,y,_ = bi.load(base,"write")
    u,y = (x.reshape(-1,design.WRITES,13,7) for x in (u,y))
    keys = observer.infer(observer.load(base/"fit-joint-cpu","gru"),u,y).astype(float)
    np.testing.assert_array_equal(keys.reshape(archive.shape),archive)
    banks = {"g":store.reload(base/"bounded-keys-v2","learned"),
             "s":store.reload(base/"bounded-scales-v2","scales")}
    rebuilt = store.store(u,y,keys,"learned",models["g"])
    for a,b in zip(rebuilt,banks["g"],strict=True):
        np.testing.assert_array_equal(a,b)
    values,count,times = store.store(u,y,keys,"learned",models["f"])
    file = dest/"feedforward.npz"
    np.savez_compressed(file,values=values,count=count,times=times)
    with np.load(file,allow_pickle=False) as z:
        banks["f"] = tuple(z[k] for k in ("values","count","times"))
    for a,b in zip(banks["f"],(values,count,times),strict=True):
        np.testing.assert_array_equal(a,b)
    return banks


def query(x,y,banks,models,existing,records):
    """Limit the available query measurements to the initial pose and two ticks."""
    n,q = x.shape[:2]
    require(x.shape==y.shape==(n,q,3,7),"Supply only two measured transitions.")
    loc = physical.infer(x.reshape(-1,3,7),y.reshape(-1,3,7),noise=.002,nodes=321).reshape(n,q,2,7)
    np.testing.assert_array_equal(bp.both(loc),existing["local"])
    estimates = {"local":bp.both(loc),"original":np.zeros_like(existing["local"])}
    probabilities = {}
    for w,bank in banks.items():
        for r in ("g","f","s"):
            key = w+r
            if key in ("gs","ss"):
                # The archived scale forecasts already use these checked banks and local fit.
                estimates[key] = existing[EXISTING[key]]
                probabilities[key] = records["p_"+EXISTING[key]]
            else:
                estimate,p = bp.lookup(models.get(r),x,y,loc,bank,"scales" if r=="s" else "learned")
                if key in EXISTING:
                    np.testing.assert_array_equal(estimate,existing[EXISTING[key]])
                    np.testing.assert_array_equal(p,records["p_"+EXISTING[key]])
                estimates[key],probabilities[key] = estimate,p
    return estimates,probabilities


def indicators(p,times,labels):
    """Score origin only after every estimate has been made."""
    b,q,h,slots = p.shape
    require(times.shape==(b*h,slots-1) and labels.shape[:3]==(b,q,h) and h==2
            and np.isfinite(p).all() and (p>=0.).all() and np.allclose(p.sum(-1),1.),
            "Invalid probabilities or histories.")
    t = times.reshape(b,1,h,-1)
    require((t>=-1).all() and (t<labels.shape[-1]).all() and ((p[...,:-1]==0.)|(t>=0)).all(),
            "Empty or invalid slot received mass.")
    hit = np.take_along_axis(labels,np.maximum(t,0),axis=-1)&(t>=0)
    accept = p[...,-1]<.5
    index = p[...,:-1].argmax(-1)
    same = np.take_along_axis(hit,index[...,None],axis=-1)[...,0]
    return dict(survival=hit.any(-1),accept=accept,correct_origin=accept&same,
                wrong_origin=accept&~same,high_confidence_wrong=(p[...,-1]<.001)&~same)


def counts(data,columns,other=False):
    """Keep both banks for shared queries. Each shared query still gets one weight."""
    a = np.array(columns)
    require((a<8).all() or (a>=8).all(),"Use one common assignment scheme.")
    def choose(v):
        return v[:,a,(a%2)^int(other)] if (a<8).all() else v[:,a]
    out = {key:int(choose(v).sum()) for key,v in data.items()}
    out["n"] = int(choose(data["accept"]).size)
    return out


def contrasts(x):
    """Paired differences in the units supplied, first rule minus second rule."""
    d = {"ff-gg":x["ff"]-x["gg"],"ff-ss":x["ff"]-x["ss"],
         "ss-gg":x["ss"]-x["gg"]}
    for k in "gfs":
        d["f"+k+"-g"+k] = x["f"+k]-x["g"+k]
        d[k+"f-"+k+"g"] = x[k+"f"]-x[k+"g"]
    d["interaction"] = d["ff-fg"]-d["gf-gg"]
    return d


def analyze(design_table,estimates,probabilities,banks,command,truth,ref):
    paired = Paired(design_table["goal"])
    labels = bf.origins(design_table)
    raw = {k:bf.prediction_loss(command,truth,theta) for k,theta in estimates.items()}
    loss = {k:bf.direction(v) for k,v in raw.items()}
    other = {k:bf.direction(v,other=True) for k,v in raw.items()}
    flags = {k:indicators(p,banks[k[0]][2],labels) for k,p in probabilities.items()}
    result = {}
    for regime,cols in bf.SECTIONS.items():
        summary = {k:{"error_mrad":float(v[:,cols].mean())} for k,v in loss.items()}
        changes = {"error_mrad":contrasts(loss)}
        for k in flags:
            summary[k].update(counts(flags[k],cols))
        for stat in ("correct_origin","wrong_origin","accept"):
            rates = {k:bf.direction(v[stat]) for k,v in flags.items()}
            changes[stat] = {"ff-gg":rates["ff"]-rates["gg"]}
        if regime in ("exact","drift"):
            for k in flags:
                summary[k]["replaced"] = dict(error_mrad=float(other[k][:,cols].mean()),
                                                **counts(flags[k],cols,other=True))
            changes["error_mrad"]["ff_replaced-ff"] = other["ff"]-loss["ff"]
            changes["replaced_accept"] = {"ff-gg":bf.direction(flags["ff"]["accept"],True)
                                         -bf.direction(flags["gg"]["accept"],True)}
        changes["error_mrad"]["ff-local"] = loss["ff"]-loss["local"]
        checks = {**EXISTING,"local":"local","original":"original"}
        for k,name in checks.items():
            np.testing.assert_allclose(summary[k]["error_mrad"],ref["groups"][regime][name]["error_mrad"],
                                       rtol=0.,atol=1e-13)
            if k in flags:
                measured = ref["recognition"][name][regime]
                for z in (False,True) if regime in ("exact","drift") else (False,):
                    expected = measured["replaced"] if z else measured
                    assert_counts = counts(flags[k],cols,z)
                    require(all(expected[t]==v for t,v in assert_counts.items()),"Changed recognition totals.")
        keys = [(stat,k) for stat,items in changes.items() for k in items]
        stacked = np.stack([changes[stat][k] for stat,k in keys],-1)
        # A mean over both banks can be half a binary event.
        draws = paired.summarize(stacked,cols,binary=[s!="error_mrad" and cols[0]<8 for s,k in keys])
        effects = {stat:{} for stat in changes}
        for (stat,k),value in zip(keys,draws,strict=True):
            effects[stat][k] = value
        expected = ref["groups"][regime]["scales"]["minus_learned"]
        for k in ("mean","ci95","crossed_mean","crossed_ci95"):
            np.testing.assert_allclose(effects["error_mrad"]["ss-gg"][k],expected[k],rtol=0.,atol=1e-12)
        result[regime] = dict(summary=summary,effects=effects)
        print(regime,{k:round(v["error_mrad"],6) for k,v in summary.items()},flush=True)
    return result


def run(base,dest):
    torch.set_num_threads(1)
    ref = reference(base)
    existing,records,archive = bf.read(base)
    models = {"g":control.reference(base)[1],"f":control.load(base,base/"fit-match-control-v1")}
    dest.mkdir(exist_ok=False)
    banks = write_banks(base,dest,models,archive)
    u,y,z = bi.load(base,"query")
    estimates,probability = query(u[:,:,:3].copy(),y[:,:,:3].copy(),banks,models,existing,records)
    np.savez_compressed(dest/"probability.npz",**{k:p for k,p in probability.items() if "f" in k})
    sections = analyze(design.design(),estimates,probability,banks,u,z,ref)
    report = dict(format="joint-match-bounded-v1",reference=bf.REFERENCE,control=CONTROL,
                  baseline=BASELINE,models=store.LOCK,stream=store.MEASURED,gru=store.MATCH,
                  versions={k:sha(HERE/k) for k in FILES},sections=sections,
                  files={k:sha(dest/k) for k in ("probability.npz","feedforward.npz")},
                  notes=["Supplementary forecast analysis on opened measurements.",
                         "Codes give writer then reader. g means GRU, f feedforward and s physical scales.",
                         "All methods use the same GRU observer and two-tick local fit with sigma 0.002.",
                         "The interaction equals (ff - fg) - (gf - gg). Positive differences imply higher values.",
                         "Drift origin tracks the related prior setting. The two settings differ.",
                         "Shared queries count both banks. Their mean enters the paired bootstrap once.",
                         "The last ten ticks supply mean absolute joint error in milliradians."])
    with (dest/"complete.json").open("x") as f:
        json.dump(report,f,allow_nan=False,indent=2,sort_keys=True)
        f.write("\n")
    print(sha(dest/"complete.json"))
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    parser.add_argument("dest",type=Path)
    run(**vars(parser.parse_args()))
