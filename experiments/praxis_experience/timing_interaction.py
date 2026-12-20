"""Freeze and evaluate a paired linear model of finger offset preferences."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from collect_response import SETTINGS_SHA, sha
from contact_scenes import plan
from critic_data import windows
from paired_layouts import Paired
from timing_behavior import bank

RIDGES = (.01,.1,1.,10.)
MODELS = ("state","delay","additive","interaction")
REGIMES = ("full","restricted")
ROLES = ("fit","select","test")
LEVELS = ("low","base","high")
REFERENCE = 3
D = np.arange(5)
GRID = [(s,d) for s in range(3) for d in range(5)]
LIMITED = [(0,0),(1,0),(2,0),(1,2),(0,2),(1,4),(2,4)]
SETS = dict(all=GRID,held=[(0,4),(2,2)],reverse=[(0,2),(2,4)],
            cross=[(0,2),(0,4),(2,2),(2,4)],ordinary=[(1,d) for d in range(5)],
            interpolate=[(1,1),(1,3)])
FIELDS = ("horizontal","vertical","closure","minimum","final","rise","mean_grip","closure_at_min")
ESTIMATORS = ("exact_direct_first","exact_recurrent_first","exact_readout_first",
              "exact_direct_informative","exact_recurrent_informative","exact_readout_informative",
              "noise_direct_first","noise_recurrent_first","noise_readout_first","exact_cleared_first")


def inputs(a):
    """Eight pre-action measurements for the original command."""
    u = a["requested"][:,0]
    h = a["prior_hand"][:,-1]
    rel = a["prior_obj"][:,-1]-h[:,None,4:7]
    n = np.arange(len(h))
    valid = a["mask"].astype(bool)
    assert valid.any(-1).all()
    nearest = np.where(valid,np.linalg.norm(rel,axis=2),np.inf).argmin(1)
    delta = rel[n,nearest]
    wrist = u[:,:,:3]-h[:,None,:3]
    dist = np.linalg.norm(delta[:,None]-wrist,axis=2)
    x = np.column_stack((np.linalg.norm(delta[:,:2],axis=1),delta[:,2],h[:,3],
                         dist.min(1),dist[:,-1],wrist[:,-1,2],u[:,:,12].mean(1),
                         u[n,dist.argmin(1),12]-h[:,3]))
    assert x.shape==(len(n),len(FIELDS)) and np.isfinite(x).all()
    return x.astype(float)


def design(x, model, mean, scale):
    """Output design matrices indexed by layout, hypothesized delay and term."""
    assert model in MODELS
    s = np.clip((x-mean)/scale,-3.,3.)
    s = np.broadcast_to(s[:,None,:],(len(x),5,len(mean)))
    z = (D-2.)/2.
    d = np.broadcast_to(np.column_stack((z,z*z)),(len(x),5,2))
    blocks = [np.ones((len(x),5,1))]
    if model!="delay":
        blocks.append(s)
    if model!="state":
        blocks.append(d)
    if model=="interaction":
        blocks.extend((s*z[None,:,None],s*(z*z)[None,:,None]))
    return np.concatenate(blocks,axis=-1)


def targets(y, regime):
    """Paired successes at each delay, marginalizing only allowed surfaces."""
    assert regime in REGIMES and y.shape[1:]==(3,5,5)
    cells = GRID if regime=="full" else LIMITED
    delays = sorted(set(d for _,d in cells))
    values = np.stack([y[:,[s for s,j in cells if j==d],d,:].mean(1) for d in delays],1)
    assert np.isfinite(values).all()
    return delays,values-values[:,:,[REFERENCE]]


def winner(score):
    order = np.array([3,0,1,2,4])
    return order[np.asarray(score)[...,order].argmax(-1)]


def ridge(x, response, delays, model, strength):
    mean,sd = x.mean(0),x.std(0)
    scale = np.where(sd>1.e-6,sd,1.)
    m = design(x,model,mean,scale)[:,delays,:]
    m = m.reshape(-1,m.shape[-1])
    reg = np.eye(m.shape[1])*strength*len(m)
    reg[0,0] = 0.
    beta = np.linalg.solve(m.T@m+reg,m.T@response.reshape(-1,5))
    return mean,scale,beta


def apply(model, params, x):
    mean,scale,beta = params
    return design(x,model,mean,scale)@beta


def fit(x, y, task, query, regime):
    """Choose a penalty within the passed tasks, keeping each task intact."""
    delays,response = targets(y,regime)
    assert len(np.unique(task))>=2 and len(set(np.unique(task,return_counts=True)[1]))==1
    result,history = {},{}
    for kind in MODELS:
        risk = []
        for name in np.unique(task):
            held = task==name
            losses = []
            for strength in RIDGES:
                params = ridge(x[~held],response[~held],delays,kind,strength)
                error = apply(kind,params,x[held])[:,delays]-response[held]
                losses.append(np.mean(error[:,:,D!=REFERENCE]**2))
            risk.append(losses)
        loss = np.mean(risk,0)
        at = min(range(len(loss)),key=lambda i:(loss[i],-RIDGES[i]))
        params = ridge(x,response,delays,kind,RIDGES[at])
        result[kind] = apply(kind,params,query)
        history[kind] = dict(ridge=RIDGES[at],risk=loss.tolist(),mean=params[0].tolist(),
                             scale=params[1].tolist(),beta=params[2].tolist())
    constant = int(winner(response.mean((0,1))))
    lookup = np.full(5,constant)
    lookup[delays] = winner(response.mean(0))
    result["constant"] = np.broadcast_to(np.eye(5)[constant],(len(query),5,5))
    result["lookup"] = np.broadcast_to(np.eye(5)[lookup],(len(query),5,5))
    history.update(constant=constant,lookup=lookup.tolist())
    return result,history


def cross_fit(x, y, task, regime):
    """Leave each entire fitting task out, including during ridge selection."""
    scores,history = {},{}
    for name in np.unique(task):
        held = task==name
        out,history[str(name)] = fit(x[~held],y[~held],task[~held],x[held],regime)
        for key,v in out.items():
            scores.setdefault(key,np.empty((len(x),5,5)))[held] = v
    return scores,history


def panel(runs,role):
    assert role in ROLES
    parent = "test" if role=="test" else "fit"
    rows,measurements = windows(runs/f"contact-{parent}-v1",[role])
    assert [(r["task"],r["scene"]) for r in rows]==sorted((t,s) for p,t,s in plan() if p==role)
    assert [r["index"] for r in rows]==list(range(len(rows)))
    return rows,inputs(measurements)


def _fit_only(path):
    """Read the fit prefix of the mixed archive, stopping before tray records."""
    lines = []
    with path.open() as f:
        for line in f:
            if line.strip()=='"rows": [':
                break
            lines.append(line)
        else:
            raise ValueError("Expected a rows array in replay metadata")
        header = json.loads("".join(lines)+'"rows":[]}')
        for _ in range(120):
            block = []
            for line in f:
                if line.strip()=='"role": "select",':
                    raise ValueError("Encountered selection data in fit prefix")
                block.append(line)
                if line.rstrip()=="    },":
                    break
            header["rows"].append(json.loads("".join(block).rstrip()[:-1]))
    return header


def outcomes(runs,role,rows):
    assert role in ROLES
    parent = "test" if role=="test" else "fit"
    arrays,hashes = [],{}
    for level,mu in zip(LEVELS,(.35,1.,1.6),strict=True):
        path = runs/f"lag-{parent}-{level}-v1"/"complete.json"
        info = _fit_only(path) if role=="fit" else json.loads(path.read_text())
        assert info["source"]==sha(runs/"contact-scenes-v1"/"complete.json")
        assert info["panel"]==sha(runs/f"contact-{parent}-v1"/"complete.json")
        assert info["settings"]==SETTINGS_SHA and info["friction"]==mu
        assert info["code"]==sha(Path(__file__).with_name("timing_replay.py"))
        assert all(sha(Path(__file__).with_name(k))==v for k,v in info["programs"].items())
        assert info["delays"]==info["corrections"]==D.tolist()
        lookup = {v["scene"]:v for v in info["rows"] if v["role"]==role}
        assert len(lookup)==len(rows)==sum(v["role"]==role for v in info["rows"])
        labels = []
        for row in rows:
            v = lookup[row["scene"]]
            assert (v["first"],v["task"],v["source"],v["panel"])==(
                row["tick"],row["task"],row["source_sha"],row["panel_sha"])
            assert v["eligible"] and not v["missing_windows"]
            if level=="base":
                assert v["nominal_verified"]
            hit = np.asarray(v["hits"])>0
            np.testing.assert_array_equal(hit,v["success"])
            labels.append(hit)
        arrays.append(np.asarray(labels,dtype=float))
        hashes[level] = sha(path)
    return np.stack(arrays,axis=1),hashes


def version():
    return {name:sha(Path(__file__).with_name(name)) for name in (
        "TIMING_INTERACTION.md","timing_interaction.py","timing_behavior.py",
        "paired_layouts.py","critic_data.py","contact_scenes.py","contact_tape.py")}


def write(path,data):
    with path.open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")


def lock(runs,choices,out):
    """The only replay labels used here are from the 120 fitting layouts."""
    src,policies = bank(runs,choices)
    assert all(k in policies for k in ESTIMATORS)
    rows,x = panel(runs,"fit")
    y,archives = outcomes(runs,"fit",rows)
    task = np.asarray([r["task"] for r in rows])
    memo = dict(code=version(),choices=sha(choices/"complete.json"),fit=archives,
                fields=FIELDS,grid=RIDGES,predictions={},models={})
    out.mkdir(exist_ok=False)
    for role in ROLES:
        records,query = (rows,x) if role=="fit" else panel(runs,role)
        scene = np.asarray([r["scene"] for r in records])
        assert set(scene).isdisjoint(src)
        data = dict(scene=scene,task=np.asarray([r["task"] for r in records]),features=query)
        histories = {}
        for regime in REGIMES:
            scores,history = (cross_fit(x,y,task,regime) if role=="fit" else
                              fit(x,y,task,query,regime))
            data.update({f"{regime}_{k}":v for k,v in scores.items()})
            histories[regime] = history
        path = out/f"{role}.npz"
        np.savez_compressed(path,**data)
        memo["predictions"][role] = sha(path)
        memo["models"][role] = histories
    assert memo["models"]["select"]==memo["models"]["test"]
    write(out/"locked.json",memo)
    print("Locked",memo["predictions"],flush=True)


def memory_modes(p):
    """p[source, true delay, estimated delay]. Keep the source layout paired."""
    assert p.ndim==3 and p.shape[1:]==(5,5) and np.all(p>=0)
    np.testing.assert_allclose(p.sum(2),1.)
    return dict(matched=p,exchanged=p[:,::-1],
                derangement=(p.sum(1,keepdims=True)-p)/4.,
                independent=np.broadcast_to(p.mean(1,keepdims=True),p.shape))


def paired_draws(choices,policies):
    """Retain matched measurement draws when pairing two stochastic rules."""
    out = {}
    with np.load(choices/"choices.npz",allow_pickle=False) as z:
        for name in ESTIMATORS:
            mode,kind,option = name.split("_")
            selection = z["selection_"+option]
            assert np.all((selection==0)|(selection==1)) and np.all(selection.sum(1)==1)
            codes = z["decoded_"+kind][selection.argmax(1)]
            draws = codes[:,:,1:] if mode=="noise" else codes[:,:,:1]
            p = np.eye(5)[draws].transpose(0,2,1,3)
            np.testing.assert_allclose(p.mean(1),policies[name])
            out[name] = p
    return out


def decisions(scores,p,y,delays,erased=False):
    """Evaluate every inferred offset before taking the practice expectation."""
    acts = winner(scores)
    if erased:
        acts = np.broadcast_to(winner(scores.mean(1))[:,None],acts.shape)
    actual = y[np.arange(len(y))[:,None,None],np.arange(len(delays))[None,:,None],acts[:,None,:]]
    return np.einsum("sce,nce->snc",p[:,delays],actual)


def paired(a,b,stat,uncertainty=False):
    diff = (a-b).reshape(len(stat.source),-1,a.shape[1],a.shape[2]).mean((1,3))
    result = dict(gains=float((a*(1.-b)).sum((1,2)).mean()),
                  losses=float(((1.-a)*b).sum((1,2)).mean()),mean=stat.mean(diff))
    if uncertainty:
        result.update(stat.report(diff))
    return result


def compare(y,delays,models,policies,stat,main):
    n = len(y)
    identity = np.broadcast_to(np.eye(5),(len(stat.source),5,5))
    methods = {**models,"sync":np.broadcast_to(np.eye(5),(n,5,5))}
    true = {k:decisions(v,identity,y,delays) for k,v in methods.items()}
    for k in D:
        true[f"fixed_{k}"] = np.broadcast_to(y[:,:,k],true["sync"].shape)
    best = int(winner(y.sum((0,1))))
    true["best_fixed"] = true[f"fixed_{best}"]
    score = lambda v:float(v.sum((1,2)).mean())
    y0 = true["interaction"]
    truth = dict(counts={k:score(v) for k,v in true.items()},
                 comparisons={k:paired(y0,v,stat,main) for k,v in true.items() if k!="interaction"})
    known = sum(y[:,delays==d].sum(1).max(1).sum() for d in np.unique(delays))
    bounds = dict(cases=int(y.shape[0]*y.shape[1]),best_fixed=best,
                  common=int(y.sum(1).max(1).sum()),layout_delay=int(known),
                  layout_delay_surface=int(y.max(2).sum()),
                  mixed=int((y.max(2)!=y.min(2)).sum()))
    erased = decisions(models["interaction"],identity,y,delays,erased=True)
    estimates = {}
    for key in ESTIMATORS:
        # Pair matched and counterfactual actions at the same source and draw.
        # Only the random delay assignment is marginalized independently.
        p = policies[key].reshape(-1,5,5)
        choices = {k:decisions(models["interaction"],v,y,delays)
                   for k,v in memory_modes(p).items()}
        matched = choices.pop("matched")
        choices.update(erased=erased[:1],best_fixed=true["best_fixed"][:1],
                       fixed_3=true["fixed_3"][:1],constant=true["constant"][:1],state=true["state"][:1],
                       additive=decisions(models["additive"],p,y,delays),
                       sync=decisions(methods["sync"],p,y,delays),
                       direct_sync=decisions(methods["sync"],np.repeat(
                           policies["exact_direct_first"][:,0],policies[key].shape[1],axis=0),y,delays))
        primary = main and key in ("exact_direct_first","exact_recurrent_first","exact_readout_first")
        estimates[key] = dict(matched=score(matched),counts={k:score(v) for k,v in choices.items()},
                              comparisons={k:paired(matched,v,stat,primary) for k,v in choices.items()})
    return dict(bounds=bounds,truth=truth,estimated=estimates)


def score(runs,choices,out):
    """Verify all frozen predictions before opening the two secondary label sets."""
    lockfile = out/"locked.json"
    meta = json.loads(lockfile.read_text())
    assert meta["code"]==version() and meta["choices"]==sha(choices/"complete.json")
    for role in ROLES:
        assert sha(out/f"{role}.npz")==meta["predictions"][role]
    src,policies = bank(runs,choices)
    policies = paired_draws(choices,policies)
    for role in ROLES:
        rows,x = panel(runs,role)
        with np.load(out/f"{role}.npz",allow_pickle=False) as f:
            data = dict(f)
        np.testing.assert_array_equal(x,data["features"])
        np.testing.assert_array_equal([r["scene"] for r in rows],data["scene"])
        np.testing.assert_array_equal([r["task"] for r in rows],data["task"])
        observed,hashes = outcomes(runs,role,rows)
        if role!="test":
            assert hashes==meta["fit"]
        stat = Paired(src//100,data["task"])
        report = dict(role=role,locked=sha(lockfile),labels=hashes,
                      predictions=meta["predictions"][role],regimes={})
        for regime in REGIMES:
            scores = {k.removeprefix(regime+"_"):x for k,x in data.items() if k.startswith(regime+"_")}
            groups = {}
            for key,cells in SETS.items():
                settings,delays = np.asarray(cells).T
                y = observed[:,settings,delays]
                groups[key] = compare(y,delays,scores,policies,stat,key=="all")
            report["regimes"][regime] = groups
            print(role,regime,groups["all"]["truth"]["counts"],flush=True)
            print("Practice",groups["all"]["estimated"]["exact_direct_first"]["matched"],flush=True)
        write(out/f"{role}.json",report)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step",choices=("lock","score"))
    for key in ("runs","choices","out"):
        parser.add_argument(key,type=Path)
    a = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Replay verification requires Python assertions")
    (lock if a.step=="lock" else score)(a.runs,a.choices,a.out)
