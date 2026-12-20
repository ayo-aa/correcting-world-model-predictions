"""Ask whether a robot's own earlier errors improve subsequent visual prediction.

Freeze the correction for each proposal before allowing any observations from
that proposal into memory. Compare the first three discrepancies with the
same number of observations from a different episode of the same source task.
In the 16 new tasks, only the first recorded decision gets feedback. Its
original continuation supplies one observation for four future alternatives.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from reliability_capture import sha
from reliability_ranking import summarize, group_matrix
from reliability_scale import metric, overlap, plan as initial, weights, source, part, alternatives

SHRINK = (1., 4., 16.)
REFERENCE = ("fixed", "command", "combined")
HISTORY = ("static", "first", "other", "online", "last")
COMPARISONS = (("first", "static"), ("first", "other"), ("online", "static"),
               ("last", "static"), ("online", "first"))
MEASURES = ("mse", "exterior", "wrist", "switch", "strength")


def plan(root):
    parent = initial(root)
    out = root/"reliability-analysis"
    info = dict(code=sha(__file__), parent=parent, shrinkage=SHRINK, base=REFERENCE, history=HISTORY,
        observations="Update with the signed alignment of the realized residual and the predicted RGB change.",
        units="One coefficient per view and horizon. Residual precision scales with the amount of change.",
        strength="Primary prior equals four average training observations per view and horizon.",
        primary="Compare the combined estimator adjusted by the first three observations to frozen combined.",
        alternative="Hold the number of readings fixed. Use all donors from the same task in turn and average losses.",
        rolling="Use all earlier observations, or just the immediately preceding one. Before every action, freeze the prediction.",
        test="Evaluate all source calls after the first three. On new tasks give feedback only on the first original "
             "candidate and evaluate all four proposals in the second call.",
        inference="Use paired scene IDs for the H100 source comparison and tasks for the CPU set.",
        limitations="H100 source results are exploratory. Later commands in a run may be related to earlier ones.",
        scores=MEASURES, comparisons=COMPARISONS)
    p = out/"memory-plan.json"
    msg = json.dumps(info, indent=2, sort_keys=True)+"\n"
    if p.exists() and p.read_text() != msg:
        raise ValueError("Changed memory design")
    if not p.exists():
        p.write_text(msg)
    return sha(p)


def update(prior, innovation, energy, strength):
    """Correct a frozen coefficient using accumulated past measurements."""
    if (innovation.shape != energy.shape or strength.shape != (3, 2) or np.any(strength <= 0.)
            or np.any(energy < 0.) or not np.isfinite(innovation).all()):
        raise ValueError("Require finite and aligned correction evidence")
    return (prior+innovation/(strength+energy)).clip(0., 1.)


def previous(values):
    return np.concatenate([np.zeros_like(values[:1]),np.cumsum(values[:-1], axis=0)])


def memory(z, alpha, initial, others, strength, n, branches=False):
    """Indices for each history are provided in chronological order."""
    energy = z["movement"]
    dx = overlap(z)-alpha*energy
    if (len(others) < 1 or len(initial) < 1 or len(initial) >= n or max(initial) != len(initial)-1
            or min(initial)!=0 or np.min(others)<n or np.max(others)>=len(dx)
            or np.asarray(others).shape!=(len(others),len(initial))):

        raise ValueError("Require a prior observation, a later proposal and independent donors")
    test = np.arange(len(initial), n)
    baseline = alpha[test]
    out = {"static": baseline[None]}
    def shared(ix):
        return update(baseline, dx[ix].sum(0), energy[ix].sum(0), strength)
    out["first"] = shared(initial)[None]
    out["other"] = np.stack([shared(ix) for ix in others])
    if branches:
        if len(initial) != 1 or n != 5:
            raise ValueError("Four alternatives must share one observation")
        out["online"] = out["last"] = out["first"]
        return out
    out["online"] = update(baseline, previous(dx[:n])[test], previous(energy[:n])[test], strength)[None]
    out["last"] = update(baseline, dx[test-1], energy[test-1], strength)[None]
    return out


def load_case(root, name, s, cpu):
    if name == "held":
        c = part(cpu, name)
        x = {k:v[np.arange(len(v))%5!=4] for k,v in c.items()}
    else:
        x = part(s,name)
    path = root/"reliability-analysis"/("adjust-"+name+".npz")
    with np.load(path, allow_pickle=False) as f:
        assert str(f["spec"]) == initial(root)
        for k in ("scene","call","task"):
            np.testing.assert_array_equal(x[k], f[k])
        alpha = {k:f[k] for k in REFERENCE}
    return x, alpha, sha(path)


def episodes(x, held):
    windows = {}
    for t in np.unique(x["task"]):
        for s in np.unique(x["scene"]):
            rows = np.flatnonzero((x["scene"] == s) & (x["task"] == t))
            calls = x["call"][rows]
            if held:
                np.testing.assert_array_equal(calls, [3]*4+[4]*4)
                # One actual preceding action provides the entire observation.
                first, later = rows[:1], rows[4:]
            else:
                np.testing.assert_array_equal(calls, np.arange(len(rows)))
                first, later = rows[:3], rows[3:]
            if not len(later):
                raise ValueError("No target proposal")
            windows[t,s] = first, later
    for (t,s),(first,later) in windows.items():
        donors = [a for (task,scene),(a,_) in windows.items() if t==task and s!=scene]
        n = len(first)+len(later)
        ref = np.arange(n, n+len(donors)*len(first)).reshape(len(donors),len(first))
        yield later, np.concatenate([first,later,*donors]), np.arange(len(first)), ref, n


def scores(z, values):
    pixels = metric(z,values)
    discrete = metric(z,(values>.5).astype(float))
    return dict(mse=pixels.mean((0,2,3)), exterior=pixels[:,:,:,0].mean((0,2)),
                wrist=pixels[:,:,:,1].mean((0,2)), switch=discrete.mean((0,2,3)),
                strength=values.mean((0,2,3)))


def evaluate(d, alpha, strength, held):
    predictions = {}
    index = []
    for later, indices, initial_rows, donor, n in episodes(d, held):
        index.extend(later)
        data = {k:d[k][indices] for k in ("movement","loss","persistence")}
        actual = {k:d[k][later] for k in data}
        for base in REFERENCE:
            values = memory(data, alpha[base][indices], initial_rows, donor, strength, n, held)
            for label, factors in values.items():
                meas = scores(actual,factors)
                predictions.setdefault(base+"_"+label,[]).append(np.column_stack(tuple(meas.values())))
    ref = np.asarray(index)
    arr = {key:np.concatenate(vals) for key,vals in predictions.items()}
    for base in REFERENCE:
        for a,b in COMPARISONS:
            arr[base+"_"+a+"-"+b] = arr[base+"_"+a]-arr[base+"_"+b]
    groups, w = group_matrix(d["task"][ref],d["scene"][ref],d["task" if held else "scene"][ref])
    result = {k:dict(zip(MEASURES,v.T,strict=True)) for k,v in arr.items()}
    return groups, ref, summarize(result,w,True)


def run(root, mode):
    protocol = plan(root)
    print("Protocol",protocol,flush=True)
    if mode == "plan":
        return
    out = root/"reliability-analysis"
    s = source(root)
    train = part(s,"train")
    prior = (train["movement"]*weights(train)[:,None,None]).sum(0)
    cpu = alternatives(root,True) if mode=="held" else None
    for name in (("held",) if mode=="held" else ("pilot","eval")):
        d, alpha, parent = load_case(root,name,s,cpu)
        stats = {}
        for k in SHRINK:
            groups, rows, stats[str(int(k))] = evaluate(d, alpha, k*prior, name=="held")
        info = dict(spec=protocol, source=parent, queries=len(rows), groups=groups.tolist(),
                    stats=stats, average_energy=prior.tolist())
        (out/("memory-"+name+".json")).write_text(json.dumps(info, indent=1, allow_nan=False)+"\n")
        print(name,len(rows),np.round([stats["4"]["combined_"+h]["mse"][0] for h in HISTORY],4))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("mode", choices=("plan","h100","held"))
    a = ap.parse_args()
    run(a.root,a.mode)
