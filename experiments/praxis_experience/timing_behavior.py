"""Measure the effect of reusing timing information on grasp outcomes."""
from pathlib import Path
import argparse
import json

import numpy as np

from collect_response import sha
from paired_layouts import Paired

FOCUS = ("direct_first","sparse_first","direct_informative","direct_pregrasp",
         "recurrent_first","recurrent_learned","recurrent_informative",
         "readout_first","readout_informative","readout_learned","cleared_first")


def read(path):
    return json.loads(path.read_text())


def bank(runs, path):
    info = read(path/"complete.json")
    for name,digest in info["sources"].items():
        assert sha(runs/name/"complete.json") == digest
    for name,digest in info["code"].items():
        assert sha(Path(__file__).with_name(name)) == digest
    assert sha(path/"choices.npz") == info["generated"]
    with np.load(path/"choices.npz", allow_pickle=False) as z:
        layouts = z["layout"]
        assert layouts.tolist() == [base+i for base in (43000,43100) for i in range(12)]
        policies = {k.removeprefix("policy_"):z[k] for k in z if k.startswith("policy_")}
    for p in policies.values():
        assert p.shape==(24,5,5) and p.min() >= 0.
        np.testing.assert_allclose(p.sum(2),1.)
    return layouts, policies


def tapes(runs, role, level):
    file = runs/f"lag-{role}-{level}-v1"/"complete.json"
    info = read(file)
    assert info["code"] == sha(Path(__file__).with_name("timing_replay.py"))
    assert info["source"] == sha(runs/"contact-scenes-v1"/"complete.json")
    assert info["panel"] == sha(runs/f"contact-{role}-v1"/"complete.json")
    assert info["delays"] == info["corrections"] == list(range(5))
    assert info["friction"] == {"base":1., "low":.35, "high":1.60}[level]
    for f, digest in info["programs"].items():
        assert digest == sha(Path(__file__).with_name(f))
    rows = sorted(info["rows"], key=lambda r:r["scene"])
    assert len({r["scene"] for r in rows}) == len(rows) == {"fit":136,"test":54}[role]
    assert all(r["eligible"] and not r["missing_windows"] for r in rows)
    assert all((r["role"]=="test") == (role=="test") for r in rows)
    y = np.asarray([r["success"] for r in rows], dtype=float)
    h = np.asarray([r["hits"] for r in rows])
    np.testing.assert_array_equal(y,h>0)
    assert all(r["nominal_verified"] for r in rows) if level=="base" else True
    return rows, y, sha(file)


def choose_fixed(train, rows):
    selected = np.array([r["role"]=="select" for r in rows])
    assert selected.sum() == 16 and train.shape[0] == len(rows)
    return int(train[selected].sum((0,1)).argmax())


def potential(y):
    n = len(y)
    return dict(cases=int(np.prod(y.shape[:2])), eligible=n, fixed=y.sum((0,1)).astype(int).tolist(),
                common=int(y.sum(1).max(1).sum()), full=int(y.max(2).sum()),
                opportunity=int((y.min(2)!=y.max(2)).sum()), cells=y.sum(0).astype(int).tolist())


def summary(y, train, va, delays, policies, statistic):
    """Compute paired gains using a fixed action selected only on validation."""
    delays = np.asarray(delays)
    n, k, a = y.shape
    assert a == 5 and delays.shape == (k,)
    selected = choose_fixed(train,va)
    peak = int(y.sum((0,1)).argmax())
    controls = {"native":0,"validation":selected,"best_fixed":peak}
    values = dict(bounds=potential(y), comparators=controls)
    chosen = {}
    # Keep the probability of every action conditional on the practice layout.
    for name, p in policies.items():
        prob = p[:,delays]
        score = np.einsum("sda,tda->std", prob, y)
        chosen[name] = score.mean(2)
    for key in ("exact_"+name for name in FOCUS):
        adjustment = policies[key][:,delays]
        record = dict(expected=float(chosen[key].mean()*n*k),
                      expected_by_cell=(adjustment.mean(0)*y.sum(0)).sum(1).tolist())
        for tag, fixed in controls.items():
            ref = y[:,:,fixed]
            diff = chosen[key] - ref.mean(1)
            wins = (y*(1.-ref[:,:,None])*adjustment.mean(0)).sum()
            losses = ((1.-y)*ref[:,:,None]*adjustment.mean(0)).sum()
            np.testing.assert_allclose(wins-losses, diff.mean()*n*k, atol=1.e-8)
            record[tag] = dict(gains=float(wins),losses=float(losses),**statistic.report(diff))
        opposite = policies[key][:,4-delays]
        swapped = np.einsum("sda,tda->st",opposite,y)/k
        record["swapped"] = statistic.report(chosen[key]-swapped)
        record["noise_expected"] = float(chosen[key.replace("exact_","noise_")].mean()*n*k)
        values[key] = record
    acquisition = {}
    for kind in ("direct","sparse","recurrent","readout"):
        for one in ("learned","informative"):
            for two in ("uniform","pregrasp","first","informative"):
                if one == two:
                    continue
                x,z = (chosen[f"exact_{kind}_{option}"] for option in (one,two))
                acquisition[f"{kind}_{one}_{two}"] = statistic.report(x-z)
    values["acquisition"] = acquisition
    return values


def run(runs, choices, dest):
    sources, policies = bank(runs, choices)
    all_y, all_x, hashes = {},{},{}
    bases = {}
    for level in ("base","low","high"):
        for kind, store in (("fit",all_x),("test",all_y)):
            rows, out, digest = tapes(runs,kind,level)
            store[level] = out
            hashes[kind+"_"+level] = digest
            if kind in bases:
                for r, old in zip(rows, bases[kind], strict=True):
                    assert all(r[k] == old[k] for k in ("source","scene","first","task","panel","remaining"))
            else:
                bases[kind] = rows
    tasks = np.array([r["task"] for r in bases["test"]])
    assert len(np.unique(tasks)) == 9
    table = Paired(sources//100, tasks)
    assert set(sources).isdisjoint(r["scene"] for rs in bases.values() for r in rs)
    cells = {"ordinary":[("base",d) for d in range(5)],"held":[("low",4),("high",2)],
             "seen":[("low",2),("high",4)],"cross":[(s,d) for s in ("low","high") for d in (2,4)],
             "interpolate":[("base",1),("base",3)],
             "all":[(s,d) for s in ("low","base","high") for d in range(5)]}
    report = dict(choices=sha(choices/"complete.json"), panels=hashes, cells=cells,
                  code={k:sha(Path(__file__).with_name(k)) for k in ("timing_behavior.py","paired_layouts.py")})
    for name, indices in cells.items():
        def combine(data):
            return np.stack([data[key][:,lag] for key,lag in indices],1)
        results = summary(combine(all_y),combine(all_x),bases["fit"],[d for _,d in indices],policies,table)
        report[name] = results
        print(name,results["bounds"]["fixed"],results["comparators"],"ceilings",
              results["bounds"]["common"],results["bounds"]["full"],flush=True)
        for method in ("direct_first","recurrent_first","recurrent_learned","readout_first"):
            z = results["exact_"+method]
            r = z["validation"]
            print(name,method,round(z["expected"],2),np.round(100*np.array([r["mean"],*r["interval"]]),2))
    with dest.open("x") as file:
        json.dump(report, file, allow_nan=False,indent=2)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("runs","choices","dest"):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
