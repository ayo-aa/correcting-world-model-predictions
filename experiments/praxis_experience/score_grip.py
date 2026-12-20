"""Score sealed grip choices using audited simulator continuations.

Aggregate sensor noise before resampling. Keep both surfaces, all six actions
and all policies on a layout together. Draw practice layouts independently
of query layouts, stratified by task in both samples.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from collect_response import SETTINGS_SHA, sha
from contact_panel import LABELS
from critic_data import windows, labels
from critic_features import measured_hash
from critic_goals import goals
from grip_ceiling import load as development
from paired_layouts import Paired
from predict_grip import decide, input_files, SOURCES, DRAWS, NOISE_MM
from fit_grip import write_json

FIELDS = ("success", "retained", "continuous", "late")
PRIMARY = "supervised"


def read(path):
    return json.loads(Path(path).read_text())


def frozen(root, runs, folder, role):
    meta = read(folder/"complete.json")
    assert role == meta["role"] and meta["probe"] == SOURCES[role]
    assert meta["programs"] == input_files()
    assert (meta["draws"], meta["noise"]) == (DRAWS, NOISE_MM)
    assert meta["choices"] == sha(folder/"choices.npz")
    for name, check in meta["arrivals"].items():
        assert Path(name).name == name and check == sha(runs/name/"complete.json")
    records, x = windows(runs/f"contact-{role}-v1",[role])
    assert records == meta["records"]
    assert measured_hash(records, x, goals(root, records, x)) == meta["inputs"]
    with np.load(folder/"choices.npz",allow_pickle=False) as archive:
        a = {key: archive[key] for key in archive.files}
    assert len(records) == {"test":54, "fresh":108}[role]
    assert len(set(map(int, a["source_scene"]))) == 24
    assert not set(map(int, a["source_scene"])) & {r["scene"] for r in records}
    for key in ("geometry","learned","original"):
        assert a["p_"+key].shape == (24,2,DRAWS)
        np.testing.assert_array_equal(a["p_"+key],a["probe_prob"][np.arange(24),a["practice_"+key]])
    for method in meta["methods"]:
        score = a["score_"+method]
        assert score.shape == (len(x["mask"]),len(LABELS),2)
        if "per_seed_"+method in a:
            np.testing.assert_array_equal(score,a["per_seed_"+method].mean(0))
        np.testing.assert_array_equal(a["choice_"+method], decide(score, a["p_geometry"]))
    return meta, a


def nontrigger(root, runs, row):
    """Replay the original trace when no intervention was triggered."""
    from praxis_sim.config import SimConfig, from_dict
    from praxis_sim.env import SimEnv
    assert row["tick"] is None and row["index"] is None
    archive = runs / ("critic-scenes-v1" if row["role"]=="fresh" else "contact-scenes-v1")
    file = archive/row["source"]
    assert sha(file)==row["source_sha"] and sha(archive/"complete.json")==row["source_manifest_sha"]
    with np.load(file, allow_pickle=False) as z:
        m, commands, q, v = json.loads(str(z["metadata"])),z["physical"],z["qpos"],z["qvel"]
    assert (m["scene"],m["task"],m["role"]) == (row["scene"],row["task"],row["role"])
    config_path = root/"runs/option-b-capture-v2/settings.json"
    assert sha(config_path) == SETTINGS_SHA
    cfg = from_dict(SimConfig, read(config_path)["config"])
    cfg.task.name, cfg.scene.assets_dir = m["task"],os.environ["PRAXIS_SIM_CACHE"]
    spec = cfg.env_config()
    spec.render = False
    condition = []
    with SimEnv(spec) as sim:
        obs = sim.reset(m["scene"])
        for i in range(len(commands)+1):
            np.testing.assert_allclose(q[i],sim.data.qpos,rtol=0.,atol=1.e-8)
            np.testing.assert_allclose(v[i],sim.data.qvel,rtol=0.,atol=1.e-8)
            condition.append(bool(sim.task.condition(sim.data, obs.grip)))
            if i<len(commands):
                obs = sim.step(commands[i,:12],float(commands[i,12]))
        assert sim.summary()==m["summary"]
    hit = m["summary"]["success_tick"]
    ok = hit is not None and hit+15 < len(condition)
    return (hit is not None, ok and condition[hit+15],
            ok and all(condition[hit:hit+16]),hit is not None and not ok)


def old_cases(runs, records):
    cases, proof = development(runs)
    found = {r.scene:r for r in cases}
    assert len(cases) == len(found) == len(records)
    assert proof["audited_branches"] == proof["local_branches_checked"]
    result = []
    for row in records:
        c = found[row["scene"]]
        assert (row["task"],row["tick"]) == (c.task,c.tick)
        if c.tick is None:
            continue
        success, retained, late = c.replan.T>0, c.retained.T==1, c.retained.T==-1
        continuous = np.zeros_like(retained)
        for action, level in np.argwhere(retained):
            name = f"{c.scene}-{level+1}-{action}.npz"
            files = list(runs.glob("grip-replan-[01]-v1/"+name))
            assert len(files)==1
            with np.load(files[0], allow_pickle=False) as z:
                hit = c.tick + int(c.replan[level,action])
                path = z["conditions"][hit:hit+16]
                assert len(path)==16 and path[-1]
                continuous[action,level] = path.all()
        result.append(np.stack([success,retained,continuous,late]))
    return np.stack(result,1), proof


def measured(root, runs, records, role, shards):
    active = np.array([r["index"] is not None for r in records])
    assert [r["index"] for r in records if r["index"] is not None]==list(range(int(active.sum())))
    if role=="test":
        values, proof = old_cases(runs, records)
    else:
        assert role=="fresh"
        y = labels(runs, "fresh", records, n=shards)
        values = np.stack([y["success"],y["retained"]==1,y["continuous_retention"]==1,y["late_success"]])
        proof = {f"critic-fresh-{i}{s}-v1":sha(runs/f"critic-fresh-{i}{s}-v1"/"complete.json")
                 for i in range(shards) for s in ("","-audit")}
    out = np.zeros((len(FIELDS),len(records),len(LABELS),2),dtype=bool)
    assert values.shape==out[:,active].shape
    out[:,active] = values
    for i in np.flatnonzero(~active):
        out[:,i] = np.asarray(nontrigger(root,runs,records[i]))[:,None,None]
    y,ret,always,late = out
    assert (always<=ret).all() and (ret<=y).all() and (late<=y).all() and not (ret & late).any()
    return out, active, proof


def expand(choices, active):
    if choices.ndim!=4 or choices.shape[1:3]!=(active.sum(),2):
        raise ValueError("Wrong number of eligible decisions")
    if choices.dtype.kind not in "iu" or not np.all((choices>=0)&(choices<len(LABELS))):
        raise ValueError("Invalid action number")
    s,_,_,d = choices.shape
    c = np.zeros((s,len(active),2,d),np.int8)
    c[:,active] = choices
    return c


def pick(y, c):
    assert y.shape == (c.shape[1],len(LABELS),2)
    return y[np.arange(len(y))[None,:,None,None],c,np.arange(2)[None,None,:,None]]


def matrix(y):
    """Average both paired conditions and repeated sensor draws in each cell."""
    return np.mean(y,axis=(2,3),dtype=np.float64)


def count(y):
    return float(np.sum(np.mean(y,axis=(0,3),dtype=np.float64)))


def compare(y, a, b, paired):
    """Expected matched changes across the two conditions per assigned scene."""
    assert a.shape==b.shape
    x,z = pick(y,a),pick(y,b)
    report = paired.report(matrix(x)-matrix(z))
    report.update(rescues=count(x&~z), losses=count(z&~x), different=count(a!=b))
    assert abs(report["rescues"]-report["losses"]-report["mean"]*2*len(y)) < 1.e-8
    return report


def attainable(y):
    shared = y.sum(2).max(1)
    informed = y.any(1).sum(1)
    gap = informed-shared
    assert (gap>=0).all() and (gap<=1).all()
    return dict(original=int(y[:,0].sum()),best_fixed=int(y.sum((0,2)).max()),
                shared=int(shared.sum()), informed=int(informed.sum()),
                disjoint=int(gap.sum()),unattainable=int(y.shape[0]*2-informed.sum()),
                surface_sensitive=int((y[:,:,0]!=y[:,:,1]).any(1).sum()))


def summarize(values, actions, original, paired):
    report = {key:count(pick(y,actions)) for key,y in zip(FIELDS,values,strict=True)}
    report["verified_failure_after_hit"] = report["success"]-report["retained"]-report["late"]
    report["actions"] = {key:count(actions==i) for i,key in enumerate(LABELS)}
    y = values[0]
    report["by_surface"] = np.mean(pick(y,actions),axis=(0,3)).sum(0).tolist()
    report["vs_original"] = compare(y,actions,original,paired)
    report["retained_vs_original"] = compare(values[1],actions,original,paired)
    return report


def sensitivity(a, score, y, active, paired, proposed):
    p = a["p_geometry"]
    source = {"equal": np.full_like(p,.5), "swap":p[:,::-1],
              "perfect":np.broadcast_to(np.array([0.,1.])[None,:,None],p.shape),
              "learned":a["p_learned"], "original":a["p_original"]}
    actual = matrix(pick(y,proposed))
    report, choices = {},{}
    for k,q in source.items():
        alternate = expand(decide(score,q),active)
        choices[k] = alternate
        report[k] = dict(success=count(pick(y,alternate)),
                         matched_minus_alternative=compare(y, proposed, alternate, paired))
    # A fair coin selects either surface's observation on each trial.
    swapped = matrix(pick(y,choices["swap"]))
    mixed = .5*(actual+swapped)
    report["independent"] = dict(success=paired.mean(mixed)*2*len(y),
                                  matched_minus_alternative=paired.report(actual-mixed))
    return report


def metrics(values, active, meta, a, repetitions=20000):
    sources = a["source_scene"]
    tasks = np.array([row["task"] for row in meta["records"]])
    paired = Paired(sources//100,tasks,repetitions=repetitions)
    _,sizes = np.unique(tasks,return_counts=True)
    assert np.ptp(sizes)==0 and np.ptp(np.unique(sources//100,return_counts=True)[1])==0
    y = values[0]
    policies = {key:expand(a["choice_"+key],active) for key in meta["methods"]}
    original = policies["original"]
    assert not original.any()
    report = {}
    for key,c in policies.items():
        obj = report[key] = summarize(values,c,original,paired)
        if "per_seed_"+key in a:
            seed_actions = [expand(decide(s,a["p_geometry"]),active) for s in a["per_seed_"+key]]
            obj["per_seed"] = [count(pick(y,policy)) for policy in seed_actions]
            obj["seed_disagreement"] = count((seed_actions[0]!=seed_actions[1]) | (seed_actions[1]!=seed_actions[2]))
        if key in ("condition", "logistic", "supervised", "adversarial", "supervised_disc",
                   "adversarial_disc","supervised_rule","adversarial_rule","untrained"):
            obj["memory"] = sensitivity(a,a["score_"+key],y,active,paired,c)
    contrasts = [(PRIMARY,ctrl) for ctrl in ("original","direct","condition","untrained","validation",
                                            "later","geometry","logistic","trigger","supervised_trained")]
    contrasts += [("adversarial",PRIMARY),("adversarial_disc","adversarial"),
                  ("supervised_disc",PRIMARY), ("adversarial_disc","supervised_disc")]
    effects = {first+"_minus_"+other:compare(y,policies[first],policies[other],paired)
               for first,other in contrasts}
    best = attainable(y)
    # Retrospective diagnostic with exact physical terminal labels for each grip.
    c = expand(decide(y[active].astype(float),a["p_geometry"]),active)
    best["outcomes_known_but_surface_estimated"] = count(pick(y,c))
    best["by_task"] = {str(key):attainable(y[tasks==key]) for key in np.unique(tasks)}
    profile = {}
    for key in ("geometry","learned","original"):
        p = a["p_"+key]
        correct = np.where(p==.5, .5, (p>.5)==np.arange(2)[None,:,None])
        profile[key] = dict(correct=float(correct.mean()),by_surface=correct.mean((0,2)).tolist(),
                            chosen=np.bincount(a["practice_"+key],minlength=len(LABELS)).tolist())
    return dict(assigned=len(active),eligible=int(active.sum()), source_count=len(sources),
                practice_valid=int(a["valid_probe"].sum()),practice=profile,
                practice_differences=int((a["practice_geometry"]!=a["practice_learned"]).sum()),
                method=report,effects=effects,attainable=best,
                repeats=repetitions,primary=PRIMARY, fixed=LABELS[meta["fixed"]],
                validation_steps=meta["validation_steps"],continuation=meta["continuation"])


def run(root,runs,folder,output,role,shards):
    if output.exists():
        raise FileExistsError(output)
    meta,a = frozen(root,runs,folder,role)
    values,active,provenance = measured(root,runs,meta["records"],role,shards)
    result = metrics(values,active,meta,a)
    result.update(source=provenance,choices=meta["choices"],role=role,
                  seal=sha(folder/"complete.json"),analysis={k:sha(Path(__file__).with_name(k))
                  for k in ("score_grip.py","paired_layouts.py","critic_data.py","grip_ceiling.py")})
    write_json(output,result)
    print("Eligible",int(active.sum()),"of",len(active),"assigned")
    for key in ("original","validation","later","logistic","direct",PRIMARY,"adversarial","adversarial_disc"):
        x = result["method"][key]
        eff = x["vs_original"]
        print(key, *(round(x[k],3) for k in FIELDS), "delta (pp)",round(100*eff["mean"],3),
              np.round(np.asarray(eff["interval"])*100,3))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("root","runs","folder","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--role",choices=list(SOURCES),required=True)
    parser.add_argument("--shards",type=int,default=6)
    run(**vars(parser.parse_args()))
