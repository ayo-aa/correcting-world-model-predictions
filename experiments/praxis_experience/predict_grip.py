"""Freeze actions on a transfer split using its histories and separate practice only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import torch

from collect_response import sha
from contact_panel import LABELS
from contact_probe import models, observations, policies
from contact_results import read, batch
from critic_features import build, forward, measured_hash, VARIANTS
from critic_goals import goals
from critic_data import windows, labels
from fit_contact import TRAIN_SEEDS
from fit_grip import load_critic, taped, partition, versions, write_json
from grip_logistic import predict
from score_adversarial import load_pair

SOURCES = {"test":"practice","fresh":"calibrate"}
NOISE_MM, DRAWS = 1.,16


def input_files():
    names = ("predict_grip.py","grip_logistic.py","contact_results.py",
             "contact_probe.py","fit_grip.py","GRIP_TRANSFER.md","critic_features.py")
    return {name:sha(Path(__file__).with_name(name)) for name in names}


@torch.no_grad()
def practice(folder, fitted):
    data = batch(read(folder))
    probe = models(fitted)
    scenes, idx, weights = policies(data, probe)
    assert len(scenes) == 24
    q = observations(data, idx, probe, noise=NOISE_MM, draws=DRAWS)
    assert q.shape == (24,len(LABELS),2,DRAWS)
    result = dict(source_scene=scenes, valid_probe=idx>=0, probe_prob=q)
    for name in ("geometry","learned","original"):
        w = weights[name]
        np.testing.assert_array_equal(w.sum(1),1.)
        assert ((w==0.)|(w==1.)).all()
        result["practice_"+name] = w.argmax(1)
        result["p_"+name] = q[np.arange(len(w)),w.argmax(1)]
    return result


def check_fit(folder, runs, forecasters, recs, state, g):
    meta = json.loads((folder/"complete.json").read_text())
    settings = json.loads((folder/"settings.json").read_text())
    assert sha(folder/"settings.json") == meta["settings"]
    assert sha(folder/"selection.npz") == meta["selection"]
    assert settings["programs"] == versions()
    assert settings["forecasts"] == sha(forecasters/"complete.json")
    assert settings["inputs"] == measured_hash(recs,state,g)
    assert settings["seeds"] == list(TRAIN_SEEDS) and settings["variants"] == list(VARIANTS)
    assert tuple(settings["action_names"]) == LABELS
    assert (settings["steps"],settings["interval"]) == (500,20)
    for name,digest in settings["panels"].items():
        assert sha(runs/name/"complete.json") == digest
    by = {(d["variant"], d["seed"]):d for d in meta["fits"]}
    assert len(by) == len(meta["fits"]) == len(TRAIN_SEEDS)*len(VARIANTS)
    return settings, by


def controls(y, selected, n):
    """Constant actions and the single constant chosen on the 16 tray layouts."""
    totals = y[selected].sum((0,2))
    chosen = int(totals.argmax())
    base = np.eye(len(LABELS))
    constant = {name:np.broadcast_to(row[None,:,None],(n,len(row),2)) for name,row in zip(LABELS,base)}
    constant["validation"] = constant[LABELS[chosen]]
    return constant, chosen


def decide(score, probability):
    """[N,A,2] scores and [S,2,B] observations give [S,N,2,B] decisions."""
    s = np.asarray(score, dtype=float)
    p = np.asarray(probability, dtype=float)
    assert s.ndim==p.ndim==3 and s.shape[-2:]==(6,2) and p.shape[1]==2
    assert np.isfinite(s).all() and (p>=0).all() and (p<=1).all()
    value = s[None,:,None,None,:,0] + (s[:,:,1]-s[:,:,0])[None,:,None,None,:]*p[:,None,:,:,None]
    return value.argmax(-1).astype(np.int8)


@torch.no_grad()
def run(root, runs, critic, forecasts, recognizer, output, role):
    torch.set_num_threads(2)
    source, target = (runs/f"contact-{tag}-v1" for tag in (SOURCES[role],role))
    practice_data = practice(source, recognizer)
    recs, x = windows(target,[role])
    assert len(recs) == {"fresh":108, "test":54}[role]
    train_recs, train_x = windows(runs/"contact-fit-v1",["fit","select"])
    assert len({r["scene"] for r in recs+train_recs} | set(map(int,practice_data["source_scene"]))) == (
        len(recs)+len(train_recs)+24)
    g = goals(root,recs,x)
    tr_goal = goals(root,train_recs,train_x)
    if (runs/"critic-geometry-v1.npz").exists():
        with np.load(runs/"critic-geometry-v1.npz", allow_pickle=False) as geom:
            # The owning simulation computes a sub-nanometre goal component
            # slightly differently on two platforms. Use its exact training array.
            cluster_goals = geom["goals"]
            assert str(geom["sha"]) == measured_hash(train_recs,train_x,cluster_goals)
        np.testing.assert_allclose(cluster_goals,tr_goal,atol=1.e-12,rtol=0.)
        expected = json.loads((critic/"settings.json").read_text())["inputs"]
        if measured_hash(train_recs,train_x,cluster_goals) == expected:
            tr_goal = cluster_goals
    spec, by = check_fit(critic,runs,forecasts,train_recs,train_x,tr_goal)
    ordered, _, val = partition(train_recs)
    if spec["continuation"]=="tape":
        y = taped(runs,train_recs)
    else:
        assert spec["continuation"]=="live"
        y = labels(runs,"fit",train_recs)["success"]
    assert np.array_equal(y[val].sum((0,2)),spec["select"]["fixed"])
    n = len(x["mask"])
    output.mkdir(exist_ok=False)
    scores, fixed = controls(y,val,n)
    assert fixed == spec["validation_fixed"]
    sample_scores, initialization = {}, {}
    for i,seed in enumerate(TRAIN_SEEDS):
        pair = {a:load_pair(forecasts,a,seed) for a in ("supervised","adversarial")}
        data, rules = build(x,g,pair,seed)
        if i == 0:
            tr_data = build(train_x,tr_goal,pair,seed)[0]["direct"]
            scores["logistic"], diagnostic = predict(tr_data,y,ordered,data["direct"])
        for name,r in rules.items():
            sample_scores.setdefault(name,[]).append(r.numpy())
        for name in VARIANTS:
            info = by[name,seed]
            initialization.setdefault(name,[]).append(info["best"]["step"])
            for alt in (False,True):
                net = load_critic(critic, info, trained_only=alt)
                key = name + ("_trained" if alt else "")
                pred = forward(net,data[name]).sigmoid().numpy()
                sample_scores.setdefault(key,[]).append(pred)
    outputs = dict(**practice_data)
    for name, samples in sample_scores.items():
        assert name not in scores
        array = np.stack(samples,axis=0).astype(np.float64)
        assert array.shape == (3,n,len(LABELS),2)
        scores[name] = array.mean(0)
        outputs["per_seed_"+name] = array
    for name, score in scores.items():
        assert score.shape == (n,len(LABELS),2) and np.isfinite(score).all()
        outputs["score_"+name] = score
        outputs["choice_"+name] = decide(score,practice_data["p_geometry"])
    np.savez_compressed(output/"choices.npz",**outputs)
    result = dict(programs=input_files(), role=role, continuation=spec["continuation"], records=recs,
                  inputs=measured_hash(recs,x,g), choices=sha(output/"choices.npz"),
                  arrivals={p.name:sha(p/"complete.json") for p in (source,target,critic,forecasts,recognizer)},
                  fixed=fixed,validation_steps=initialization,logistic=diagnostic,
                  methods=list(scores),draws=DRAWS,noise=NOISE_MM,probe=SOURCES[role])
    write_json(output/"complete.json",result)
    print("Frozen", role, spec["continuation"],len(scores),len(recs),n,result["choices"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","runs","critic","forecasts","recognizer","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--role",choices=list(SOURCES),required=True)
    run(**vars(parser.parse_args()))
