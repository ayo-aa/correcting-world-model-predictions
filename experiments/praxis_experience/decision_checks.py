"""Explain the gains from calibrating the value of a proposed grip change.

Keep both proposed actions fixed. Match how many alternatives the learned
rule accepts within each state, object, radius and forecast fit. This
compares the selected directions at the same rate of intervention. Several
controls isolate the data, features and learning objective of the correction.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import numpy as np

import decision_trial as trial
import decision_memory as m
import stereo_score as stereo
import stereo_update as motion
from loop_plan import sha
from midpoint_score import probability
from midpoint_update import length
from goal_coordinates import average
from choice_switch import ARMS
from reliability_ranking import group_matrix, report

FEATURES = ("all","permutation","forecasts","grip","exact")


def plan(root):
    spec = dict(parent=trial.plan(root),code=sha(__file__),columns=FEATURES,
        frequency="Consider the directions where full and arm-only proposals differ. "
            "For each state, fit, color and radius, match the learned number of accepted "
            "changes with uniform random acceptance or prioritization by raw predicted gain. "
            "Distribute ties evenly. Evaluate all methods on all requests, including ties.",
        effects="Use the physical difference in expected distance between the two proposals. "
            "Decompose into helpful and harmful contributions. Preserve the sign and magnitude.",
        alternatives="Keep the proposal network and practice assignments frozen. Permute jointly "
            "the inputs used to group practice outcomes, restrict them to forecast displacements or "
            "grip requests, or replace training camera feedback with physical data for eligible colors. "
            "The last control diagnoses the quality of the feedback.",
        paired="In an extra comparison, train the position forecaster directly on both exposures. "
            "Keep the input coordinates, model parameters, targets and loss unchanged.",
        selection="Use a history model, all 47 options, first camera profile and both target families. "
            "Run the paired and single tests with all five exposure draws. This analysis follows "
            "the first source-task comparison.")
    path = root/"decisions"/"controls.json"
    body = json.dumps(spec,indent=1,sort_keys=True)+"\n"
    if not path.exists():
        path.write_text(body)
    if body!=path.read_text():
        raise ValueError("Changed decision controls")
    return sha(path)


def match(candidate, accept, gain):
    """Match the number of interventions across directions in each row."""
    if (candidate.ndim!=3 or accept.shape!=candidate.shape or gain.shape!=candidate.shape
        or not np.isfinite(gain).all() or np.any(accept & ~candidate)):
        raise ValueError("Require state, direction and color for each proposal")
    num = accept.sum(axis=1,keepdims=True)
    rand = candidate*num/np.maximum(candidate.sum(axis=1,keepdims=True),1)
    # Direction j competes only with the other directions on its own sphere.
    any_other = candidate[:,None,:,:]
    delta = gain[:,None,:,:]-gain[:,:,None,:]
    higher = (any_other & (delta>0)).sum(2)
    tied = (any_other & (delta==0.)).sum(2)
    rank = candidate*np.clip((num-higher)/np.maximum(tied,1),0.,1.)
    for z in (rand,rank):
        np.testing.assert_allclose(z.sum(1,keepdims=True),num,atol=1.e-8)
    return rand,rank


def rate_comparison(base, scores):
    b = probability(base)
    a = np.zeros_like(b)
    a[:,ARMS] = probability(base[:,ARMS])
    candidate = np.any(a!=b, axis=1)
    diff = a-b
    gain = (diff*base).sum(1)
    corrected = (diff*scores).sum(1)>1.e-10
    random,sorted_gain = match(candidate, corrected, gain)
    fixed = gain>trial.MARGIN+1.e-10
    return a,b,dict(corrected=corrected, chance=random, ranked=sorted_gain, fixed=fixed,
                    candidate=candidate, disagree=(corrected!=fixed), extra=corrected&~fixed,
                    omitted=fixed&~corrected)


def summarize(base, scores, truth, mask, other, both):
    a,b,flags = rate_comparison(base,scores)
    actual = (truth*(b-a)).sum(1)
    arm = (truth*a).sum(1)
    row = {"arms":average(arm,mask),"full":average(arm+actual,mask)}
    for method,flag in flags.items():
        contribution = actual*flag
        row[method] = average(arm+contribution,mask)
        row[method+"_rate"] = average(flag,mask)
        row[method+"_help"] = average(np.minimum(contribution,0.),mask)
        row[method+"_harm"] = average(np.maximum(contribution,0.),mask)
        row[method+"_serious"] = average((actual>5.)*flag,mask)
    for key,cost in other.items():
        flag = trial.competitive(cost,a,b)
        row[key] = average(arm+actual*flag,mask)
        row[key+"_rate"] = average(flag,mask)
    row["two"] = average((truth*probability(both)).sum(1),mask)
    row["two_arms"] = average((truth[:,ARMS]*probability(both[:,ARMS])).sum(1),mask)
    moved = np.max(np.abs(truth-truth[:,:1]),axis=1)>1.e-7
    row["possible_rate"] = average(moved,mask)
    row["harmless_rate"] = average(flags["corrected"]&(np.abs(actual)<1.e-7),mask)
    row["improved_rate"] = average(flags["corrected"]&(actual < -1.e-7),mask)
    row["damaged_rate"] = average(flags["corrected"]&(actual > 1.e-7),mask)
    for key in ("chance","ranked"):
        np.testing.assert_allclose(row["corrected_rate"],row[key+"_rate"],atol=1.e-9)
    np.testing.assert_allclose(row["corrected"]-row["fixed"],row["extra"]-row["omitted"],atol=1.e-9)
    return row


def doubled(practice, draw, g, view):
    d,h,z,record,first,w = practice
    seed = m.SEEDS[draw]
    choice = m.exposure(d,seed,"random")
    original = np.zeros_like(choice)
    rows = np.tile(np.arange(len(choice)),2)
    act = np.concatenate([choice,original])
    a = {k:v[rows,act][:,None] for k,v in h.items()}
    label = m.selected(record,choice)
    y,valid = (np.concatenate([label[k],first[k]]) for k in ("change","valid"))
    idx = np.arange(len(choice))
    np.testing.assert_array_equal(record["valid"][idx,choice],label["valid"])
    net = motion.learn(a,motion.base.augment(a,z["history"][rows]),y,valid,w[rows],seed,m.TREES)
    return motion.predict(net,g,motion.base.augment(g,view))


def physical(root,practice,draw,t):
    d,h,_,record,first,_ = practice
    choice = m.exposure(d,m.SEEDS[draw],"random")
    label = m.selected(record,choice)
    eligible = label["valid"] & h["valid"][np.arange(len(choice)),choice]
    actual = [stereo.exact(root,d,choice,label)["change"]]
    if t.paired:
        eligible &= first["valid"]
        actual.append(stereo.exact(root,d,np.zeros_like(choice),first)["change"])
    reading = np.stack(actual,axis=2)[eligible]
    if reading.shape != t.reading.shape:
        raise ValueError("Inconsistent physical control")
    return replace(t,reading=reading)


class Filter:
    def __init__(self,t,selector):
        self.selector = selector
        self.model = m.fit(replace(t,features=selector(t.features)))

    def apply(self,x,values):
        return self.model.apply(self.selector(x),values)


def predictors(root,practice,draw,pair,g,v,pred,goals):
    t = m.training(root,practice,draw,"history",pair)
    f = m.estimate(t,m.fit(t),g,v,pred,goals)
    start = g["features"].shape[-1] + v.shape[-1]
    # Context ends its common block with the forecast, size and distance
    # to the grasp baseline. The paired block starts with the reference.
    def forecast(x):
        a = x[:,start:start+3]
        if pair:
            b = x[:,start+5:start+8]
            return np.column_stack((a,b,length(a),length(b),a-b,length(a-b)))
        return np.column_stack((a,length(a)))
    def grip(x):
        # Layout of midpoint_update.geometry is checked against feature values below.
        a = x[:,2*8+2+8+12:2*8+2+8+12+6]
        if pair:
            b = x[:,start+8:start+14]
            return np.column_stack([a,b,a-b])
        return a
    base = m.context(g,v,pred,pair).reshape(-1,t.features.shape[1])
    np.testing.assert_array_equal(forecast(base)[:,:3],pred.reshape(-1,3))
    commands = np.broadcast_to(g["sequence"][:,:,None],(*pred.shape[:3],6))
    np.testing.assert_array_equal(grip(base)[:,:6],commands.reshape(-1,6))
    if pair:
        np.testing.assert_array_equal(grip(base)[:,6:12],np.broadcast_to(commands[:,:1],commands.shape).reshape(-1,6))
    rng = np.random.default_rng(t.seed+101)
    shuffled = replace(t,features=t.features[rng.permutation(len(t.features))])
    exact = physical(root,practice,draw,t)
    outputs = {}
    for name,inputs,selector in (("forecasts",t,forecast),("grip",t,grip),
                                 ("permutation",shuffled,None),("exact",exact,None)):
        model = m.fit(inputs) if selector is None else Filter(inputs,selector)
        out = m.estimate(inputs,model,g,v,pred,goals)
        outputs[name] = {k:z for k,z in out.items() if k.endswith("_corrected")}
    return f,outputs

def summarize_draw(root,practice,i,paired,g,v,pred,goals,slices,truth,mask):
    f,others = predictors(root,practice,i,paired,g,v,pred,goals)
    both = doubled(practice,i,g,v)
    rows = {}
    for mode in ("absolute","relative") if paired else ("absolute",):
        def costs(y):
            if mode=="relative":
                y = y-y[:,:1]
            return length(y[:,:,None]-goals[None,None,:,None])
        y = costs(truth)
        p = costs(both)
        base = f[mode+"_base"]
        label = mode+"_corrected"
        for tag,s in slices.items():
            other = {n:z[label][:,:,s] for n,z in others.items()}
            rows[mode+"_"+tag] = summarize(base[:,:,s],f[label][:,:,s],y[:,:,s],mask,other,p[:,:,s])
        for group,radii in zip(trial.CATEGORIES,(trial.DISTANCES,trial.NEW_RADII),strict=True):
            sub = [rows[mode+"_"+str(z)] for z in radii]
            rows[mode+"_"+group] = {k:np.mean([r[k] for r in sub],0) for k in sub[0]}
    return rows


def run(root,phase,pair,test):
    design = "" if test else plan(root)
    d,g,v,forecast,ref,truth,mask = trial.study_inputs(root,phase,0)
    _,w = group_matrix(d["task"],d["scene"],d["task"] if phase=="held" else d["scene"])
    source = m.past(root)
    goals,slices = trial.targets()
    tag = "pair" if pair else "one"
    records = []
    for i in range(1 if test else len(m.SEEDS)):
        rows = summarize_draw(root,source,i,pair,g,v["history"],forecast(i,"history"),goals,slices,truth,mask)
        keys,fields,values = trial.matrix(rows)
        records.append(values)
        print("Controls",phase,tag,i,values.shape,flush=True)
    if test:
        return
    previous,_,_ = trial.results(root,phase,0,pair,"history","all")
    for key,piece in zip(keys,np.mean(records,0),strict=True):
        r = dict(zip(fields,piece,strict=True))
        for k in ("corrected","full","arms","fixed","corrected_rate","fixed_rate"):
            np.testing.assert_allclose(r[k],previous[key][k],atol=1.e-8)
        if key.endswith("_axes") or key.endswith("_diagonal"):
            names = ("corrected","chance","ranked","permutation","forecasts","grip","exact","two")
            z = np.column_stack([r[k] for k in names])
            groups = np.einsum("in,nm->im",w,z)
            print(key,np.round(groups.mean(0),4), "matched",
                  np.round(report(groups[:,:1]-groups[:,1:3],True),4),flush=True)
    path = root/"decisions"/f"controls-{phase}-{tag}.npz"
    with path.with_suffix(".partial").open("xb") as f:
        np.savez_compressed(f,**d,keys=keys,fields=fields,values=np.stack(records),input=ref,design=design)
    path.with_suffix(".partial").replace(path)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("phase",choices=("pilot","eval","held"))
    p.add_argument("--one",action="store_true")
    p.add_argument("--quick",action="store_true")
    a = p.parse_args()
    if a.quick and a.phase!="pilot":
        p.error("Use development examples only for the shortened test")
    run(a.root,a.phase,not a.one,a.quick)
