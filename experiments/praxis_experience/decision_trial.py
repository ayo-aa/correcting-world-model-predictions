"""Test whether learning a change in goal error improves action selection.

Estimate costs from practice and sensor history. The selector may either
accept or decline a proposed grip change. A second selector may reorder
every candidate. Reserve physical trajectories for the scoring routine.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

import decision_memory as m
from choice_switch import ARMS
from goal_coordinates import average
from goal_offsets import join
from loop_plan import sha
from margin_choice import design, DISTANCES
from midpoint_score import probability
from reliability_ranking import group_matrix, report

METHODS = ("corrected", "point", "empirical")
NEW_RADII = (9, 21)
MARGIN = 2.
CATEGORIES = ("axes", "diagonal")
VIEWS = ("history", "current", "visual", "surprise")


def plan(root):
    out = root/"decisions"
    out.mkdir(exist_ok=True)
    cfg = dict(practice=m.bank.plan(root), parent=design(root), code=sha(__file__),
        module=sha(m.__file__), axes=DISTANCES, diagonal=NEW_RADII, views=VIEWS,
        methods=METHODS, seeds=m.SEEDS, trees=m.TREES, min_leaf=m.LEAF,
        fraction=m.FEATURES, margin_mm=MARGIN,
        training="Use a forecast made without any labels from the same layout. Learn from a single "
                 "random command per starting state. The paired learner also receives the original "
                 "command's camera measurement at the same horizon. No goals enter the partition.",
        goal="The absolute target is a displacement from the current position. The relative target "
             "gives the desired change from the endpoint of the original command. No selector "
             "receives the physical endpoint. Add eight diagonal directions at unfamiliar distances.",
        methods_description="Use the same forest weights to estimate 1. a residual in the change of "
             "goal cost, 2. a mean correction to the forecast displacements and 3. the empirical "
             "change in cost in practice. Test with just the assigned observation for absolute goals.",
        main="Decide whether to accept the full menu's proposal over the arm-only proposal using "
             "the sign of the corrected predicted improvement. Compare with the base full menu, "
             "arm-only search, 2 mm threshold, and the corrected point estimate. Use the model "
             "with observed history. Average 5, 15, 30 mm and all six signed axes. Evaluate absolute "
             "and relative goals separately. Report both changes and realized distance in mm.",
        supplementary="Test unrestricted reranking, single vs paired exposure, diagonal goals, "
             "separate radii and information from the original imagined video. Rate of accepting "
             "a change counts strict predicted improvements. Restrict menu to the 25 larger actions "
             "as a control for transfer to command sizes outside training.",
        score="Use all named red, green and blue bodies in the task. Average independently across "
              "colors, directions, radii, forecast fits, states within layout, layouts and tasks. "
              "Bootstrap matched layout indices on the source tasks and tasks on the held set. "
              "Results on source tasks support exploratory analyses.")
    path = out/"design.json"
    body = json.dumps(cfg,sort_keys=True,indent=1)+"\n"
    if not path.exists():
        path.write_text(body)
    if body != path.read_text():
        raise ValueError("Changed decision design")
    return sha(path)


def targets():
    axis = np.concatenate((np.eye(3),-np.eye(3)))
    diagonal = np.array(list(itertools.product((-1.,1.),repeat=3)))/np.sqrt(3.)
    groups = {str(r):axis*r for r in DISTANCES}
    groups.update({str(r):diagonal*r for r in NEW_RADII})
    slices, at = {}, 0
    for key, value in groups.items():
        slices[key] = slice(at,at+len(value))
        at += len(value)
    return np.concatenate(list(groups.values())),slices


def competitive(prediction, a, b, threshold=0.):
    """Compare the expected scores of two proposals, respecting ties."""
    change = ((b-a)*prediction).sum(1)
    return change < -threshold-1.e-10


def choose(scores, arms):
    base = scores["base"]
    full = probability(base)
    arm = np.zeros_like(full)
    arm[:,arms] = probability(base[:,arms])
    options = dict(full=full, arms=arm)
    flags = {}
    for key in ("fixed", *METHODS):
        v = base if key=="fixed" else scores[key]
        flag = competitive(v,arm,full,MARGIN if key=="fixed" else 0.)
        flags[key] = flag
        options[key] = np.where(flag[:,None],full,arm)
        if key!="fixed":
            options[key+"_all"] = probability(v)
    return options,flags


def score(scores, truth, mask, arms):
    options,flags = choose(scores, arms)
    def realized(probs):
        return (truth*probs).sum(1)
    def mean(value):
        return average(value,mask)
    physical = {key:realized(value) for key,value in options.items()}
    change = physical["full"] - physical["arms"]
    perfect = np.minimum(physical["full"],physical["arms"])
    result = {key:mean(value) for key,value in physical.items()}
    result.update(original=mean(truth[:,0]), best=mean(truth.min(1)), best_gate=mean(perfect),
                  good=mean(np.minimum(change,0.)), bad=mean(np.maximum(change,0.)))
    for key,flag in flags.items():
        gap = np.where(flag,change,0.)
        np.testing.assert_allclose(physical[key]-physical["arms"],gap,atol=1.e-8)
        result.update({key+"_rate":mean(flag), key+"_good":mean(np.minimum(gap,0.)),
                       key+"_bad":mean(np.maximum(gap,0.)), key+"_large":mean(gap>5.)})
    if np.any(result["best"]>result["best_gate"]+1.e-7) or np.any(
        result["best_gate"]>result["corrected"]+1.e-7):
        raise ValueError("A decision cannot beat its physical ceiling")
    return result


def evaluate(estimates, truth, mask, goals, slices, size, paired):
    options = 47 if size=="all" else 25
    arms = ARMS[ARMS<options]
    rows = {}
    for mode in ("absolute","relative") if paired else ("absolute",):
        y = truth[:,:options]
        if mode=="relative":
            y = y-y[:,:1]
        all_cost = m.length(y[:,:,None]-goals[None,None,:,None])
        for tag,cols in slices.items():
            cost = all_cost[:,:,cols]
            raw = {k:estimates[mode+"_"+k][:,:options,cols] for k in ("base",*METHODS)}
            rows[mode+"_"+tag] = score(raw, cost, mask, arms)
        for group,radii in zip(CATEGORIES,(DISTANCES,NEW_RADII),strict=True):
            points = [rows[mode+"_"+str(d)] for d in radii]
            rows[mode+"_"+group] = {k:np.mean([p[k] for p in points],0) for k in points[0]}
    return rows


def study_inputs(root,phase,profile):
    d,_,g,v = m.controls(root,phase,profile)
    again,_,_,y = m.data.load(root,phase,profile)
    path = root/"stereo"/f"{phase}-random-{profile}.npz"
    with np.load(path,allow_pickle=False) as f:
        for key,val in d.items():
            np.testing.assert_array_equal(again[key],val)
            np.testing.assert_array_equal(f[key],val)
        pred = [f[k+"_pred"] for k in ("large","small")]
        methods = list(f["methods"])
    def forecast(seed,name):
        a,b = [z[seed,methods.index(name)].astype(float) for z in pred]
        return join(a,b,"all")
    truth = join(y["large"]["physical"],y["small"]["physical"],"all")
    return d,g,v,forecast,sha(path),truth,y["large"]["mask"]


def matrix(results):
    fields = list(next(iter(results.values())))
    keys = list(results)
    mtx = np.array([[r[f] for f in fields] for r in results.values()])
    return keys,fields,mtx


def calculate(root,phase,profile,names,paired,size,test):
    design_id = "" if test else plan(root)
    goals,slices = targets()
    practice = m.past(root)
    d,g,v,forecast,ref,truth,mask = study_inputs(root,phase,profile)
    assign = "pair" if paired else "one"
    for name in names:
        path = root/"decisions"/f"{phase}-{assign}-{name}-{size}-{profile}.npz"
        if not test and path.is_file():
            with np.load(path,allow_pickle=False) as f:
                assert str(f["design"])==design_id and str(f["input"])==ref
                assert f["values"].shape[0]==len(m.SEEDS)
                for k,b in d.items():
                    np.testing.assert_array_equal(f[k],b)
                for i,h in enumerate(f["history"]):
                    assert h==sha(root/"practice-predictions"/f"draw-{i}.npz")
            continue
        by_draw,counts,practice_id = [],[],[]
        for i in range(1 if test else len(m.SEEDS)):
            t = m.training(root,practice,i,name,paired)
            model = m.fit(t,8 if test else m.TREES)
            p = forecast(i,name)
            scores = m.estimate(t,model,g,v[name],p,goals)
            results = evaluate(scores,truth,mask,goals,slices,size,paired)
            keys,fields,mtx = matrix(results)
            by_draw.append(mtx)
            counts.append((t.available,len(t.weight)))
            practice_id.append(t.reference)
            print(phase,assign,name,size,i,counts[-1],np.shape(mtx),flush=True)
        if not test:
            with path.with_suffix(".partial").open("xb") as f:
                np.savez_compressed(f,**d,keys=keys,fields=fields,values=np.stack(by_draw),
                                    exposure=counts,history=practice_id,design=design_id,input=ref)
            path.with_suffix(".partial").replace(path)

def results(root,phase,profile,paired,name,size):
    tag = "pair" if paired else "one"
    path = root/"decisions"/f"{phase}-{tag}-{name}-{size}-{profile}.npz"
    with np.load(path,allow_pickle=False) as f:
        if str(f["design"])!=plan(root):
            raise ValueError("Protocol mismatch")
        units,w = group_matrix(f["task"],f["scene"],f["task"] if phase=="held" else f["scene"])
        x = f["values"]
        records = {key:dict(zip(f["fields"].tolist(),piece,strict=True))
            for key,piece in zip(f["keys"].tolist(),x.mean(0),strict=True)}
    return records, units, w


def summarize(root,phase,profile,names,paired,size):
    previous = root/"stereo"/f"margin-{phase}-{profile}.json"
    reference = json.loads(previous.read_text())["results"] if previous.exists() else {}
    for name in names:
        rows, units, w = results(root,phase,profile,paired,name,size)
        for key,r in rows.items():
            for method in ("corrected","empirical","point","corrected_all"):
                for control in ("arms","full","fixed","point","original"):
                    if method != control:
                        r[method+"__"+control] = r[method]-r[control]
            if key.endswith("_axes") or key.endswith("_diagonal"):
                fields = list(r)
                estimates = report(np.einsum("si,ij->sj",w,np.column_stack(list(r.values()))),True)
                s = dict(zip(fields,estimates,strict=True))
                if reference and name=="history" and size=="all" and key.endswith("_axes"):
                    for k in ("full","arms","fixed","original","best"):
                        np.testing.assert_allclose(s[k],reference[name+"_"+key.split("_")[0]][k],atol=1.e-8)
                print(name,key, np.round([s[k][0] for k in ("full","arms","fixed","corrected",
                      "point","empirical","corrected_all","best_gate","best")],4),
                      "vs full",np.round(s["corrected__full"],4),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("phase",choices=("plan","pilot","eval","held"))
    p.add_argument("--view",nargs="+",choices=VIEWS,default=["history"])
    p.add_argument("--one",action="store_true")
    p.add_argument("--size",choices=("all","large"),default="all")
    p.add_argument("--profile",type=int,choices=(0,1),default=0)
    p.add_argument("--quick",action="store_true")
    p.add_argument("--report",action="store_true")
    a = p.parse_args()
    if a.quick and a.phase!="pilot":
        p.error("Use development episodes for abbreviated fits")
    if a.phase=="plan":
        print(plan(a.root))
    else:
        args = (a.root,a.phase,a.profile,a.view,not a.one,a.size)
        if not a.report:
            calculate(*args,a.quick)
        if not a.quick:
            summarize(*args)
