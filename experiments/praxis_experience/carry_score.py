"""Verify whether feedback transfers to a new decision with no rewind."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

import carry_error as carry
import reliability_contents as reference
from reliability_contrast import endpoints, directed
from reliability_transfer import branch, concatenate
from color_evidence import describe
from cross_score import plan as sampling
from loop_plan import ORIGINS, NEW_TASKS

CONTRAST = tuple((key,"prior") for key in carry.METHODS[1:])+(
    ("residual","permuted"),("residual","motion"),("residual","visual"),
    ("residual","forecast"),("residual","fitted"),("joint","motion"))
ALTERNATIVES = ((0,2), (1,3))


def plan(root):
    out = root/"carry"
    out.mkdir(exist_ok=True)
    spec = dict(source=reference.plan(root), cpu=sampling(root/"cross-audit"),
        code={k:reference.sha(Path(__file__).with_name(k)) for k in
              ("carry_score.py","carry_error.py","carry_matched.py","reuse_error.py")},
        methods=carry.METHODS, differences=CONTRAST, fixed=carry.RESET_GAIN,
        ridge=carry.RIDGE, movement=carry.SCALE, pairs=ALTERNATIVES,
        training="Hold out every fourth layout in turn. Predict upcoming motion from measured camera "
                 "state, the hand and the new command. Fit changes in the prediction using the previous "
                 "motion error, its component along the hand path and measures of potential contact.",
        primary="Average object displacement error at the next decision with and without the fitted "
                "motion update. Compare with reusing the coefficient from reset trials. Test command "
                "differences on the second decision of additional tasks, holding video constant.",
        history="Observe only the previously executed action. Match previous and current red, green "
                "and blue regions by color. Use the image after 15 commands from the previous proposal. "
                "The next proposal begins after 21 or 24 commands. Supply no later outcome to training inputs.",
        inference="Group H100 results by eight layouts and new-task results by 16 tasks. "
                  "The two development tasks inform the methods. The separate 64-episode training "
                  "comparison describes cross-fitted errors using matching sensors in paired trials.",
        controls="Rotate the preceding history among other layouts for the same task, preserving "
                 "the call index if possible. Include an unattenuated copy, a learned scalar, motion "
                 "without a forecast, the forecast without its outcome, raw video error and a joint input.")
    text = json.dumps(spec,sort_keys=True,indent=2)+"\n"
    p = out/"protocol.json"
    if not p.exists():
        p.write_text(text)
    if p.read_text()!=text:
        raise ValueError("Changed temporal protocol")
    return reference.sha(p)


def exchange(task, scene, call):
    ix = []
    for k, (a,b,c) in enumerate(zip(task,scene,call,strict=True)):
        match = np.flatnonzero((task==a)&(scene!=b))
        if not len(match):
            raise ValueError("Require at least two layouts per task")
        delta = abs(call[match]-c)
        choice = match[delta==delta.min()]
        later = choice[scene[choice]>b]
        available = later if len(later) else choice
        ix.append(available[scene[available].argmin()])
    return np.array(ix)


def loss(result, truth, ok):
    if truth.shape!=result.shape or truth.shape[:2]!=ok.shape or not ok.any(1).all():
        raise ValueError("Mismatched object set")
    e = np.linalg.norm(result-truth,axis=-1)
    return dict(error=(e*ok).sum(1)/ok.sum(1), squared=(e**2*ok).sum(1)/ok.sum(1))


def h100(root, data, model, phase):
    test = reference.part(data, phase)
    (start, video, observed), (motion, _, mask) = reference.read(root, test, 0, True)
    encoded = model.encode(reference.permitted(test), start, video)
    i, j = carry.pairs(test)
    np.testing.assert_array_equal(test["call"][i]+1, test["call"][j])
    y, tracked = carry.reading(start, observed[:, -1])
    task, scene, call = [test[k][j] for k in ("task","scene","call")]
    own = carry.previous(encoded, y, tracked, i)
    donor = carry.previous(encoded, y, tracked, i[exchange(task,scene,call)])
    predictions = model.predict(own, carry.current(encoded, j), donor)
    truth, ok = motion[j,-1], mask[j,-1]
    rows = {k:loss(q, truth, ok) for k,q in predictions.items()}
    return task, scene, call, rows, dict(truth=truth, ok=ok, **predictions)


def native(root, model, phase):
    protocol = sampling(root/"cross-audit")
    held = phase=="held"
    files = sorted((root/"cross").glob("*.npz"))
    tasks = NEW_TASKS if held else ORIGINS
    pairs = [(a,b) for a in files if a.name.split("-")[0] in tasks and a.name.endswith("-3.npz")
             for b in [a.with_name(a.name[:-6]+"-4.npz")] if b in files]
    if not pairs or (held and (len(pairs)!=48 or len(files)!=108)):
        raise ValueError("Require full new tasks or available source pairs")
    records, images, dreams, outcomes, truth, included = [],[],[],[],[],[]
    for a,b in pairs:
        first,second = (branch(p,root/"cross-audit",protocol) for p in (a,b))
        with np.load(a,allow_pickle=False) as f, np.load(b,allow_pickle=False) as g:
            for key in ("task","scene"):
                np.testing.assert_array_equal(first[key],second[key])
            np.testing.assert_array_equal(np.vstack((f["prefix"], f["commands"][0])),g["prefix"])
            for field in ("positions","hand","grip","pinch","success","failed"):
                np.testing.assert_array_equal(f[field][0,-1],g[field][0,0])
            np.testing.assert_array_equal(f["objects"], g["objects"])
            records.extend(({k:v[:1] for k,v in reference.permitted(first).items()},
                            {k:v[:4] for k,v in reference.permitted(second).items()}))
            images.append([describe(x["initial_camera"])[0,0] for x in (f,g,g,g,g)])
            dreams.append([[describe(q)[0,0] for q in v[:3]]
                           for v in [f["imagined"][0], *g["imagined"][:4]]])
            outcomes.append(describe(f["observed"][0,4])[0,0])
            goal, _, ok = endpoints(g["positions"],g["objects"])
            truth.append(goal[:4,-1])
            included.append(ok)
    n = len(pairs)
    task = np.array([p.name.split("-")[0] for p,q in pairs])
    scene = np.array([int(p.name.split("-")[1]) for p,q in pairs])
    call = np.full(n,4)
    if held and (set(task)!=set(NEW_TASKS) or len(set(zip(task,scene,strict=True)))!=48):
        raise ValueError("Incomplete test")
    start, video = [np.stack(z).reshape(-1,*np.shape(z)[2:]) for z in (images,dreams)]
    x = model.encode(concatenate(records),start,video)
    i = np.arange(0,n*5,5)
    j = (i[:,None]+np.arange(1,5)).ravel()
    y, tracked = carry.reading(start[i],np.stack(outcomes))
    history = carry.current(x,i)
    query = carry.current(x,j)
    own = carry.previous(history,y,tracked,np.arange(n).repeat(4))
    if held:
        donor = carry.previous(history,y,tracked,exchange(task,scene,call).repeat(4))
    else:
        # With incomplete source pilots the donor is an unscored placeholder.
        donor = own
    predictions = {k:v.reshape(n,4,3,2) for k,v in model.predict(own,query,donor).items()}
    if not held:
        del predictions["permuted"]
    current = np.stack(truth)
    mask = np.stack(included)
    a,b = np.array(ALTERNATIVES).T
    rows = {}
    for k, values in predictions.items():
        r = loss(values.reshape(-1,3,2), current.reshape(-1,3,2), mask.repeat(4,axis=0))
        delta, target = values[:,b]-values[:,a], current[:,b]-current[:,a]
        d = loss(delta.reshape(-1,3,2), target.reshape(-1,3,2), mask.repeat(2,axis=0))
        gain, _, _ = directed(delta,target)
        rows[k] = {q:l.reshape(n,4).mean(1) for q,l in r.items()}
        rows[k].update(effect=d["error"].reshape(n,2).mean(1),
                       progress=(gain*mask[:,None]).sum(2).mean(1)/mask.sum(1))
    return task,scene,call,rows,dict(truth=current,ok=mask,**predictions)


def run(root, phase):
    protocol = plan(root)
    if phase=="plan":
        return
    data = reference.source(root)
    model, stats = carry.train(root,reference.part(data,"train"))
    print("Training",stats["pairs"],stats["matched_colors"],stats["scalar"],flush=True)
    h = phase in ("eval","pilot")
    task,scene,call,r,record = h100(root,data,model,phase) if h else native(root,model,phase)
    for a,b in CONTRAST:
        if a in r and b in r:
            r[a+"__minus__"+b] = {k:v-r[b][k] for k,v in r[a].items()}
    groups,w = reference.group_matrix(task,scene,scene if h else task)
    measures = reference.summarize(r,w,phase in ("held","eval"))
    suffix = phase+("-"+str(len(task)) if phase=="source" else "")
    out = root/"carry"/suffix
    info = dict(protocol=protocol,phase=phase,n=len(task),training=stats,
                units=groups.tolist(),metrics=measures)
    out.with_suffix(".json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
    np.savez_compressed(out.with_suffix(".npz"),spec=protocol,task=task,scene=scene,call=call,**record)
    for name in carry.METHODS:
        if name in measures:
            print(name, {k:round(v[0],5) for k,v in measures[name].items()})


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("phase",choices=("plan","pilot","eval","source","held"))
    args = ap.parse_args()
    run(args.root, args.phase)
