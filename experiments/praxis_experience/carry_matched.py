"""Compare the same residual against an alternate action and later actions.

Repeat the four-way training split for the one-attempt correction. Keep the
camera, training positions, color visibility, layout weights and prior fixed
when varying the time of the target. Treat true body positions as an audit.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

import carry_error as carry
import carry_score as score
import reuse_error as reset
from image_tracks import project
from reliability_contrast import bodies
from reliability_ranking import group_matrix

KEYS = ("reset", "later", "later_changed")
DRAWS = 30000


def actual(root, data, choice):
    p = np.zeros((len(choice), 2, 3, 2))
    present = np.zeros((len(choice), 3), bool)
    for task, scene in sorted(set(zip(data["task"], data["scene"], strict=True))):
        name = f"{task}-{scene}.npz"
        index = np.flatnonzero((data["task"]==task) & (data["scene"]==scene))
        with np.load(root/"practice"/name,allow_pickle=False) as f, np.load(
                root/"tapes"/name,allow_pickle=False) as tape:
            np.testing.assert_array_equal(f["call"], data["call"][index])
            ids = bodies(f["objects"])
            start = tape["object_xyz"][f["tick"]]
            row = np.arange(len(index))
            end = f["actual"][row[:,None], np.column_stack((np.zeros_like(row), choice[index])), -1]
            present[index] = ids>=0
            select = np.maximum(ids,0)
            p[index] = project(end[:,:,select])-project(start[:,None,select])
    return p, present


def fit(root):
    base = reset.calibrated
    data = base.part(base.source(root),"train")
    cases, _ = reset.gather(root)
    for k in ("task","scene","call"):
        np.testing.assert_array_equal(cases[k],data[k])
    h, camera, meta = reset.separate(cases)
    w = base.weights(data)
    start = h["now"][:,0,0].astype(float)
    after = camera["camera"][:,0,-1,0,0].astype(float)
    video = h["video"][:,:,0,0].astype(float)
    features = base.inputs(base.permitted(data),start,video)["geometry"]
    rows = np.arange(len(start))
    trial = np.random.default_rng(reset.SEED).integers(1,9,size=len(start))
    zero = np.zeros_like(trial)
    normal, valid = reset.reading(start,after)
    diff, observed = reset.measure(h,camera,rows,zero,trial,0)
    change = reset.difference(reset.encode(h,0,"video")["x"],rows,zero,trial)
    estimate = np.zeros_like(normal)
    impact = np.zeros_like(normal)
    for fold in range(reset.FOLDS):
        test = meta["scene"] % reset.FOLDS == fold
        other = ~test
        anchor = reset.fit_anchor(features[other], valid[other], normal[other], w[other])
        guess = anchor.predict(features[test].reshape(test.sum()*3,-1)).reshape(test.sum(),3,2)
        estimate[test] = guess*(start[test,:,0:1]>0.)
        beta = reset.solve(change[other], diff[other], observed[other])
        impact[test] = np.einsum("ncdp,p->ncd", change[test,-1],beta)
    original = normal-estimate
    different = original+diff[:,-1]-impact
    _,_,_,gain = reset.transfer_gain(original,different,observed[:,-1],w)
    np.testing.assert_allclose(gain, carry.RESET_GAIN, rtol=1.e-10)
    coords, present = actual(root, data, trial)
    physical = coords-np.stack([estimate,estimate+impact], axis=1)
    a,b = carry.pairs(data)
    np.testing.assert_array_equal(present[a],present[b])
    mask = observed[a,-1] & observed[b,-1] & present[a]
    first = original[a]
    target = np.stack([different[a],original[b],different[b]],axis=1)
    positions = np.stack([physical[a,1],physical[b,0],physical[b,1]],axis=1)
    return dict(task=meta["task"][a], scene=meta["scene"][a], call=meta["call"][a],
                mask=mask, source=first, exact_source=physical[a,0], observed=target,
                actual=positions, before=trial[a], after=trial[b])


def summarize(f, x, y, seed):
    m = f["mask"]
    keep = m.any(1)
    units, w = group_matrix(f["task"][keep], f["scene"][keep], f["scene"][keep])
    if len(units)!=32:
        raise ValueError("One or more layouts were lost")
    weight = m/np.maximum(1,m.sum(1))[:, None]
    inner = (x[:,None]*y).sum(-1)
    scale = (x*x).sum(-1)
    a = np.einsum("sn,ntc,nc->st", w,inner[keep],weight[keep])
    b = np.einsum("sn,nc,nc->s", w,scale[keep],weight[keep])
    if np.any(b<=0.) or not np.isfinite(a).all():
        raise ValueError("Undefined coefficient")
    draws = np.random.default_rng(seed).multinomial(len(b),np.ones(len(b))/len(b),size=DRAWS)
    samples = np.einsum("ds,st->dt",draws,a)/np.einsum("ds,s->d",draws,b)[:,None]
    mean = a.mean(0)/b.mean()
    def describe(value, q):
        return [float(value), *np.percentile(q,[2.5,97.5]).tolist()]
    result = {k:describe(mean[i],samples[:,i]) for i,k in enumerate(KEYS)}
    result["paired"] = describe(mean[0]-mean[2],samples[:,0]-samples[:,2])
    result["saved"] = dict(use=int(keep.sum()),available=int(m.sum()),groups=units.tolist(),
                           dot=a.tolist(),energy=b.tolist())
    for k,z in (("none",0.),("same",carry.RESET_GAIN)):
        error = np.linalg.norm(y-z*x[:,None],axis=-1)
        values = np.einsum("sn,ntc,nc->st",w,error[keep],weight[keep])
        result[k] = values.mean(0).tolist()
    return result


def run(root):
    spec = score.plan(root)
    f = fit(root)
    report = dict(protocol=spec, n=len(f["task"]), times=KEYS)
    for k, early, later in (("camera","source","observed"),("body","source","actual"),
                            ("ideal","exact_source","actual")):
        report[k] = summarize(f, f[early], f[later], 7318)
        print(k, {z:np.round(r,4).tolist() for z,r in report[k].items() if z!="saved"})
    path = root/"carry/matched"
    path.with_suffix(".json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    np.savez_compressed(path.with_suffix(".npz"), spec=spec, **f)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
