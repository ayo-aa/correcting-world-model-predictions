"""Sensitivity of the registered effect to exact repeats of the same decision."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from compare_feedback import evaluate
from response_controls import FACTORIES
from train_feedback import parser, train, train_samples
from transition_panel import sha


def duplicates(bank):
    """Index by pre-action data, then demand exactly the same outcome labels."""
    data={k:v.cpu().numpy() for k,v in bank.data.items()}
    first={}
    repeats={}
    for i,r in enumerate(bank.meta):
        key=(r[4],*(data[k][i].tobytes() for k in
              ("requested","past","prior_hand","prior_obj","mask","size")))
        j=first.setdefault(key,i)
        if j!=i:
            assert r[:2]==bank.meta[j][:2] and r[3]==bank.meta[j][3]
            for z in data.values():
                np.testing.assert_array_equal(z[i],z[j])
            repeats[i]=j
    return repeats


def unique_schedule(bank,seed,steps,batch,record):
    omit=duplicates(bank)
    keep=~np.isin(np.arange(bank.n),list(omit))
    q,s,w,a=train_samples(bank,seed,steps,batch)
    q0,s0=q.cpu().numpy().copy(),s.cpu().numpy().copy()
    rows,prior=q0.copy(),s0.copy()
    rng=np.random.default_rng(seed+982451653)
    repeat_query=~keep[rows]
    for name in bank.names:
        replace=repeat_query & (bank.tasks[rows]==name)
        valid=np.flatnonzero((bank.tasks==name)&keep)
        rows[replace]=rng.choice(valid,size=int(replace.sum()))
    # A new query may have a different scene from its old one. Redraw the
    # support then, and whenever it selected one of the repeated records.
    replace=repeat_query | ~keep[prior]
    groups=defaultdict(list)
    for flat in np.flatnonzero(replace):
        i=rows.ravel()[flat]
        groups[(bank.tasks[i],bank.scenes[i])].append(flat)
    for (name,scene),where in sorted(groups.items()):
        allowed=keep & (bank.tasks!=name) & (bank.scenes!=scene)
        prior.ravel()[where]=rng.choice(np.flatnonzero(allowed),size=len(where))
    assert keep[rows].all() and keep[prior].all()
    assert np.array_equal(bank.tasks[q0],bank.tasks[rows])
    assert (bank.tasks[rows]!=bank.tasks[prior]).all() and (bank.scenes[rows]!=bank.scenes[prior]).all()
    assert (rows[~repeat_query]==q0[~repeat_query]).all() and (prior[~replace]==s0[~replace]).all()
    schedule=rows.tobytes()+prior.tobytes()+w.cpu().numpy().tobytes()+a.cpu().numpy().tobytes()
    record.update(rows=bank.n,unique=int(keep.sum()),omitted=omit,
                  query_redrawn=int(repeat_query.sum()),support_redrawn=int(replace.sum()),
                  paired_draws=int(rows.size),schedule=hashlib.sha256(schedule).hexdigest())
    return bank.idx(rows),bank.idx(prior),w,a


def run(args):
    root=args.output
    runs=args.panel.parent
    root.mkdir(exist_ok=False)
    fits=[]
    for seed in (1729,2718,3141):
        shared={}
        for variant in ("empty","gru"):
            args.seed=seed
            args.output=root/f"{variant}-{seed}"
            report={}
            def sampler(*a):
                return unique_schedule(*a,report)
            train(args,factory=FACTORIES[variant],variant=variant,
                  extra_files=("response_controls.py","repeat_sensitivity.py"),sampler=sampler)
            assert report["rows"]==936 and report["unique"]==924
            if shared:
                assert report==shared
            else:
                shared=report
            fits.append(dict(variant=variant,seed=seed,selection=report,
                             summary=sha(args.output/"complete.json")))
    # Score all fitted models after checkpoint selection.
    for fit in fits:
        path=root/(fit["variant"]+"-"+str(fit["seed"]))
        evaluate(path,runs/"physical-known_both-14537791-1729",runs,root/"comparison",
                 "primary",64,args.device)
    results=sorted((root/"comparison").glob("*.npz"))
    assert len(results)==6
    (root/"complete.json").write_text(json.dumps(dict(fits=fits,
        program=sha(Path(__file__)),outputs={f.name:sha(f) for f in results}),indent=2)+"\n")


if __name__=="__main__":
    run(parser().parse_args())
