"""How much within-state grip preference survives replaying an action tape?"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from collect_response import sha
from grip_ceiling import load


def compare(tape, cut, full):
    """Rows give one layout and surface. Each action pair contributes once."""
    shape = full.shape
    if (len(shape)!=2 or shape[1]!=6 or shape!=tape.shape or cut.shape!=shape or
            not all(y.dtype==np.bool_ for y in (tape,cut,full)) or (cut&~full).any()):
        raise ValueError("Expected binary paired labels with increasing live follow-up")
    i,j = np.triu_indices(6,1)
    t,c,y = [a[:,i].astype(int)-a[:,j] for a in (tape,cut,full)]
    def cross(a,b):
        # True label is the second argument. Omit pairs with no preference.
        z = np.bincount((a*b)[b!=0]+1,minlength=3)
        return dict(reversed=int(z[0]), tied=int(z[1]), agreed=int(z[2]), total=int(z.sum()),
                    informative_states=int(np.any(b!=0,1).sum()))
    active = y!=0
    joint = np.bincount(((t*y+1)*3 + c*y+1)[active],minlength=9).reshape((3,3))
    return dict(tape_vs_full=cross(t,y), tape_vs_cut=cross(t,c), cut_vs_full=cross(c,y),
                full_vs_tape=cross(y,t),rows_tape_cols_cut=joint.tolist(),
                order=["reversed","tied","agreed"],total_pairs=int(y.size))


def run(runs, out):
    cases, proof = load(runs)
    assert proof["local_branches_checked"]==proof["audited_branches"]
    active = [c for c in cases if c.tick is not None]
    tape = np.stack([c.tape>0 for c in active])
    cut = np.stack([(c.replan>0)&(c.replan<=c.remaining) for c in active])
    full = np.stack([c.replan>0 for c in active])
    groups = np.array([c.task for c in active])
    def rows(idx):
        return compare(*(a[idx].reshape(-1,6) for a in (tape,cut,full)))
    result = dict(count=len(cases),eligible=len(active), overall=rows(slice(None)),
                  tasks={str(t):rows(groups==t) for t in np.unique(groups)},
                  hashes=proof,analysis=sha(Path(__file__)))
    with out.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
    print(result["overall"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs",type=Path)
    parser.add_argument("out",type=Path)
    run(**vars(parser.parse_args()))
