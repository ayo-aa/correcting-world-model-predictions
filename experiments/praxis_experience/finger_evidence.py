"""Count action pairs with a changed contact sequence at three resolutions.

Read both alternate futures for post-hoc evaluation only. A changed contact
record cannot be measured before deciding to act.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import finger_resolution as replay
from partial_execution import sha
from finger_tail import after


def classify(code,distance,limit):
    if (code.ndim!=4 or code.shape[2]!=2 or distance.shape!=code.shape[:2]
        or np.any(~np.isfinite(distance)) or np.any(distance<0.)):
        raise ValueError("Check matched contact histories")
    exact=code&3
    active=distance>limit
    result={}
    for key,step in (("last",exact[...,-1:]),("control",exact[...,::replay.N]),("physics",exact)):
        for name,z in (("pad",step),("both",step==3),("any",step!=0)):
            diff=(z[:,:,0]!=z[:,:,1]).any(-1)
            result[key+"-"+name]=dict(total=int(diff.size),large=int(active.sum()),changed=int(diff.sum()),
                hit=int((active&diff).sum()),false=int((~active&diff).sum()),
                missed=int((active&~diff).sum()),neither=int((~active&~diff).sum()))
    return result


def run(root,phase):
    _,spec,ref=replay.design(root)
    _,_,large=replay.study.data(root,phase)
    q=replay.study.gentle_data.dataset(root,phase,large)
    _,obj,tip,code,jobs=replay.read(root,q,spec,ref)
    r=after(obj,code)
    rows={}
    for name in ("all",*sorted(set(q["task"]))):
        use=q["task"]==name if name!="all" else np.ones(len(code),bool)
        rows[name]={str(t):classify(code[use],r["final"][use],t) for t in replay.THRESHOLDS}
    key=rows["all"]["5.0"]
    print(phase,"any",key["physics-any"],"both",key["physics-both"])
    out=dict(simulation=spec,code=sha(__file__),jobs=jobs,descriptive=rows)
    (root/"feedback/timing"/phase/"contact_counts.json").write_text(json.dumps(out,indent=1)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("phase",choices=("pilot","source"))
    a=p.parse_args()
    run(a.root,a.phase)
