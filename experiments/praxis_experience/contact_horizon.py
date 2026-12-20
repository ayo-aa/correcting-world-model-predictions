"""Opportunity to improve terminal success by learning the friction."""
from collections import defaultdict
import argparse
import json
from pathlib import Path
import numpy as np

from contact_tape import TIMES,sha


def value(outcomes):
    """Return case-level information value under equiprobable conditions."""
    y = np.asarray(outcomes,dtype=int)
    assert y.ndim==3 and y.shape[1]==2 and ((y==0)|(y==1)).all()
    conditional = y.max(2).mean(1)
    common = y.mean(1).max(1)
    winners = y.max(2).sum(1)
    changed = (y[:,0]!=y[:,1]).any(1)
    gap = conditional-common
    split = (winners==2)&(y.min(1).max(1)==0)
    np.testing.assert_array_equal(gap,.5*split)
    return dict(gap=gap, common=common, aware=conditional, available=winners,
                disjoint=split, changed=changed, original=y[:,:,0].mean(1))


def count(rows):
    if not rows:
        return dict(windows=0)
    s = value([r["outcomes"] for r in rows])
    result = dict(windows=len(rows), changed=int(s["changed"].sum()),
        neither=int((s["available"]==0).sum()),one=int((s["available"]==1).sum()),
        shared=int(((s["available"]==2)&~s["disjoint"]).sum()),
        disjoint=int(s["disjoint"].sum()),mean_gain=float(s["gap"].mean()))
    groups = defaultdict(lambda:defaultdict(list))
    for i,r in enumerate(rows):
        groups[r["task"]][r["scene"]].append(i)
    result["tasks"]=len(groups)
    result["scenes"]=sum(len(v) for v in groups.values())
    for k in ("original","gap","common","aware"):
        means = {t:float(np.mean([s[k][ids].mean() for ids in g.values()])) for t,g in groups.items()}
        result["task_"+k]=float(np.mean(list(means.values())))
        if k=="gap":
            result["gap_by_task"]=means
    return result


def tape_panel(records,steps,columns,limit=0,first=False):
    out=[]
    for r in records:
        for row in r["rows"]:
            if first and r["first"]!=row["tick"]:
                continue
            horizon=steps if steps is not None else row["remaining"]
            if max(horizon,limit)>row["remaining"]:
                continue
            hits=np.asarray(row["hits"])[:,:columns]
            out.append(dict(task=r["task"],scene=r["scene"],tick=row["tick"],
                      outcomes=(hits>0)&(hits<=horizon)))
    return count(out)


def summarize(runs,split):
    folder=runs/f"tape-{split}-v1"
    info=json.loads((folder/"complete.json").read_text())
    panel=runs/f"contact-{split}-v1"
    assert info["panel"]==sha(panel/"complete.json")
    assert info["code"]==sha(Path(__file__).with_name("contact_tape.py"))
    assert info["design"]==sha(Path(__file__).with_name("CONTACT_HORIZON.md"))
    records=info["rows"]
    assert len(records)==dict(develop=9,confirm=18,test=54)[split]
    for r in records:
        assert r["panel"]==sha(panel/r["file"])
    out=dict(physics_steps=sum(q["steps"] for q in records),contacts=sum(q["contacts"] for q in records))
    for tag,limit,first in (("eligible",0,False),("same",max(TIMES),False),("probe",0,True)):
        out[tag]={}
        for cols in (2,6):
            results={}
            for end in (*TIMES,None):
                a=tape_panel(records,end,cols,limit,first)
                label="full" if end is None else str(end)
                results[label]=a
                if cols==6:
                    print(tag,label,*(a.get(k) for k in
                          ("windows","changed","neither","one","shared","disjoint","task_gap")))
            out[tag][str(cols)]=results
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",type=Path)
    p.add_argument("split",choices=("develop","confirm","test"))
    p.add_argument("dest",type=Path)
    a=p.parse_args()
    results=summarize(a.runs,a.split)
    with a.dest.open("x") as f:
        json.dump(results,f,indent=2,allow_nan=False)
