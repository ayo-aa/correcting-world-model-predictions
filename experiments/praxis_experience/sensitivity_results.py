"""Verify the duplicate sensitivity fits and recompute the registered endpoint."""
from pathlib import Path
import argparse
import json
import numpy as np
from response_results import sha,read,scope,by_task,paired


def score(full,rerun):
    d=json.loads((rerun/'complete.json').read_text())
    assert sha(Path(__file__).with_name('repeat_sensitivity.py'))==d['program']
    for f,h in d['outputs'].items():
        assert sha(rerun/'comparison'/f)==h
    assert len(d['outputs'])==len(d['fits'])==6
    schedules={}
    for w in d['fits']:
        path=rerun/f"{w['variant']}-{w['seed']}"
        assert sha(path/'complete.json')==w['summary']
        evidence=json.loads((path/'complete.json').read_text())
        assert sha(path/'best.pt')==evidence["best_sha"]
        assert w['selection']['unique']==924
        assert schedules.setdefault(w['seed'],w['selection'])==w['selection']
    m,z=read(rerun/"comparison","primary")
    x,y=read(full,"all")
    for k in m:
        if k!='index':
            np.testing.assert_array_equal(m[k],x[k])
    np.testing.assert_array_equal(m['index'][scope(m)],x['index'][scope(x)])
    output={}
    for role,meta,raw in (("full",x,y),("filtered",m,z)):
        j=meta['columns'].tolist().index('effect_mm')
        block={k:by_task(meta,scope(meta),raw[k])[:,:,j] for k in ('empty/match','gru/match','gru/zero')}
        a,b,c=block.values()
        assert a.shape==b.shape==c.shape==(3,9)
        output[role]=dict(means={k:v.mean(1).tolist() for k,v in block.items()},
            relative=float(1-b.mean()/a.mean()),retrained=paired((a-b).mean(0)),cleared=paired((c-b).mean(0)))
    return output


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("full",type=Path)
    p.add_argument("rerun",type=Path)
    p.add_argument("dest",type=Path)
    a=p.parse_args()
    out=score(a.full,a.rerun)
    for k,v in out.items():
        print(k,round(100*v["relative"],4),v["retrained"]["interval"])
    with a.dest.open("x") as f:
        json.dump(out,f,allow_nan=False,indent=2)
        f.write("\n")
