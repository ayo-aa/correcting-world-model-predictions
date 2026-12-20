"""Freeze ordinary-movement corrections for native episodes on fresh scene seeds."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from collect_response import sha
from response_design import GROUPS

LOCK="498eb75b6a7102cd3e24a906bab24bff5b0815ae5d1d32049bd870347a7b6f2e"
MIX="720820b504cef25d9c1886337745745aed18f1e53247b1ee8389a8da3c6d6507"
TASKS=GROUPS["bowl"]+GROUPS["stack"]
METHODS=("original","gru","local_gru","mixture")
SEED=1842721
PARTS=18


def check(ok,message):
    if not ok:
        raise ValueError(message)


def design():
    """Randomize machine, earlier task and scene independently of estimator outputs."""
    rng=np.random.default_rng(SEED)
    families=[rng.permutation(np.arange(i,j)) for i,j in ((1,7),(7,13),(13,25))]
    order=rng.permutation(9)
    bank=[rng.permutation(12) for _ in range(2)]
    groups=[]
    for i,task in enumerate(TASKS):
        pools=[]
        for members in families:
            n=len(members)//2
            pools.extend(members[(np.arange(n)+n*(order[i]%2)+order[i]//2)%len(members)])
        # Each pair of tasks uses complementary halves of every motor family.
        machines=rng.permutation(np.asarray(pools))
        practice=rng.permutation([int(v[(6*(i%2)+i//2+j)%12])+k*12 for k,v in enumerate(bank) for j in range(6)])
        for j,(machine,source) in enumerate(zip(machines,practice,strict=True)):
            groups.append((62000+100*i+j,task,int(machine),int(source)))
        for j in range(2):
            groups.append((63000+100*i+j,task,0,int(bank[j][i])+12*j))
    check(set(Counter(g[2] for g in groups if g[2]).values())=={4,5},"Unexpected block balance")
    # Each batch has one ordinary and six altered layouts. Balance the estimated
    # number of sampling calls using development episode lengths only.
    loads=dict(zip(TASKS,(7,9,7,7,16,8,9,11,20),strict=True))
    bins=[[] for _ in range(PARTS)]
    cost=np.zeros(PARTS)
    for ordinary,scale in ((False,4),(True,2)):
        jobs=[groups[j] for j in rng.permutation(len(groups)) if (groups[j][2]==0)==ordinary]
        jobs.sort(key=lambda r:-loads[r[1]])
        for start in range(0,len(jobs),PARTS):
            for b,g in zip(np.argsort(cost,kind="stable"),jobs[start:start+PARTS],strict=True):
                bins[b].append(g)
                cost[b]+=loads[g[1]]*scale
    result=[g for group in zip(*bins,strict=True) for g in group]
    check(len(result)==len({g[0] for g in result})==126,"Layout assignment mismatch")
    return result


def freeze(base):
    archive=base/"joint-locked-v1"
    mixture=base/"joint-mixture-followup-v2"
    check(sha(archive/"locked.json")==LOCK and sha(mixture/"complete.json")==MIX,"Source record changed")
    record=json.loads((archive/"locked.json").read_text())
    mix=json.loads((mixture/"complete.json").read_text())
    check(sha(archive/"estimates.npz")==record["sha"] and sha(mixture/"source.npz")==mix["source"]
          and mix["lock"]==LOCK and sha(base/"fit-joint-cpu/complete.json")==record["models"],
          "Practice estimates or local GRU changed")
    with np.load(archive/"estimates.npz") as a,np.load(mixture/"source.npz") as b:
        estimates={"gru":a["gru"],"mixture":b["mixture"]}
    rows=[]
    for scene,task,machine,source in design():
        for method in (METHODS if machine else METHODS[:2]):
            earlier=method in estimates
            rows.append(dict(scene=scene,task=task,machine=machine,method=method,seed=scene*1000,
                noise_seed=scene*1000+919273,theta=estimates[method][source,machine].tolist() if earlier else None,
                source_scene=record["sources"][source] if earlier else None))
    return dict(format="joint-cpu-plan-v1",source=LOCK,mixture=MIX,models=record["models"],seed=SEED,
                program=sha(Path(__file__)),parts=PARTS,rows=rows,
                primary="paired deadline success of gru minus original over 108 altered independent layouts",
                interval="20000 whole motor clusters resampled within family, retaining 1:1:2 family weights")


def verify(base,schedule_file):
    expected=freeze(Path(base))
    supplied=json.loads(Path(schedule_file).read_text())
    check(expected==supplied,"The native schedule, estimate or assignment changed")
    return supplied


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    parser.add_argument("path",type=Path)
    opts=parser.parse_args()
    data=freeze(opts.base)
    with opts.path.open("x") as stream:
        json.dump(data,stream,indent=2,sort_keys=True,allow_nan=False)
        stream.write("\n")
    check(len(verify(opts.base,opts.path)["rows"])==468,"Unexpected number of episodes")
    print(sha(opts.path))
