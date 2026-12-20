"""Choose one diagnostic movement before observing the test object's response.

Training episodes are split by scene. Each candidate's training value is its
out-of-fold reduction in error, averaged over the training physics. A selector
fits those differences using only pre-interaction observations. The main
comparison gives the fixed policy the best candidate on those same folds.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np

from arm_branches import PROBES
from arm_data import prepare,features
from arm_learning import grid,labels,one_fit
from arm_protocol import KNOWN,TEST,H
from arm_score import values
from benefit import reduce_objects
from grip_transfer import TASKS
from native_readout import uncertainty
from surface_analysis import sha

SEED=10294
MODES=("experience","experience_video")
METRICS=("effects","regret")
VARIANTS=("fixed","random","original","diag1","diag2","physical","predicted","decision","oracle")
ACTIVE="predicted"
STATE=None


def schedule(p):
    rng=np.random.default_rng(SEED)
    seeds=np.unique(p.seed[p.split=="train"])
    assert len(seeds)==32
    membership=np.full(len(p.seed),-1,int)
    for fold,group in enumerate(np.split(rng.permutation(seeds),4)):
        membership[np.isin(p.seed,group)]=fold
    assert np.all((membership>=0)==(p.split=="train"))
    return membership


def before(table,mode):
    """Construct selector features without any probe results or hidden labels."""
    t=table.trial
    cov=t.common
    if mode=="experience_video":cov=np.concatenate([cov,t.forecast],axis=-1)
    pooled=reduce_objects(cov,t.mask)
    # For each command, measure how well distinct delays separate the
    # predicted end-effector positions over the observed window.
    separated=np.std(t.expected,axis=3)
    score=np.square(separated).sum((2,3))
    return np.column_stack([pooled,score]),score.argmax(1)


def estimate(table,train,valid,worlds,mode,probe,seed,trees):
    p=table.p
    assert not set(p.seed[train])&set(p.seed[valid])
    a=grid(train,KNOWN,table.mask)
    b=grid(valid,worlds,table.mask)
    x=features(table.trial,*a,mode,probe)
    z=features(table.trial,*b,mode,probe)
    rows,w,o=a
    lab=labels(table.y[rows,w,:,o])
    groups=p.group[rows]
    weights=1./np.bincount(groups)[groups]
    fit=np.column_stack([one_fit(x,head,weights,z,seed,trees) for head in lab])
    ix=np.flatnonzero(valid)
    row,world,obj=b
    pred=np.zeros((len(ix),len(worlds),3,20))
    pred[np.searchsorted(ix,row),np.searchsorted(worlds,world),obj]=fit
    costs,actions=values(table.y[ix][:,worlds],table.mask[ix],pred)
    return ix,np.stack([costs[k] for k in METRICS],axis=-1),actions


def worker_init(root,h):
    global STATE
    STATE=prepare(root,h)


def learn(job):
    task,mode,probe,fold,out,smoke=job
    file=out/f"{task}-{mode}-{probe}-{fold}.npz"
    if file.exists():return "cached "+file.stem
    table=STATE
    p=table.p
    membership=schedule(p)
    train=(p.task!=task)&(membership>=0)
    if fold<4:
        valid=train&(membership==fold)
        train&=~valid
        worlds=KNOWN
    else:
        valid=(p.task==task)&(p.split==("pilot" if smoke else "eval"))
        assert not set(p.task[valid])&set(p.task[train])
        worlds=TEST
    if smoke and fold<4:
        train&=p.seed<=2113
        valid&=p.seed<=2118
    ix,loss,actions=estimate(table,train,valid,worlds,mode,probe,SEED+fold,3 if smoke else 64)
    with file.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(f,index=ix,loss=loss,worlds=worlds,actions=actions)
    file.with_suffix(".partial").replace(file)
    return file.stem


def selectors(x,y,group,z,seed):
    from sklearn.ensemble import ExtraTreesRegressor
    # Remove variation in overall difficulty shared across the three probes.
    advantage=y.mean(1,keepdims=True)-y
    learner=ExtraTreesRegressor(n_estimators=192,min_samples_leaf=18,max_features=.55,
                               n_jobs=1,random_state=seed)
    weight=1./np.bincount(group)[group]
    learner.fit(x,advantage.reshape(len(y),-1),sample_weight=weight/weight.mean())
    pred=learner.predict(z).reshape(len(z),len(PROBES),len(METRICS))
    fixed=np.asarray([advantage[group==g].mean(0) for g in np.unique(group)]).mean(0)
    return pred.argmax(1),fixed.argmax(0)


def choices(table,task,mode,out,smoke):
    p=table.p
    x,physical=before(table,mode)
    training=[];test=[];targets=[]
    for probe in range(len(PROBES)):
        cells=[]
        for j in range(5):
            f=out/f"{task}-{mode}-{probe}-{j}.npz"
            with np.load(f,allow_pickle=False) as data:
                ix=data["index"]
                expected=KNOWN if j<4 else TEST
                np.testing.assert_array_equal(data["worlds"],expected)
                assert data["loss"].shape==(len(ix),len(expected),len(METRICS))
                if j<4:
                    assert np.all(schedule(p)[ix]==j) and np.all(p.task[ix]!=task)
                    cells.append((ix,data["loss"].mean(1)))
                else:
                    assert np.all(p.task[ix]==task) and np.all(p.split[ix]==("pilot" if smoke else "eval"))
                    test.append(data["loss"])
                    targets.append(ix)
        ids=np.concatenate([v[0] for v in cells])
        assert len(np.unique(ids))==len(ids)
        if probe==0:train=ids
        else:np.testing.assert_array_equal(ids,train)
        training.append(np.concatenate([v[1] for v in cells]))
    for ids in targets:np.testing.assert_array_equal(ids,targets[0])
    ix=targets[0]
    tr=np.stack(training,axis=1)
    ev=np.stack(test,axis=2)
    adaptive,fixed=selectors(x[train],tr,p.group[train],x[ix],SEED)
    n=len(ix)
    chosen=dict(fixed=np.full(n,fixed[0]),original=np.zeros(n,int),diag1=np.ones(n,int),
           diag2=np.full(n,2,int),physical=physical[ix],predicted=adaptive[:,0],decision=adaptive[:,1],
           fixed_choice=np.full(n,fixed[1]))
    losses={}
    for key,xs in chosen.items():losses[key]=ev[np.arange(n),:,xs]
    losses["random"]=ev.mean(2)
    losses["oracle"]=ev.min(2)
    return ix,chosen,losses


def summary(table,out,smoke):
    p=table.p
    comparison={}
    policies={}
    scene_level={}
    for mode in MODES:
        parts=[choices(table,task,mode,out,smoke) for task in TASKS]
        ix=np.concatenate([v[0] for v in parts])
        order=np.argsort(ix)
        ix=ix[order]
        np.testing.assert_array_equal(ix,np.flatnonzero(p.split==("pilot" if smoke else "eval")))
        chosen={name:np.concatenate([v[1][name] for v in parts])[order] for name in parts[0][1]}
        losses={name:np.concatenate([v[2][name] for v in parts])[order] for name in parts[0][2]}
        policies.update({mode+"_"+k:v for k,v in chosen.items()})
        rows={}
        for scope in ("all",*TASKS):
            good=(p.task[ix]==scope) if scope!="all" else np.ones(len(ix),bool)
            groups=np.unique(p.group[ix][good])
            seeds=np.array([p.meta[g]["scene"] for g in groups])
            data={k:np.stack([v[p.group[ix]==g].mean((0,1)) for g in groups]) for k,v in losses.items()}
            scene_level[(mode,scope)]=data
            r={"counts":{k:np.bincount(v[good],minlength=len(PROBES)).tolist() for k,v in chosen.items()}}
            for j,name in enumerate(METRICS):
                mean={k:float(v[:,j].mean()) for k,v in data.items()}
                gains={}
                for comparator in ["fixed","fixed_choice","physical","random","original"]:
                    for rule in ["predicted","decision"]:
                        gains[comparator+"-to-"+rule]=uncertainty(seeds,data[comparator][:,j]-data[rule][:,j])
                r[name]=dict(mean=mean,gains=gains)
                if mode==MODES[-1]:
                    r[name]["value_of_video"]={k:uncertainty(seeds,
                      scene_level[(MODES[0],scope)][k][:,j]-data[k][:,j])
                      for k in ["fixed","predicted","decision","original"]}
            rows[scope]=r
        comparison[mode]=rows
        print(mode,rows["all"]["counts"]["predicted"],rows["all"]["effects"],flush=True)
    np.savez_compressed(out/"choices.npz",ix=ix,**policies)
    (out/"results.json").write_text(json.dumps(comparison,indent=2,allow_nan=False)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--h",type=int,default=H)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--plan",action="store_true")
    a=parser.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    spec=a.out/"policy.json"
    cfg=dict(h=a.h,smoke=a.smoke,seed=SEED,modes=list(MODES),probes=list(PROBES),
        primary="experience_video predicted vs fixed on paired movement errors",
        secondary="regret under both goals using the same diagnostic interaction",
        source={n:sha(Path(__file__).with_name(n)) for n in
          ("arm_acquisition.py","arm_data.py","arm_score.py","arm_learning.py","benefit.py")})
    if spec.exists():
        if json.loads(spec.read_text())!=cfg:raise ValueError("Specification changed")
    else:spec.write_text(json.dumps(cfg,indent=2)+"\n")
    print(sha(spec),flush=True)
    if a.plan:return
    tasks=[(t,m,i,j,a.out,a.smoke) for m in MODES for t in TASKS
           for j in range(5) for i in range(len(PROBES))]
    with ProcessPoolExecutor(max_workers=a.workers,initializer=worker_init,initargs=(a.root,a.h)) as pool:
        for k,file in enumerate(pool.map(learn,tasks),1):print(k,file,flush=True)
    summary(prepare(a.root,a.h),a.out,a.smoke)


if __name__=="__main__":main()
