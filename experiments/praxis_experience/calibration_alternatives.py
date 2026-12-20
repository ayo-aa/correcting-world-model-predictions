"""Add controls for the selection of the second calibration movement.

Hold the initial H100 movement and the posterior update fixed. Evaluate
every candidate second measurement so the scorer can average uniform random
choices exactly. A command-specific design uses the known first request
and development settings to select an experiment before any observation.
An additional ordinary movement uses an H100 command from a different scene
of the same source task. The target task remains hidden during calibration.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from calibration_belief import prior,update
from calibration_map import features,regime,FAMILIES
from calibration_policy import read,COUNT,FITTED,squared,training_metric
from calibration_probes import SETS,LENGTH,HOLD,name_for,simulate,noise,initial_state
from calibration_rollout import load,SPEC,sha

RAW_EXTRA="ordinary"
ADDED=tuple(f"option_{j}" for j in range(1,COUNT))+(RAW_EXTRA,)
TRAIN_POSES=16


def ordinary(job):
    from praxis_sim.config import from_dict,SimConfig
    from praxis_sim.env import SimEnv
    seed,cfg,tapes,dest=job
    task,scene=name_for(seed,"test")
    alt=2100+((seed-SETS["test"][0])//2)%TRAIN_POSES
    source=tapes/f"{task}-{alt}.npz"
    with np.load(source,allow_pickle=False) as f:
        a=np.column_stack([f["pose"][:LENGTH],f["grip"][:LENGTH]])
        original=str(f["original_sha"])
    assert a.shape==(LENGTH,13) and np.min(a[:,2])>.255 and alt!=scene
    commands=np.concatenate([a,np.repeat(a[-1:],HOLD,axis=0)])
    c=from_dict(SimConfig,cfg)
    c.task.name=task
    c.scene.assets_dir=os.environ["PRAXIS_SIM_CACHE"]
    config=c.env_config()
    config.render=False
    with SimEnv(config) as env:
        env.reset(alt)
        init=initial_state(env)
        data=[simulate(env,alt,commands,*regime(seed,key),init) for key in FAMILIES]
    trace=np.stack([r[0] for r in data])
    check=np.stack([r[1] for r in data])
    assert not check.any() and np.isfinite(trace).all()
    observation=1000.*(trace[:,-1,:2]-commands[-1,:2])+noise(seed)[1]
    final=dest/f"ordinary-{seed}.npz"
    with final.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(f,seed=seed,scene=alt,task=task,commands=commands,trace=trace,check=check,
            observation=observation,recording=original,code=sha(__file__))
    final.with_suffix(".partial").replace(final)
    return seed,task,alt


def train(root):
    """Build a development population without observing any test outcomes."""
    rows=[]
    for seed in SETS["develop"]:
        poses,observed,_=read(root,"develop",seed)
        for i,fam in enumerate(FITTED):
            b,radial=regime(seed,fam)
            assert not radial
            rows.append((b,noise(seed)[0],poses[1:],observed[1,i,1:]))
    return rows


def context_design(x,pop,g):
    """Condition on the requested first movement without knowing its result.

    Use a forward prediction for the first reading in each development world.
    The second reading is the corresponding simulated development observation.
    """
    expected=np.zeros(COUNT-1)
    for b,eps,poses,observed in pop:
        np.testing.assert_allclose(x[1:],poses)
        y0=np.einsum("ij,j->i",x[0],b)+eps
        state=update(prior(),x[0],y0)
        for j,(p,y) in enumerate(zip(poses,observed,strict=True)):
            expected[j]+=squared(update(state,p,y),b,g)
    return expected/len(pop)


def build(root,out):
    base=load(root/"cal-plan")
    g=training_metric(root)
    pop=train(root)
    shape=(len(SETS["test"]),len(FAMILIES),len(ADDED))
    beta=np.empty(shape+(6,))
    which=np.zeros(shape+(3,),int)
    which[:,:,:,1]=np.arange(1,len(ADDED)+1)
    which[:,:,:,2]=-1
    context=np.empty((len(SETS["test"]),COUNT-1))
    cache={}
    for i,seed in enumerate(SETS["test"]):
        x,support,_=read(root,"test",seed)
        k=x[0].tobytes()
        if k not in cache:cache[k]=context_design(x,pop,g)
        context[i]=cache[k]
        with np.load(out/f"ordinary-{seed}.npz",allow_pickle=False) as f:
            assert str(f["code"])==sha(__file__) and int(f["seed"])==seed
            x1=features(f["commands"][-1,:12])
            y1=f["observation"]
        for j in range(len(FAMILIES)):
            state=update(prior(),x[0],support[0,j,0])
            for k in range(1,COUNT):
                beta[i,j,k-1]=update(state,x[k],support[1,j,k]).estimate()
            beta[i,j,-1]=update(state,x1,y1[j]).estimate()
            # Every already-scored policy making one of these choices must
            # reconstruct exactly the same calibration state.
            for name in ("anchor_fixed","anchor_active","anchor_entropy","anchor_change",
                         "anchor_geometry","anchor_active_21"):
                m=base["methods"].index(name)
                k=base["probes"][i,j,m,1]
                if k>0:np.testing.assert_array_equal(beta[i,j,k-1],base["beta"][i,j,m])
    assert np.isfinite(beta).all()
    final=out/"alternatives.npz"
    if final.exists():raise FileExistsError(final)
    np.savez_compressed(final,beta=beta,methods=ADDED,probes=which,settings=SETS["test"],families=FAMILIES,
        context=context,spec=SPEC,code=sha(__file__))
    print(sha(final),np.bincount(1+context.argmin(-1),minlength=COUNT),flush=True)


if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("root",type=Path)
    q.add_argument("out",type=Path)
    q.add_argument("--workers",type=int,default=3)
    a=q.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    config=json.loads((a.root/"settings.json").read_text())["config"]
    jobs=[(s,config,a.root/"tapes",a.out) for s in SETS["test"]
          if not (a.out/f"ordinary-{s}.npz").is_file()]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for row in pool.map(ordinary,jobs):print(*row,flush=True)
    build(a.root,a.out)
