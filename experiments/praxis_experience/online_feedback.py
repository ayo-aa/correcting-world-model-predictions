"""Causal adaptation of the 2D motion readout across Praxis calls.

The error signal comes only from images. One update occurs after a scored
window completes. Unmeasured tails of the 21- or 24-command chunks do not
enter the feedback state. Both methods operate on relative image motion.

The feedback state adapts the recurrence in Feedback World Model, Eqs. 9-11.
The least-squares rule takes inspiration from MRAS-WM and uses the geometry
of these clips. Neither intervention changes the native generator or weights.
"""
from __future__ import annotations

import json
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from sklearn.ensemble import ExtraTreesRegressor

from image_tracks import project, labels, read_colors, between, summary
from native_panel import load_data
from native_readout import donor, lag, digest
from color_evidence import TRACK_TIMES

GAINS=(.01,.05,.1,.25,.5,1.)
# Candidate prior variances for the residual model coefficients.
SCALES=(.0001,.001,.01,.1,1.,10.)
FORGET=(1.,.8)
PINCH=.1558


def projected_tool(p):
    # The source simulator uses the flange as TCP and zero base offset.
    # Yaw about the tool axis leaves column 3 unchanged.
    q=p["hand0"].astype(float)
    start=q[:,:3]+PINCH*Rotation.from_quat(q[:,3:7],scalar_first=True).as_matrix()[:,:,2]
    command=p["commands"].astype(float)
    pos=command[:,:,:3]+PINCH*command[:,:,3:12].reshape(*command.shape[:2],3,3)[:,:,:,2]
    return project(np.concatenate((start[:,None],pos),axis=1))


def sensors(p,h,real,dream,profile):
    """Build one object-level table from camera measurements and commands."""
    point=projected_tool(p)[:,:h+1]
    i=TRACK_TIMES.index(h)
    start=real[:,0,profile,0]
    end=real[:,i,profile,0]
    forecast=between(dream[:,0,profile,0],dream[:,i,profile,0])
    actual=between(start,end)
    # Which colors are objects is fixed by the task, independent of label data.
    mask=np.tile([False,False,True],(len(p.group),1))
    mask[p.task=="stack_three_blocks"]=True
    pre=mask & (start[...,0]>0)
    can_update=pre & (actual[...,0]>0)
    dist=np.linalg.norm(point[:,:,None]-start[:,None,:,1:3],axis=-1)
    pos=np.diff(point,axis=1)
    grip=np.column_stack((p["hand0"][:,7],p["commands"][:,:h,-1])).clip(0.,1.)
    proximity=np.maximum(1.-dist/22.,0.)*pre[:,None]
    coeff=proximity[:,1:]*grip[:,1:,None]
    drag=np.einsum("ntc,ntd->ncd",coeff,pos)
    approach=(point[:,-1]-point[:,0])[:,None]*proximity.max(1)[...,None]
    nominal=np.where(pre[...,None],forecast[...,1:3],0.)
    def expand(v):
        return np.broadcast_to(v[:,None],pre.shape)
    # The MRAS-style model shares a few coefficients across objects and calls.
    # The two output coordinates have their own regression intercepts.
    pressure=coeff.max(1)
    contact=proximity.max(1)
    bend=grip[:,-1]-grip[:,0]
    geometric=np.concatenate([drag/10,approach/12,contact[...,None],pressure[...,None],
                              (pressure*expand(bend))[...,None]],axis=-1)
    residual_features=np.concatenate((np.ones(pre.shape+(1,)),geometric,
                                  nominal/12,nominal*pressure[...,None]/12),axis=-1)
    common=np.stack([expand(grip[:,0]),expand(grip[:,-1]),expand(grip.max(1)),
                        expand(bend),dist[:,0],dist[:,-1],dist.min(1),pre.astype(float)],axis=-1)
    commands=np.column_stack((p["hand0"],point[:,0],point[:,-1]-point[:,0],grip.mean(1),
                            np.abs(pos).sum(1),p["commands"][:,h-1,:3],p["tick"]))
    state=np.broadcast_to(commands[:,None],(*start.shape[:2],commands.shape[1]))
    shared=np.concatenate((state,common,geometric,start[...,1:6]),axis=-1)
    past=lag(p,np.concatenate([actual,common],axis=-1))
    rich=np.concatenate((shared,past,forecast),axis=-1)
    discrepancy=lag(p,np.where(can_update[...,None],actual[...,1:3]-nominal,0.))
    features=dict(cmd=shared,history=np.concatenate((shared,past),axis=-1),
                  video=rich,feedback=np.concatenate((rich,discrepancy),axis=-1))
    return nominal,actual[...,1:3],pre,can_update,mask,residual_features,features


def feedback(groups,base,observed,can_update,gain):
    """Apply the current error state before updating it with a new residual."""
    err=np.zeros_like(base[0])
    y=np.empty_like(base)
    for i,g in enumerate(groups):
        if i==0 or groups[i-1]!=g:
            err.fill(0)
        y[i]=base[i]+gain*err
        changed=observed[i]-y[i]
        err+=np.where(can_update[i,:,None],changed,0.)
    return y


def rls(groups,base,observed,can_update,x,scale,forget):
    """Rank-one recursive ridge updates. Predict all objects before observing."""
    dim=x.shape[-1]
    y=np.empty_like(base)
    for i,g in enumerate(groups):
        if i==0 or groups[i-1]!=g:
            inverse=np.eye(dim)*scale
            parameter=np.zeros((dim,2))
        y[i]=base[i]+np.einsum("ij,jk->ik",x[i],parameter)
        inverse/=forget
        for k in np.flatnonzero(can_update[i]):
            v=x[i,k]
            px=inverse@v
            update=px/(1.+v@px)
            residual=observed[i,k]-base[i,k]-v@parameter
            parameter+=np.outer(update,residual)
            inverse-=np.outer(update,px)
    return y


def trees(x,y,tr,ev,can,groups):
    # Supervise with measured image tracks. Match the total training weight
    # assigned to each episode, regardless of object count or clip count.
    keep=can & tr[:,None]
    ids=np.where(keep)[0]
    weight=1/np.bincount(groups[ids])[groups[ids]]
    model=ExtraTreesRegressor(n_estimators=112,min_samples_leaf=4,max_features=.65,
                              random_state=312106,n_jobs=1)
    model.fit(x[keep],y[keep],sample_weight=weight/weight.mean())
    return model.predict(x[ev].reshape(-1,x.shape[-1])).reshape(len(ev),3,2)


def loss(y,target,keep):
    d=np.linalg.norm(y-target,axis=-1)
    return (d*keep).sum(1)/keep.sum(1).clip(1)


def choose(p,base,obs,can,f):
    """Choose settings by measured image motion on training scenes only."""
    k=p.split=="train"
    y=obs[k]
    labels=p.group[k]
    w=can[k]
    prior=base[k]
    def cost(pred):
        z=loss(pred,y,w)
        return float(np.mean([z[(labels==g)&w.any(-1)].mean() for g in np.unique(labels)]))
    feedback_grid=[(cost(feedback(labels,prior,y,w,g)),g) for g in GAINS]
    rls_grid=[(cost(rls(labels,prior,y,w,f[k],s,t)),s,t) for s in SCALES for t in FORGET]
    return dict(frozen=cost(prior),feedback=min(feedback_grid),rls=min(rls_grid),
                feedback_grid=feedback_grid,rls_grid=rls_grid)


def run(p,real,dream,h,profile,out):
    base,obs,pre,can,mask,r,features=sensors(p,h,real,dream,profile)
    cfg=choose(p,base,obs,can,r)
    g=cfg["feedback"][1]
    s,t=cfg["rls"][1:]
    ev=np.flatnonzero(p.split=="eval")
    tr=p.split=="train"
    methods=dict(frozen=base[ev],zero=np.zeros_like(base[ev]),
                 feedback_rule=feedback(p.group,base,obs,can,g)[ev],
                 previous_error=feedback(p.group,base,obs,can,1.)[ev],
                 rls=rls(p.group,base,obs,can,r,s,t)[ev])
    other=donor(p)
    wrong=obs[other]-base[other]+base
    methods["rls_wrong"]=rls(p.group,base,wrong,can[other],r,s,t)[ev]
    for name,x in features.items():
        methods[name]=trees(x,obs,tr,ev,can,p.group)
    methods["video_wrong"]=trees(np.concatenate([features["history"],features["video"][other,:,-5:]],axis=-1),
                                   obs,tr,ev,can,p.group)
    # Only here does the scorer open the simulator endpoint labels.
    observed,_,target=labels(p,h)
    np.testing.assert_array_equal(observed,mask)
    y=target[ev]
    losses={k:loss(v,y,mask[ev]) for k,v in methods.items()}
    comparisons=[(a,"frozen") for a in ("feedback_rule","previous_error","rls","video","history","zero")]
    comparisons+=[("rls","rls_wrong"),("feedback","video"),("video","history"),("video","video_wrong"),
                    ("history","cmd")]
    results,means=summary(p,ev,losses,comparisons)
    out.mkdir(parents=True,exist_ok=False)
    code={name:digest(Path(__file__).with_name(name)) for name in
          ("online_feedback.py","image_tracks.py","native_readout.py","native_panel.py")}
    (out/"summary.json").write_text(json.dumps(dict(results=results,training=cfg,code=code,
             h=h,profile=profile),indent=2,allow_nan=False)+"\n")
    np.savez_compressed(out/"predictions.npz",index=ev,truth=y,mask=mask[ev],observations=obs[ev],
               visible=can[ev],start_visible=pre[ev],group=p.group[ev],**methods)
    np.savez_compressed(out/"episode.npz",**means)
    print(h,profile,"gain",g,"rls",s,t,{k:round(v,4) for k,v in results["all"]["measures"].items()},
          flush=True)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("root",type=Path)
    a.add_argument("output",type=Path)
    a.add_argument("--horizons",type=int,nargs="+",default=[12,18,3,6])
    args=a.parse_args()
    p=load_data(args.root/"audit")
    obs,dream=read_colors(p,args.root/"colors")
    for h in args.horizons:
        for profile in range(2):
            run(p,obs,dream,h,profile,args.output/f"h{h}-profile{profile}")


if __name__=="__main__":
    main()
