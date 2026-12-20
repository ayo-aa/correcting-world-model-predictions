"""Predict physical movement from saved, frozen Praxis proposal/forecast pairs.

Primary question: do predicted video, internal features and discrepancies
from prior calls add predictive value beyond commands, the current view and
past observations? Score the maximum displacement of a movable object at
0.8 seconds. Select settings using whole scenes from the training split.
Test outcomes never enter feature construction. Pilot scenes are unused.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import pdist,squareform
from sklearn.ensemble import ExtraTreesRegressor

from native_panel import load_data,motion

H=12
MOTION=5.0
# The modalities are physical commands C, current camera S, observed history H,
# imagined frames F, pooled internal representations T, and the last completed
# prediction error E. Lower-case letters refer to controls from a different trial.
VIEWS=("C","CS","CSH","CSF","CST","CSFT","CSHF","CSHT","CSHFT",
       "CSHFTE","CSHFTp","CSHfte","CSHFTe","CShFT")
REGULARIZATION=(.003,.03,.3,3.)
WEIGHTS=(.15,.6,1.5)
COMPARISONS=(
    ("CSHFTE","CSH"),       # Primary
    ("CSH","CS"),("CSFT","CS"),("CSHFT","CSFT"),("CSHFT","CSH"),
    ("CSHFTE","CSHFT"),("CSHFTE","CSHFTp"),("CSHFTE","CSHFTe"),
    ("CSHFTE","CSHfte"),("CSHFT","CShFT"),("CSHT","CSH"),("CSHF","CSH"),
    ("CSHFTE","trees_H"),("trees_FE","trees_H"),("trees_H","trees_C"),
    ("CSHFTE","trees_C"),("CSHFTE","C"),("CSFT","C"),("trees_FE","trees_C"),
)


def lag(p,x):
    """At a call boundary permit only the preceding call in this episode."""
    y=np.zeros_like(x)
    use=np.flatnonzero(p["call"]>0)
    assert np.all(p.group[use]==p.group[use-1])
    assert np.all(p["tick"][use-1]+p.horizon.max()<=p["tick"][use])
    y[use]=x[use-1]
    return y


def donor(p):
    """Match call number and task across scenes, using training folds as strata.

    The donor is fixed by an independent seed, with no matching on outcomes.
    If another episode never reaches that late a call, use its latest earlier
    call. Donors always come from another complete episode in the same fold.
    """
    rng=np.random.default_rng(692337)
    out=np.empty(len(p.group),int)
    index=np.arange(len(p.group))
    for part in np.unique(p.split):
        fold=p.seed%4 if part=="train" else np.zeros(len(index),int)
        for k in np.unique(fold[p.split==part]):
            for task in np.unique(p.task):
                subset=(p.split==part)&(fold==k)&(p.task==task)
                order=rng.permutation(np.unique(p.group[subset]))
                assert len(order)>1
                for source,dest in zip(order,np.roll(order,1)):
                    rows=index[p.group==source]
                    other=index[p.group==dest]
                    out[rows]=other[np.minimum(p["call"][rows],len(other)-1)]
    assert (p.group!=p.group[out]).all() and (p.split==p.split[out]).all()
    assert (p.task==p.task[out]).all()
    return out


def flatten(x):
    return np.asarray(x,dtype=np.float64).reshape(len(x),-1)


def summaries(diff):
    """Use changes measured in both the exterior and the wrist view."""
    out=[]
    for x in np.split(diff,2,axis=3):
        xx=np.abs(x)
        out.extend([xx.mean(axis=(2,3,4)),xx.std(axis=(2,3,4)),
                    (xx>15).mean(axis=(2,3,4)),xx.max(axis=(2,3,4))])
    return np.column_stack(out)


def context(p,h):
    """Include only evidence the recorded robot could access before execution."""
    n=len(p.group)
    on=p["hand0"].astype(float)
    u=p["commands"].astype(float)
    positions=u[:,:,:3]
    deltas=1000*(positions-on[:,None,:3])
    dpos=np.diff(deltas,axis=1,prepend=np.zeros((n,1,3)))
    length=np.linalg.norm(dpos,axis=2)
    gt=u[:,:,-1]
    dis=np.linalg.norm(deltas,axis=2)
    close=gt[:,:h]
    grip=on[:,7]
    now=np.column_stack([p.task=="stack_three_blocks",np.log1p(p["tick"]/21),
                         p["call"]==0,on[:,:3]*5,on[:,3:7],grip*4])
    trace=np.column_stack([flatten(deltas/50),flatten(u[:,:,3:12]),gt*3])
    proxy=np.column_stack([
        deltas[:,h-1]/50,dis[:,h-1]/50,length[:,:h].sum(1)/50,
        np.abs(dpos[:,:h]).sum(1)/50,grip*4,close.min(1)*3,close.max(1)*3,
        close.mean(1)*3,close[:,-1]*3,close[:,-1]-grip,dis[:,h-1]*grip/20,
        np.sum(length[:,:h]*close,axis=1)/20,deltas[:,:h,2].max(1)/50,
        deltas[:,:h,2].min(1)/50,on[:,2]*10])
    t=p.horizon
    motor_error=(p["hand"][:,:,:3]-positions[:,t-1])*1000
    finger_error=p["hand"][:,:,-1]-gt[:,t-1]
    completed=np.column_stack([flatten(motor_error.clip(-20,20)/4),
                   finger_error*5,p["hand"][:,:,-1]*3])
    start=p["start"].astype("f4")
    observed=p["observed"].astype("f4")-start[:,None]
    imagined=p["imagined"].astype("f4")-start[:,None]
    discrepancy=observed-imagined
    # No privileged hand or image measurement from the current command reaches the features.
    hist_command=lag(p,proxy)
    hist_tracking=lag(p,completed)
    vision=lag(p,observed)
    prev_prediction=lag(p,imagined)
    prev_error=lag(p,discrepancy)
    blocks={
       "C":[now,trace,proxy,proxy],
       "S":[start[:,:,:26],start[:,:,26:]],
       "H":[hist_command,hist_tracking,vision,summaries(vision)],
       "F":[imagined,summaries(imagined)],
       "T":[np.tanh(p["tap_mean"]),np.tanh(p["tap_change"])],
       "E":[prev_error,summaries(prev_error)],
       "p":[prev_prediction,summaries(prev_prediction)],
    }
    # A second learner has compact physical and RGB features only.
    def camera_features(im):
        # Pool 2-by-2 quadrants in each camera.
        return im.reshape(n,2,7,2,2,13,3).mean((2,5)).reshape(n,-1)
    simple=np.column_stack([now,proxy,gt[:,t-1],deltas[:,t-1].reshape(n,-1),
                            camera_features(start)])
    richer=np.column_stack([simple,hist_command,hist_tracking,summaries(vision)])
    enriched=np.column_stack([richer,summaries(imagined),summaries(prev_error)])
    return blocks,dict(trees_C=simple,trees_H=richer,trees_FE=enriched)


def distances(blocks):
    # Compute pairwise distances once. The scale estimate is fitted separately
    # on the training portion of each split, including during model selection.
    out={}
    for key,xs in blocks.items():
        cache={}
        ds=[]
        for x in xs:
            if id(x) not in cache:
                a=flatten(x)
                cache[id(x)]=squareform(pdist(a,"sqeuclidean"))
            ds.append(cache[id(x)])
        out[key]=ds
    return out


def kernels(d,tr,donors):
    result={}
    for key,ds in d.items():
        k=np.zeros_like(ds[0])
        for m in ds:
            a=m[np.ix_(tr,tr)]
            scale=np.median(a[a>0])
            if not np.isfinite(scale) or scale<=0:raise ValueError(key)
            k+=np.exp(-m/scale)/len(ds)
        result[key]=k
        if key in "HFTE":
            result[key.lower()]=k[np.ix_(donors,donors)]
    return result


def combine(ks,view,beta):
    # Add the selected modality and its interaction with the command kernel.
    c=ks["C"]
    if view=="C":
        return c
    z=c+.30*ks["S"]
    if "H" in view or "h" in view:
        k=ks["H" if "H" in view else "h"]
        z=z+.35*k+.15*k*c
    for letter in view[2:]:
        if letter in "Hh":
            continue
        z=z+beta*(.67*ks[letter]+.33*ks[letter]*c)
    return z/z[0,0]


def sample_weights(p,idx):
    n=np.bincount(p.group[idx])
    w=1/n[p.group[idx]]
    return w/w.mean()


def mean_episode(p,idx,x):
    return np.average(x,axis=0,weights=sample_weights(p,idx))


def fit_predict(kernel,p,tr,va,y,reg):
    k=kernel[np.ix_(tr,tr)].copy()
    avg=mean_episode(p,tr,y[tr])
    k.flat[::len(k)+1]+=reg/sample_weights(p,tr)
    coef=cho_solve(cho_factor(k,lower=True,check_finite=True),y[tr]-avg)
    out=avg+np.einsum("ij,jk->ik",kernel[np.ix_(va,tr)],coef)
    out[:,0]=np.maximum(out[:,0],0.)
    out[:,1]=out[:,1].clip(0.,1.)
    return out


def predict_trees(p,tr,va,y,features):
    preds={}
    for key,x in features.items():
        tree=ExtraTreesRegressor(n_estimators=160,max_features=.65,
                min_samples_leaf=3,random_state=92111,n_jobs=1)
        tree.fit(x[tr],y[tr]*[1,20],sample_weight=sample_weights(p,tr))
        preds[key]=tree.predict(x[va])/[1,20]
    return preds


def target(p,h):
    d=motion(p,h)["displacement"]
    return np.column_stack([d,d>MOTION])


def select(p,d,donors,features,h):
    y=target(p,h)
    train=p.split=="train"
    # Prevent any use of outcomes from the test or pilot split during fitting.
    y[~train]=np.nan
    scores={}
    cv={}
    for fold in range(4):
        tr=np.flatnonzero(train&(p.seed%4!=fold))
        va=np.flatnonzero(train&(p.seed%4==fold))
        assert set(p.seed[tr]).isdisjoint(p.seed[va])
        ks=kernels(d,tr,donors)
        for view in VIEWS:
            for weight in WEIGHTS if set(view)&set("FTft") else (0.,):
                kernel=combine(ks,view,weight)
                for reg in REGULARIZATION:
                    pred=fit_predict(kernel,p,tr,va,y,reg)
                    key=(view,weight,reg)
                    error=np.abs(pred[:,0]-y[va,0])
                    scores.setdefault(key,[]).append(float(mean_episode(p,va,error)))
                    if key not in cv:
                        cv[key]=np.full((len(y),2),np.nan)
                    cv[key][va]=pred
        for name,pred in predict_trees(p,tr,va,y,features).items():
            key=(name,0.,0.)
            scores.setdefault(key,[]).append(float(mean_episode(p,va,np.abs(pred[:,0]-y[va,0]))))
            if key not in cv:cv[key]=np.full((len(y),2),np.nan)
            cv[key][va]=pred
        print("Completed fold",fold,flush=True)
    best={}
    chosen={}
    # Hold the model settings fixed when changing the pairing for a negative control.
    matched={"CSHfte":"CSHFTE","CSHFTe":"CSHFTE","CSHFTp":"CSHFTE","CShFT":"CSHFT"}
    for key in sorted({k[0] for k in scores}):
        reference=matched.get(key,key)
        choice=min((k for k in scores if k[0]==reference),key=lambda k:np.mean(scores[k]))
        k=(key,*choice[1:])
        best[key]=dict(weight=k[1],regularization=k[2],error=float(np.mean(scores[k])),
                       fold_errors=scores[k])
        chosen[key]=cv[k][train]
        assert np.isfinite(chosen[key]).all()
        print(key,round(best[key]["error"],4),k[1:],flush=True)
    return best,chosen


def evaluate(p,d,donors,features,h,config):
    y=target(p,h)
    tr=np.flatnonzero(p.split=="train")
    va=np.flatnonzero(p.split=="eval")
    y[p.split!="train"]=np.nan
    ks=kernels(d,tr,donors)
    predictions={}
    for view in VIEWS:
        par=config[view]
        kernel=combine(ks,view,par["weight"])
        predictions[view]=fit_predict(kernel,p,tr,va,y,par["regularization"])
    predictions.update(predict_trees(p,tr,va,y,features))
    predictions["stationary"]=np.zeros((len(va),2))
    # A diagnostic assumes the object follows the commanded hand while closed.
    delta=np.linalg.norm(motion(p,h)["command_delta"][va],axis=-1)
    transfer=delta*p["hand0"][va,7]
    predictions["grip_proxy"]=np.column_stack((transfer,transfer>MOTION))
    return predictions

def uncertainty(seeds,values,repeats=20000):
    """Compute paired intervals, with one draw per scene ID across both tasks."""
    groups=np.unique(seeds)
    means=np.stack([values[seeds==s].mean(0) for s in groups])
    rng=np.random.default_rng(40123)
    samples=means[rng.integers(0,len(means),(repeats,len(means)))].mean(1)
    return [float(np.mean(means)),*np.quantile(samples,[.025,.975]).tolist()]


def report(p,ix,h,predictions,folder):
    y=target(p,h)[ix]
    g=p.group[ix]
    groups=np.unique(g)
    seed=np.array([p.meta[k]["scene"] for k in groups])
    task=np.array([p.meta[k]["task"] for k in groups])
    bygroup=lambda x:np.stack([np.mean(x[g==k],axis=0) for k in groups])
    losses={}
    for k,pred in predictions.items():
        assert np.isfinite(pred).all() and pred.shape==y.shape
        losses[k]=bygroup(np.column_stack([np.abs(pred[:,0]-y[:,0]),
                       (pred[:,1]-y[:,1])**2,pred[:,0]-y[:,0],
                       ((pred[:,1]>=.5)==y[:,1])]))
    rows={}
    for label in ["all",*np.unique(task)]:
        use=task==label if label!="all" else np.ones(len(groups),bool)
        results={k:dict(zip(("mae_mm","brier","bias_mm","accuracy"),v[use].mean(0)))
                 for k,v in losses.items()}
        paired={}
        for a,b in COMPARISONS:
            diff=losses[a][use]-losses[b][use]
            paired[a+"-"+b]=dict(mae_mm=uncertainty(seed[use],diff[:,0]),
                           brier=uncertainty(seed[use],diff[:,1]),
                           episodes_improved=int(np.sum(diff[:,0]<0)))
        rows[label]=dict(n_episodes=int(use.sum()),by_method=results,paired=paired,
                       average_motion_mm=float(bygroup(y)[use,0].mean()),
                       frequency=float(bygroup(y)[use,1].mean()))
    with (folder/"per_episode.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["task","seed","horizon","calls","method","mae_mm","brier","bias_mm","accuracy"])
        for j,k in enumerate(groups):
            for name,v in losses.items():
                w.writerow([task[j],seed[j],h,int((g==k).sum()),name,*v[j]])
    np.savez_compressed(folder/"predictions.npz",index=ix,scene=p.seed[ix],group=g,truth=y,**predictions)
    (folder/"results.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
    for label,r in rows.items():
        print(label,"primary",r["paired"]["CSHFTE-CSH"],flush=True)


def digest(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part",choices=["select","eval"])
    parser.add_argument("data",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--frozen",type=Path)
    parser.add_argument("--horizon",type=int,default=H)
    a=parser.parse_args()
    t0=time.monotonic()
    p=load_data(a.data)
    h=a.horizon
    p.index(h)
    code={Path(s).name:digest(s) for s in [__file__,Path(__file__).with_name("native_panel.py"),
          a.data/"audit.json"]}
    blocks,features=context(p,h)
    donors=donor(p)
    d=distances(blocks)
    print("Computed distances",round(time.monotonic()-t0,2),flush=True)
    a.out.mkdir(parents=True,exist_ok=False)
    if a.part=="select":
        cfg,pred=select(p,d,donors,features,h)
        config=dict(files=code,h=h,settings=cfg,primary=COMPARISONS[0])
        (a.out/"frozen.json").write_text(json.dumps(config,indent=2,allow_nan=False)+"\n")
        report(p,np.flatnonzero(p.split=="train"),h,pred,a.out)
    else:
        config=json.loads(a.frozen.read_text())
        if config["files"]!=code or config["h"]!=h:
            raise RuntimeError("Training configuration does not match code and data")
        pred=evaluate(p,d,donors,features,h,config["settings"])
        report(p,np.flatnonzero(p.split=="eval"),h,pred,a.out)
    print("Done",a.part,h,round(time.monotonic()-t0,2),flush=True)


if __name__=="__main__":
    main()
