"""Use an object-to-tool motion coefficient to correct the predicted action effect.

Counterfactual motions come from the same nominal physics as the original
H100 commands. Each decision's support is its recorded execution. Images and
robot measurements come from the actual recording. Alternative actions and
object positions for evaluation come from the restored-state CPU experiment.
The fit excludes the evaluated task and every evaluation seed in its fold.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from sklearn.ensemble import ExtraTreesRegressor

from arm_branches import BASE,PROBES,HORIZONS
from arm_data import prepare
from arm_learning import delta
from arm_protocol import INTERACTION
from cross_task_readout import folds,matches
from online_feedback import sensors,PINCH
from native_readout import uncertainty
from image_tracks import project,read_colors
from tracker_analysis import read_points
from surface_analysis import sha

SEEDS=(10249,357924)
SG=(0.,.5,2.,8.,32.,128.)
MODELS=("prior","prior_video","experience","experience_video","residual","wrong",
        "free","free_video")
CONTRASTS=(("prior","experience"),("prior_video","experience_video"),
 ("experience","experience_video"),("wrong","experience_video"),
 ("experience_video","residual"),("free","experience"),("free_video","experience_video"),
 ("raw_observed","experience"),("raw_observed","experience_video"),
 ("raw_observed","fusion"),("fusion_geometric","fusion"),
 ("fusion_wrong","fusion"),("zero","raw_video"),("zero","raw_observed"),
 ("prior","prior_video"),("geometric","raw_video"),("geometry_update","experience_video"))


def tool(rows):
    """Position of the pinch point, using the same flange frame as Praxis."""
    return rows[...,:3]+PINCH*rows[...,3:12].reshape(*rows.shape[:-1],3,3)[...,:,2]


def measured(rows):
    R=Rotation.from_quat(rows[:,3:7],scalar_first=True).as_matrix()
    return rows[:,:3]+PINCH*R[:,:,2]


def coefficient(obj,arm,prior=0.,weight=0.,valid=None):
    """Bound the fraction of projected tool motion carried by each object."""
    if valid is None:valid=np.ones(obj.shape[:2],bool)
    cross=np.einsum("nod,nd->no",obj,arm)*valid
    scale=np.square(arm).sum(1,keepdims=True)*valid
    return np.clip((cross+weight*prior)/(scale+weight+.5),0.,1.)


def design(table,folder,reader):
    p,h=table.p,table.h
    obs,future=(read_points if reader=="point" else read_colors)(p,folder/"colors")
    nominal,actual,pre,ok,mask,phi,x=sensors(p,h,obs,future,0)
    np.testing.assert_array_equal(table.mask,mask)
    src=table.arm[:,:,(h-1)]
    q=tool(src)
    requested=q[:,0]
    start=measured(p["hand0"])
    end=measured(p["hand"][:,p.index(h)])
    observed=project(end)-project(start)
    expected=project(requested)-project(start)
    video=coefficient(nominal,expected,valid=pre)
    seen=coefficient(actual,observed,valid=ok)
    # The terminal grip and camera distance supply a simple rigid-grasp prior.
    fields=x["cmd"][:,:,-20:-12]
    assert fields.shape[-1]==8
    np.testing.assert_allclose(fields[...,1],np.broadcast_to(
          p["commands"][:,h-1,-1,None].clip(0,1),fields.shape[:2]),atol=1.e-6)
    geom=np.clip(1.-fields[...,5]/22.,0.,1.)*fields[...,1]*pre
    arm_changes=delta(q[:,len(PROBES):])*1000.
    target=delta(np.moveaxis(table.y[:,BASE],1,2))
    # A single scalar per object controls all four opposed action pairs.
    numerator=np.einsum("nocd,ncd->no",target,arm_changes)
    denom=np.square(arm_changes).sum((1,2))[:,None]
    label=(numerator/denom.clip(1.e-6)).clip(0.,1.)
    assert target.shape==(len(p.group),3,4,3) and (denom>0.).all()
    def shared(z):
        return np.broadcast_to(z[:,None],(len(z),3,z.shape[1]))
    prior=np.concatenate([x["history"],geom[...,None],shared(expected)],axis=-1)
    forecast=np.concatenate([x["video"][...,-5:],video[...,None]],axis=-1)
    feedback=np.concatenate([actual,ok[...,None],seen[...,None],shared(observed),
        shared(p["hand"][:,p.index(h)]),shared(end-start)],axis=-1)
    discrepancy=np.where(ok[...,None],actual-nominal,0.)
    return dict(prior=prior,forecast=forecast,feedback=feedback,residual=discrepancy,
                actual=actual,ok=ok,observed=observed,raw_video=video,raw_observed=seen,
                geometric=geom,scale=arm_changes,label=label,truth=target,mask=mask)


def blend(d,prior,lam):
    return coefficient(d["actual"],d["observed"],prior,lam,d["ok"])


def loss(y,pred,mask):
    dist=np.linalg.norm(y-pred,axis=-1)
    return (dist*mask[...,None]).sum(1)/mask.sum(1,keepdims=True)


def scale_by(d,k):
    return d["scale"][:,None]*k[:,:,None,None]


def episode_mean(p,sel,z):
    g=p.group[sel]
    return np.asarray([z[sel][g==i].mean() for i in np.unique(g)])


def regressor(x,y,t,v,group,seed):
    rows=np.where(t)[0]
    weight=1./np.bincount(group[rows])[group[rows]]
    model=ExtraTreesRegressor(n_estimators=72,min_samples_leaf=5,max_features=.65,
                            random_state=seed,n_jobs=1)
    model.fit(x[t],y[t],sample_weight=weight/weight.mean())
    return model.predict(x[v])


def fit(table,d):
    p=table.p
    mask=d["mask"]
    f=folds(p)
    operators={k:np.zeros_like(d["truth"]) for k in MODELS}
    coefficients={k:d[k].copy() for k in ("raw_video","raw_observed","geometric")}
    coefficients["zero"]=np.zeros_like(d["label"])
    coefficients["retrospective"]=d["label"]
    coefficients["geometry_update"]=blend(d,d["geometric"],2.)
    for rule in ("fusion","fusion_geometric","fusion_wrong"):
        coefficients[rule]=np.zeros_like(d["label"])
    selected=[]
    alltruth=d["truth"].reshape(*mask.shape,12)
    for fold in range(5):
        for task in np.unique(p.task):
            tr=(f>=0)&(f!=fold)&(p.task!=task)
            ev=(f==fold)&(p.task==task)
            assert set(p.seed[tr]).isdisjoint(p.seed[ev])
            assert set(p.task[tr]).isdisjoint(p.task[ev])
            swap=np.arange(len(f))
            for rows in (tr,ev):swap[rows]=matches(p,tr,np.flatnonzero(rows))
            for key,prior in [("fusion",d["raw_video"]),("fusion_geometric",d["geometric"]),
                              ("fusion_wrong",d["raw_video"][swap])]:
                estimates=[blend(d,prior,weight) for weight in SG]
                def risk(k):
                    errors=loss(d["truth"][tr],scale_by(d,k)[tr],mask[tr]).mean(1)
                    g=p.group[tr]
                    return np.mean([errors[g==i].mean() for i in np.unique(g)])
                j=int(np.argmin([risk(beta) for beta in estimates]))
                selected.append((fold,str(task),key,SG[j]))
                coefficients[key][ev]=estimates[j][ev]
            base=d["prior"]
            before=np.concatenate([base,d["forecast"]],axis=-1)
            after=np.concatenate([base,d["feedback"]],axis=-1)
            with_video=np.concatenate([after,d["forecast"]],axis=-1)
            features=dict(prior=base,prior_video=before,experience=after,experience_video=with_video,
                 residual=np.concatenate([with_video,d["residual"]],axis=-1),
                 wrong=np.concatenate([after,d["forecast"][swap]],axis=-1),
                 free=after,free_video=with_video)
            valid=ev[:,None]&mask
            training=tr[:,None]&mask
            i=np.where(valid)[0]
            for key,x in features.items():
                free=key.startswith("free")
                y=alltruth if free else d["label"]
                result=np.mean([regressor(x,y,training,valid,p.group,seed) for seed in SEEDS],axis=0)
                operators[key][valid]=result.reshape(-1,4,3) if free else result[:,None,None]*d["scale"][i]
        print("Fitted fold",fold,flush=True)
    operators.update({name:scale_by(d,v) for name,v in coefficients.items()})
    errors={k:loss(d["truth"],z,mask) for k,z in operators.items()}
    assert all(z.shape==(len(p.group),4) and np.isfinite(z).all() for z in errors.values())
    return f,errors,operators,selected


def report(p,fold,errors):
    groups=np.unique(p.group[fold>=0])
    task=np.array([p.meta[g]["task"] for g in groups])
    seed=np.array([p.meta[g]["scene"] for g in groups])
    result={}
    for name,sl in [("all",slice(None)),("spatial",slice(0,3)),("timing",slice(3,4))]:
        vals={k:episode_mean(p,fold>=0,v[:,sl]) for k,v in errors.items()}
        result[name]={}
        for key in ("all",*np.unique(task)):
            sel=np.ones_like(task,bool) if key=="all" else task==key
            def row(z):
                return dict(interval=uncertainty(seed[sel],z[sel]),wins=int((z[sel]>0).sum()),
                            losses=int((z[sel]<0).sum()))
            result[name][key]=dict(episodes=int(sel.sum()),
                    mean={k:float(v[sel].mean()) for k,v in vals.items()},
                    gains={a+"-to-"+b:row(vals[a]-vals[b]) for a,b in CONTRASTS},
                    interaction=row(sum(vals[k]*v for k,v in INTERACTION.items())))
    return result


def run(args):
    root,out,h,reader=args
    dest=out/f"{reader}-{h}"
    if (dest/"summary.json").is_file():return dest.name+" cached"
    data=prepare(root,h)
    d=design(data,root,reader)
    fold,cost,pred,choice=fit(data,d)
    result=report(data.p,fold,cost)
    result["prior_weight"]=choice
    ev=np.flatnonzero(fold>=0)
    assert len(ev)==1273
    dest.mkdir(exist_ok=True)
    np.savez_compressed(dest/"sample.npz",ix=ev,fold=fold[ev],mask=d["mask"][ev],
            truth=d["truth"][ev],shift=d["scale"][ev],
            **{k:v[ev] for k,v in pred.items()})
    (dest/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(h,reader,{k:round(v,4) for k,v in result["all"]["all"]["mean"].items()},flush=True)
    return dest.name


def main():
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("root",type=Path)
    q.add_argument("out",type=Path)
    q.add_argument("--readers",nargs="+",default=["color","point"],choices=("color","point"))
    q.add_argument("--h",type=int,nargs="+",default=[12,3,6,18],choices=HORIZONS)
    q.add_argument("--workers",type=int,default=2)
    q.add_argument("--plan",action="store_true")
    a=q.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    spec=a.out/"spec.json"
    cfg=dict(primary_horizon=12,primary_sensor="point",secondary_sensor="color",
             primary_contrast="experience_video versus experience",
             intervention="estimate a common scaling of the four changes in target tool position",
             sample="nominal physics, actual H100 sensor stream, leave one task and eight seeds out per fold",
             seeds=list(SEEDS),prior_grid=list(SG),
             source={n:sha(Path(__file__).with_name(n)) for n in
                 ("arm_coupling.py","arm_data.py","online_feedback.py","tracker_analysis.py")})
    if spec.exists():
        if cfg!=json.loads(spec.read_text()):raise ValueError("Specification mismatch")
    else:spec.write_text(json.dumps(cfg,indent=2)+"\n")
    print(sha(spec),flush=True)
    if a.plan:return
    runs=[(a.root,a.out,h,reader) for h in a.h for reader in a.readers]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for key in pool.map(run,runs):print(key,flush=True)


if __name__=="__main__":main()
