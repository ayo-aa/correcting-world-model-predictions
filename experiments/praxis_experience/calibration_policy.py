"""Select a movement, update a physical memory, then specify an inverse command map.

Three designs answer separate questions. The first begins with one real H100
proposal and adds a movement from the calibration set. The second can choose
both movements before any interaction. The third adds two movements after the
original proposal. All design choices use only the development worlds and a
reference distribution of training-task poses. The radial setting has zero
weight in development. A callback supplies exactly one reading per request.
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
from calibration_map import features,FAMILIES,regime
from calibration_belief import prior,metric,score,disagreement,entropy_gain_approx,update,NOISE,ORDER
from calibration_probes import SETS,POSES,noise,name_for
from native_panel import load_data
from surface_analysis import sha

FITTED=FAMILIES[:-1]
COUNT=1+len(POSES)
METHODS=("raw","constant","single","repeat","anchor_fixed","anchor_geometry","anchor_linear",
         "anchor_change","anchor_entropy","anchor_active","pair_fixed","pair_linear","pair_active",
         "three_fixed","three_active","oracle")
SOURCES=("calibration_map.py","calibration_probes.py","calibration_belief.py","calibration_policy.py")
MAIN=("anchor_active","anchor_fixed")
THRESHOLDS=(.05,.5,1.,2.,5.)
TARGETS=tuple(range(12200,12232))
assert len(TARGETS)==len(SETS["test"])


@dataclass(frozen=True)
class Design:
    metric:np.ndarray
    fixed:int
    pair:tuple
    three:tuple


@dataclass(frozen=True)
class Outcome:
    beta:np.ndarray
    probes:tuple
    forecast_risk:float
    probability:np.ndarray


def training_metric(root):
    """Each training episode contributes equally to future pose risk."""
    p=load_data(root/"audit")
    keep=p.split=="train"
    groups=np.unique(p.group[keep])
    assert len(groups)==64
    values=[]
    for g in groups:
        u=p["commands"][p.group==g,:,:12].reshape(-1,12)
        values.append(metric(features(u)))
    return np.mean(values,axis=0)


def read(root,mode,seed):
    task,src=name_for(seed,mode)
    folder="cal-dev" if mode=="develop" else "cal-test"
    name=root/folder/f"probe-{seed}.npz"
    with np.load(name,allow_pickle=False) as f:
        for k,v in (("families",FAMILIES),("mode",mode),("seed",seed),("task",task),("scene",src),
                ("code",sha(Path(__file__).with_name("calibration_probes.py"))),
                ("map_sha",sha(Path(__file__).with_name("calibration_map.py"))),
                ("noise",noise(seed))):
            np.testing.assert_array_equal(f[k],v)
        with np.load(root/"tapes"/f"{task}-{src}.npz",allow_pickle=False) as tape:
            np.testing.assert_array_equal(f["source"],tape["original_sha"])
            np.testing.assert_array_equal(f["motion"][0,:18,:12],tape["pose"][:18])
        x=features(f["motion"][:,-1,:12])
        n=len(FITTED) if mode=="develop" else len(FAMILIES)
        y=f["residual"][:n]
        if np.any(f["flags"][:n]):raise ValueError("Infeasible calibration motion")
        assert np.isfinite(y).all() and y.shape==(n,COUNT,2)
        measurements=y[None]+f["noise"][:,None,None,:]
    return x,measurements,sha(name)


def squared(b,truth,g):
    delta=b.estimate()-truth
    return float(np.einsum("i,ij,j->",delta,g,delta))


def design(root):
    """Optimize fixed sequences on all development settings with equal weights."""
    g=training_metric(root)
    pairs=np.zeros((COUNT,COUNT))
    triples=np.zeros_like(pairs)
    for seed in SETS["develop"]:
        x,t,_=read(root,"develop",seed)
        for h,key in enumerate(FITTED):
            truth,rad=regime(seed,key)
            assert not rad
            first=[update(prior(),q,t[0,h,j]) for j,q in enumerate(x)]
            for i,q in enumerate(x):
                b2=update(first[0],q,t[1,h,i])
                for j,p in enumerate(x):
                    pairs[i,j]+=squared(update(first[i],p,t[1,h,j]),truth,g)
                    triples[i,j]+=squared(update(b2,p,t[2,h,j]),truth,g)
    n=len(SETS["develop"])*len(FITTED)
    pairs/=n;triples/=n
    def best(a):
        return tuple(map(int,np.unravel_index(np.argmin(a),a.shape)))
    return Design(g,int(pairs[0].argmin()),best(pairs),best(triples)),pairs,triples


def choose_probe(b,x,g,strategy="risk",order=ORDER,std=NOISE):
    if strategy=="change":return int(np.argmax(disagreement(b,x)))
    if strategy=="entropy":return int(np.argmax(entropy_gain_approx(b,x,std)))
    if strategy!="risk":raise KeyError(strategy)
    return int(np.argmin(score(b,x,g,std,order)))


def path(method):
    if method=="raw":return ()
    if method in ("constant","single"):return (0,)
    if method=="repeat":return (0,0)
    if method.startswith("anchor_"):return (0,method.split("_")[1])
    if method.startswith("pair_"):return ("pair_first",method.split("_")[1])
    if method.startswith("three_"):return (0,method.split("_")[1],method.split("_")[1])
    raise KeyError(method)


def run(method,x,observe,design,order=ORDER,std=NOISE):
    """The estimator can request readings only via observe, which charges one trial."""
    if method not in METHODS or method=="oracle":raise ValueError("Unknown operational method")
    p=path(method)
    linear=method in ("anchor_linear","pair_linear")
    b=prior(linear)
    probes=[]
    # A covariance-only rule adapts to the requested pose, ignoring its outcome.
    geometric=prior(True) if method=="anchor_geometry" else None
    for j,step in enumerate(p):
        if isinstance(step,int):k=step
        elif step=="pair_first":k=design.pair[0]
        elif step in ("fixed","linear"):
            if method.startswith("pair_"):k=design.pair[1]
            elif method.startswith("three_"):k=design.three[j-1]
            else:k=design.fixed
        elif step=="geometry":
            k=choose_probe(geometric,x,design.metric,order=order,std=std)
        elif step in ("active","change","entropy"):
            strategy="risk" if step=="active" else step
            k=choose_probe(b,x,design.metric,strategy,order,std)
        else:raise ValueError(step)
        probes.append(k)
        y=observe(k)
        b=update(b,x[k],y,std)
        if geometric is not None:
            geometric=update(geometric,x[k],np.zeros(2),std)
    beta=b.estimate()
    if method=="constant":beta=np.r_[y,np.zeros(4)]
    return Outcome(beta,tuple(probes),b.risk(design.metric),b.probability.copy())


def check_one(method,x,readings,d,order=ORDER,std=NOISE):
    requests=[]
    def observe(k):
        if len(requests)>=3:raise ValueError("Exceeded the number of measurements")
        requests.append(k)
        return readings[len(requests)-1,k].copy()
    out=run(method,x,observe,d,order,std)
    assert tuple(requests)==out.probes and len(requests)==len(path(method))
    return out


def evaluate(root,d,order=ORDER,std=NOISE):
    shape=(len(SETS["test"]),len(FAMILIES),len(METHODS))
    beta=np.zeros(shape+(6,),float)
    probes=np.full(shape+(3,),-1,int)
    posterior=np.zeros(shape+(5,),float)
    risk=np.zeros(shape)
    provenance=[]
    for i,seed in enumerate(SETS["test"]):
        x,readings,digest=read(root,"test",seed)
        provenance.append(digest)
        for f,key in enumerate(FAMILIES):
            for m,method in enumerate(METHODS):
                if method=="oracle":
                    beta[i,f,m]=regime(seed,key)[0]
                    continue
                res=check_one(method,x,readings[:,f],d,order,std)
                beta[i,f,m]=res.beta
                probes[i,f,m,:len(res.probes)]=res.probes
                if len(res.probability)>1:posterior[i,f,m]=res.probability
                risk[i,f,m]=res.forecast_risk
    assert np.isfinite(beta).all()
    return dict(beta=beta,probes=probes,risk=risk,posterior=posterior,
       sources=provenance,methods=METHODS,families=FAMILIES,settings=SETS["test"],targets=TARGETS)


def plan(root,out):
    out.mkdir(exist_ok=True,parents=True)
    source={s:sha(Path(__file__).with_name(s)) for s in SOURCES}
    spec=out/"design.json"
    if spec.exists():
        cfg=json.loads(spec.read_text())
        if source!=cfg["code"]:raise ValueError("Design hash mismatch")
        return Design(np.array(cfg["metric"]),cfg["fixed"],tuple(cfg["pair"]),tuple(cfg["three"]))
    d,pairs,triples=design(root)
    cfg=dict(code=source,metric=d.metric.tolist(),fixed=d.fixed,pair=d.pair,three=d.three,
       development=len(FITTED)*len(SETS["develop"]),methods=METHODS,families=FAMILIES,
       settings=SETS["test"],targets=TARGETS,main=MAIN,order=ORDER,std=NOISE,
       primary_task_set="16 tasks excluding the two that supplied original Praxis actions",
       primary_conditions=["base","reach","wrist","mixed"],primary_outcome="latched success by native limit",
       additional=["normal for retention","radial for misspecification","matched open loop H100 tapes"],
       uncertainty="resample the 32 settings with all their tasks and conditions paired",
       pair_matrix=pairs.tolist(),triple_matrix=triples.tolist())
    spec.write_text(json.dumps(cfg,indent=2,allow_nan=False)+"\n")
    return d


if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("root",type=Path)
    q.add_argument("out",type=Path)
    q.add_argument("--plan",action="store_true")
    q.add_argument("--order",type=int,default=ORDER)
    a=q.parse_args()
    d=plan(a.root,a.out)
    print("Frozen design",sha(a.out/"design.json"),d.fixed,d.pair,d.three,flush=True)
    if not a.plan:
        result=evaluate(a.root,d,a.order)
        dest=a.out/f"memory-{a.order}.npz"
        if dest.exists():raise FileExistsError(dest)
        np.savez_compressed(dest,**result,order=a.order,spec=sha(a.out/"design.json"))
        print(dest,sha(dest),flush=True)
