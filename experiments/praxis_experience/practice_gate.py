"""Estimate the value of one more measurement from a single completed arm movement.

The motor observer is frozen. A shallow regression tree ensemble learns how
much the optional movement reduces error on the two later fitting tasks.
At deployment the gate consumes only the first command and response window.
"""
from __future__ import annotations
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
import torch

from collect_response import sha
from joint_identify import predict
from joint_response import require
import joint_model as observer
import practice_data as data

HERE=Path(__file__).resolve().parent
DATA={"fit":"cb11bdb29a013317d03bf14fa1f8a25ff288b458068fc5d0215929f4c85b3945",
      "validation":"8abbe3d14f61f5d3984e333bdcd5eb76cf770921a656495205d046e66420d5c5"}
MODELS="93fa3387f77eade3df376e656252c2536001eed69fc31831d5579f244cedf640"
CODES=(*data.VERSIONS,"practice_gate.py","joint_identify.py","joint_model.py")
SEEDS={"fit":932410,"validation":932411,"evaluation":932412}
DECISIONS=("observed","commands","surprise","disagreement")
STRATEGIES=("first","routine","deliberate")
OPTIONS=dict(n_estimators=140,learning_rate=.04,max_depth=3,min_samples_leaf=48,
             random_state=55012,loss="squared_error")


def read(root,role,cols):
    if role in DATA:
        require(sha(root/"runs"/f"selective-{role}-v1/complete.json")==DATA[role],"Changed fitting data")
    return data.load(root/"runs",role,cols)


def measured(clean,role,columns):
    """Enable independent access to the first measurement before collecting the second."""
    n=len(clean)
    require(clean.shape==(n,len(columns),13,7) and tuple(columns) in ((0,),(1,2),(0,1,2)),
            "Expected the routine window, paired optional windows or all three")
    noise=np.random.default_rng(SEEDS[role]).normal(0.,.001,(n,2,13,7))
    noise[:,:,0]=0.
    return clean+noise[:,np.minimum(columns,1)]


def load_observer(root):
    torch.set_num_threads(1)
    p=root/"fit-joint-cpu"
    require(sha(p/"complete.json")==MODELS,"Different motor observer")
    return observer.load(p,"gru")


def checked_features(x):
    a=np.asarray(x,dtype=np.float64)
    require(a.ndim==2 and len(a)>0 and np.isfinite(a).all(),"Invalid feature matrix")
    return a


def summary(a):
    """A symmetric summary of magnitudes across the seven joints."""
    require(a.ndim==2 and a.shape[1]==7,"Use one value per joint")
    return np.column_stack((a.mean(1),a.std(1),a.min(1),a.max(1)))


def rms(a,axis=1):
    return np.mean(a*a,axis=axis)**.5


def observation(nets,u,y):
    require(u.shape==y.shape==(len(u),13,7),"Use one initial window")
    p=np.stack([observer.infer([net],u,y) for net in nets]).astype(float)
    est=observer.infer(nets,u,y).astype(float)
    np.testing.assert_allclose(p.mean(0),est,rtol=0,atol=1.e-7)
    step=np.diff(u,axis=1)
    prefix=np.abs(y[:,0]-u[:,0])
    commanded=[prefix,np.abs(u[:,0]),rms(step),step.std(1),np.abs(step).max(1),
               np.abs(u[:,-1]-u[:,0]),rms(np.diff(step,axis=1))]
    unchanged=predict(u,y[:,0],np.zeros_like(est))
    diff=y[:,1:]-unchanged
    residual=y[:,1:]-predict(u,y[:,0],est)
    b,g=est[:,0],est[:,1]
    sd=p.std(0)
    sb,sg=sd[:,0],sd[:,1]
    feedback=[np.abs(b),np.abs(g),sb,sg,rms(diff),np.abs(diff.mean(1)),diff.std(1),
              rms(residual),np.abs(residual.mean(1)),rms(np.diff(diff,axis=1)),
              np.abs((step*diff).mean(1)),np.abs((step*residual).mean(1)),
              np.abs(b)/(1.e-3+rms(step)),np.abs(g)*rms(step),np.abs(g)/(.002+rms(step))]
    blind=checked_features(np.column_stack([summary(v) for v in commanded]+commanded))
    observed=checked_features(np.column_stack([blind]+[summary(v) for v in feedback]+feedback))
    scores=dict(surprise=rms(diff,axis=(1,2)),disagreement=rms(sb,1)+.03*rms(sg,1))
    return est,dict(commands=blind,observed=observed),scores


def forecast_error(theta,actions,target):
    """Report the absolute average error on each unobserved routine movement in mrad."""
    require(actions.shape==target.shape and theta.shape==(len(actions),2,7)
            and actions.ndim==4 and actions.shape[2:]==(13,7),"Wrong forecast inputs")
    out=predict(actions,target[:,:,0],theta[:,None])
    return np.abs(out-target[:,:,1:]).mean((-1,-2))*1000.


def combine(first,second,weights):
    w=np.asarray(weights,dtype=float)
    require(w.shape==(2,) and (w>=0.).all() and (w<=1.).all(),"Use convex weights")
    return first+w[None,:,None]*(second-first)


def calibrate(first,second,actions,target):
    grid=np.linspace(0.,1.,11)
    rows=[]
    for i in grid:
        for j in grid:
            theta=combine(first,second,[i,j])
            rows.append((float(forecast_error(theta,actions,target).mean()),float(i),float(j)))
    value,a,b=min(rows)
    return dict(weights=[a,b],fit_mrad=value)


def serialize(model):
    """Write only split features, thresholds and contributions. The reader needs NumPy."""
    entries=[]
    for row in model.estimators_:
        tree=row[0].tree_
        entries.append(dict(left=tree.children_left.tolist(),right=tree.children_right.tolist(),
                            feature=tree.feature.tolist(),threshold=tree.threshold.tolist(),
                            weight=(model.learning_rate*tree.value[:,0,0]).tolist()))
    return dict(width=int(model.n_features_in_),start=float(model.init_.constant_.ravel()[0]),trees=entries)


def decision_function(model,inputs):
    x=checked_features(inputs).astype(np.float32)
    require(x.shape[1]==model["width"],"Gate inputs changed")
    raw=np.full(len(x),model["start"],dtype=float)
    for tree in model["trees"]:
        pos=np.zeros(len(x),int)
        left,right,feature,threshold,weight=map(np.asarray,[tree[k] for k in
                                                        ("left","right","feature","threshold","weight")])
        for _ in range(OPTIONS["max_depth"]):
            rows=np.flatnonzero(left[pos]>=0)
            nodes=pos[rows]
            passed=x[rows,feature[nodes]]<=threshold[nodes]
            pos[rows]=np.where(passed,left[nodes],right[nodes])
        require((left[pos]<0).all(),"Incomplete traversal")
        raw+=weight[pos]
    require(np.isfinite(raw).all(),"Invalid decision scores")
    return raw


def fit_tree(features,truth,other):
    from sklearn.ensemble import GradientBoostingRegressor
    net=GradientBoostingRegressor(**OPTIONS).fit(features,truth)
    model=serialize(net)
    for block in (features,other):
        np.testing.assert_allclose(net.predict(block),decision_function(model,block),rtol=0,atol=1.e-12)
    return model


def predict_choice(policy,features,diagnostics):
    value={k:decision_function(policy["models"][k],x) for k,x in features.items()}
    value.update(diagnostics)
    s=np.stack([value[k] for k in DECISIONS],axis=1)
    rates=np.array([policy["thresholds"][k] for k in DECISIONS])
    return s,s>rates[None]


def pair(nets,root,role,pool=None):
    require(role in DATA,"Only early splits supply fitting labels")
    u,y,flags=read(root,role,[0,1,2,3,4])
    z=measured(y[:,:3],role,(0,1,2))
    np.testing.assert_array_equal(z[:,1,0],z[:,2,0])
    first,f,d=observation(nets,u[:,0],z[:,0])
    second=observer.infer(nets,u[:,1:3],z[:,1:]).astype(float)
    if pool is None:
        require(role=="fit","Pooling weights use fitting arms alone")
        pool=[calibrate(first,second[:,j],u[:,3:],y[:,3:]) for j in range(2)]
    candidates=[first]+[combine(first,second[:,j],pool[j]["weights"]) for j in range(2)]
    error=np.stack([forecast_error(c,u[:,3:],y[:,3:]) for c in candidates],-1)
    return pool,f,d,error,flags


def fit(root,output):
    import sklearn
    nets=load_observer(root)
    pool,x,_,train,ft=pair(nets,root,"fit")
    _,v,controls,val,fv=pair(nets,root,"validation",pool)
    label=(train[:,:,0]-train[:,:,2]).mean(1)
    models={name:fit_tree(x[name],label,v[name]) for name in ("commands","observed")}
    scores={k:decision_function(model,v[k]) for k,model in models.items()}
    scores.update(controls)
    thresholds={k:float(np.median(s)) for k,s in scores.items()}
    policy=dict(format="practice-gate-v1",observer=MODELS,pool=pool,models=models,thresholds=thresholds)
    s,c=predict_choice(policy,v,controls)
    risks=val.mean(1)
    summary=dict(always=risks.mean(0).tolist(),selectors={})
    for j,label in enumerate(DECISIONS):
        ask=c[:,j]
        rate=float(ask.mean())
        risk=np.where(ask,risks[:,2],risks[:,0])
        expected=(1.-rate)*risks[:,0]+rate*risks[:,2]
        summary["selectors"][label]=dict(rate=rate,error=float(risk.mean()),gain=float((expected-risk).mean()))
    output.mkdir(exist_ok=False)
    target=output/"policy.json"
    target.write_text(json.dumps(policy,allow_nan=False,sort_keys=True)+"\n")
    np.savez_compressed(output/"validation.npz",scores=s,trigger=c,error=val)
    report=dict(format="selective-fit-v1",policy=sha(target),observer=MODELS,measurements=DATA,
                programs={k:sha(HERE/k) for k in CODES},options=OPTIONS,seeds=SEEDS,pool=pool,
                sklearn=sklearn.__version__,torch=str(torch.__version__),numpy=np.__version__,
                validation=summary,controls=DECISIONS,choices=STRATEGIES,events=[a.sum(0).tolist() for a in (ft,fv)],
                validation_arrays=sha(output/"validation.npz"))
    manifest=output/"complete.json"
    manifest.write_text(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+"\n")
    print(sha(manifest),pool,summary,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    fit(**vars(p.parse_args()))
