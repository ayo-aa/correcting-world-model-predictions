"""Predict how alternative movements change the motion of visible objects.

The interval from tick three to tick nine supplies the sole observation
for the local update. The prospective control covers ticks ten to fifteen.
The projected gripper geometry replaces the exact planar contact geometry
used in MRAS-WM. The recursive least-squares equations follow Section IV-D
of https://arxiv.org/abs/2612.22378. The learner has no object coordinates,
episode outcomes, simulator contact flags or future measurements.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from response_score import stable_mix

ALPHA = 10.
SIGMA = 10.
FORGET = .996
MAX_MEMORY = 8
TREES = 96
SEEDS = (29351, 76163, 119087, 180833, 241301)
HISTORY = ("hand","seen","dream","sent","past","intended")
VIEWS = ("current","observed","visual","surprise","predicted","residual")


def length(x):
    return np.linalg.norm(x,axis=-1)


def dot(x,y):
    return (x*y).sum(-1)


def reading(first, second):
    ok = (first[...,0]>0.) & (second[...,0]>0.)
    return (second[...,1:3]-first[...,1:3])*ok[...,None], ok


def validate(x):
    if set(x)!=set(HISTORY):
        raise ValueError("Unrecognized source of information")
    n = len(x["hand"])
    shapes = [(n,10,8), (n,3,2,3,8), (n,3,2,3,8), (n,9), (n,10,2), (n,9,2)]
    for key, shape in zip(HISTORY,shapes,strict=True):
        z = x[key]
        if z.shape != shape or not np.isfinite(z).all():
            raise ValueError("Supply finite measurements up to tick nine")


def earlier(x):
    """Recreate the proposal for ticks four through nine before observing it."""
    return dict(tip=x["intended"][:,None,3:], grip=np.clip(x["sent"][:,None,3:],0.,1.))


def geometry(x,q,previous=False):
    """Describe each candidate separately, in exterior-camera coordinates."""
    validate(x)
    if set(q)!={"tip","grip"}:
        raise ValueError("Expose only the commanded fingertip position and grip")
    u,g = q["tip"],q["grip"]
    n,k = u.shape[:2]
    if (u.shape!=(n,k,6,2) or g.shape!=(n,k,6) or n!=len(x["seen"]) or k<1
        or not np.isfinite(u).all() or not np.isfinite(g).all() or np.any((g<0.)|(g>1.))):
        raise ValueError("Require six prospective commands")
    t,i = (3,1) if previous else (9,2)
    start = x["past"][:,t]
    pose = x["hand"][:,t]
    now = x["seen"][:,i,0]
    wrist = x["seen"][:,i,1]
    center = now[...,1:3]
    visible = now[...,0]>0.
    width = np.clip(2.*length(now[...,4:6]),4.,21.)
    closure = np.clip(pose[:,7],0.,1.)
    delta = u-start[:,None,None]
    step = np.diff(delta,axis=2,prepend=np.zeros_like(delta[:,:,:1]))
    points = np.concatenate((np.broadcast_to(start[:,None,None],u[:,:,:1].shape),u[:,:,:-1]),2)
    gap = center[:,None,:,None,:]-points[:,:,None]
    dist = length(gap)
    normal = gap/np.maximum(dist[...,None],1.e-9)
    near = np.exp(-.5*(dist/(width[:,None,:,None]+3.))**2)
    touch = near*visible[:,None,:,None]
    along = dot(step[:,:,None],normal)
    inward = normal*np.maximum(along,0.)[...,None]
    tangent = step[:,:,None]-normal*along[...,None]
    def integrate(z):
        return np.sum(z*touch[...,None],axis=3)
    features = np.concatenate((integrate(inward),integrate(tangent),
                               integrate((step*g[...,None])[:,:,None])),-1)
    def spread(a):
        return np.broadcast_to(a[:,:,None,:],(n,k,3,a.shape[-1]))
    def repeat(a):
        return np.broadcast_to(a[:,None],(n,k,3,a.shape[-1]))
    close = touch[:,:,:,0]
    local = np.stack((width,closure[:,None]*visible),-1)
    trajectory = np.concatenate((delta.reshape(n,k,-1),g,g.mean(-1,keepdims=True),
                                  (step*g[...,None]).sum(2)),axis=-1)
    d = spread(delta[:,:,-1])
    following = d*close[...,None]*closure[:,None,None,None]
    near_start = (dist[:,:,:,0]<=width[:,None]+5.) & visible[:,None]
    acquired = near_start & (closure[:,None,None]>.32)
    gated = spread((step*(g>=.5)[...,None]).sum(2))*acquired[...,None]
    inputs = np.concatenate((repeat(now),repeat(wrist),repeat(local),
            spread(np.broadcast_to(pose[:,None,:],(n,k,8))),spread(trajectory),
            gap[:,:,:,0],dist,near,features,d*close[...,None],following,gated),-1)
    assert inputs.shape[:3]==(n,k,3) and np.isfinite(inputs).all()
    return dict(features=inputs, basis=features, valid=np.broadcast_to(visible[:,None],(n,k,3)),
                displacement=d, gate=gated, follow=d*acquired[...,None], distance=dist[:,:,:,0])


def history(x, prior):
    """Compare matched raw and error coordinates for the same previous forecast."""
    validate(x)
    n = len(x["hand"])
    if prior.shape!=(n,3,2) or not np.isfinite(prior).all():
        raise ValueError("Require one forecast per tracked color")
    past = x["seen"][:,1,0]
    now = x["seen"][:,2,0]
    y,ok = reading(past,now)
    y0,ok0 = reading(x["seen"][:,0,0],past)
    movie = x["dream"][:,:,0]
    v,valid = reading(movie[:,0],movie[:,1])
    u,later = reading(movie[:,1],movie[:,2])
    def spread(a):
        return np.broadcast_to(a[:,None],(n,3,a.shape[-1]))
    travelled = x["past"][:,9]-x["past"][:,3]
    requested = x["intended"][:,8]-x["past"][:,3]
    duration = spread(np.column_stack([travelled,requested,x["hand"][:,[0,3,6,9],7],
                                      x["sent"][:,[2,5,8]],length(travelled)]))
    path = spread(travelled)
    gain = dot(y,path)/(dot(path,path)+1.)
    common = np.concatenate((past,x["seen"][:,1,1],y,y0,ok[...,None],ok0[...,None],duration,
                             gain[...,None],(length(y-path)*ok)[...,None]),axis=-1)
    valid &= ok
    valid_early = v*valid[...,None]
    forecast = prior*ok[...,None]
    raw = np.concatenate((u,later[...,None],valid[...,None],valid_early),-1)
    diff = np.concatenate((u,later[...,None],valid[...,None],(y-v)*valid[...,None]),-1)
    blocks = dict(current=common[...,:0],observed=common,
                  visual=np.concatenate((common,raw),-1),surprise=np.concatenate((common,diff),-1),
                  predicted=np.concatenate((common,forecast),-1),
                  residual=np.concatenate((common,(y-prior)*ok[...,None]),-1))
    return blocks, dict(observation=y, error=(y-prior)*ok[...,None], ok=ok,
                        video=(y-v)*valid[...,None], eligible=valid)


def augment(g,z):
    x = g["features"]
    add = np.broadcast_to(z[:,None],(*x.shape[:3],z.shape[-1]))
    return np.concatenate((x,add),-1) if add.shape[-1] else x


def choose(q, indices):
    rows = np.arange(len(indices))
    return {name:v[rows,indices][:,None] for name,v in q.items()}


def train_one(g,inputs,y,mask,w,seed,trees=TREES):
    valid = mask & g["valid"][:,0]
    if inputs.shape[:3] != (len(valid),1,3) or y.shape != (*valid.shape,2) or valid.sum()<10:
        raise ValueError("Expect one visible outcome per training movement")
    u = g["displacement"][:,0]
    gain = np.clip(dot(u,y)/(dot(u,u)+1.),0.,1.)
    label = np.concatenate((6.*gain[...,None],y-u*gain[...,None]),-1)
    model = ExtraTreesRegressor(n_estimators=trees, min_samples_leaf=3, max_features=.60,
                                n_jobs=1, random_state=seed)
    return model.fit(inputs[:,0][valid],label[valid],sample_weight=np.broadcast_to(w[:,None],valid.shape)[valid])


def forecast(model,g,inputs):
    raw = model.predict(inputs.reshape(-1,inputs.shape[-1])).reshape(*inputs.shape[:3],3)
    return (raw[...,:1]/6.*g["displacement"]+raw[...,1:])*g["valid"][...,None]


def regressors(g,y):
    if y.shape!=g["displacement"].shape:
        raise ValueError("Inconsistent geometry")
    return np.concatenate((g["basis"],y),-1)


def scale(b,mask,w):
    weight = mask*w[:,None]
    if not weight.sum()>0:
        raise ValueError("No usable reference")
    return np.maximum(np.sqrt(np.einsum("ij,ijk->k",weight,b*b)/weight.sum()),.25)


def fresh(shape):
    mean = np.zeros((*shape,MAX_MEMORY,2))
    prec = np.broadcast_to(ALPHA*np.eye(MAX_MEMORY),(*shape,MAX_MEMORY,MAX_MEMORY)).copy()
    return mean,prec


def rls(old,b,error,eligible,forget=FORGET):
    """Use a vector regressor with separate outputs and common covariance."""
    mean, cov = old
    if (b.shape!=(*eligible.shape,MAX_MEMORY) or error.shape!=(*eligible.shape,2)
            or mean.shape!=(*b.shape,2) or cov.shape!=(*b.shape,MAX_MEMORY)
            or not 0.<forget<=1. or eligible.dtype!=bool
            or not all(np.isfinite(v).all() for v in (b,error,mean,cov))):
        raise ValueError("Invalid local update")
    gain = (cov@b[...,None])[...,0]
    divisor = dot(gain,b)+forget*SIGMA**2
    if np.any(divisor<=0.):
        raise ValueError("Invalid covariance")
    shift = error-(b[...,None]*mean).sum(-2)
    updated = mean+(gain/divisor[...,None])[...,None]*shift[...,None,:]
    c = (cov-(gain/divisor[...,None])[...,None]*gain[...,None,:])/forget
    return tuple(np.where(eligible[...,None,None],u,v) for u,v in ((updated,mean),(c,cov)))


def update(b,measurement,valid,episode=None,forget=FORGET):
    if episode is None:
        return rls(fresh(valid.shape),b,measurement,valid,forget)[0]
    if len(episode)!=len(b):
        raise ValueError("Missing episode boundaries")
    result,mem = [],{}
    for i,key in enumerate(episode):
        previous = mem.get(key,fresh((3,)))
        mem[key] = rls(previous,b[i],measurement[i],valid[i],forget)
        result.append(mem[key][0])
    return np.stack(result)


def apply(b,theta):
    return np.einsum("nkci,ncij->nkcj",b,theta)


def episode_ids(d):
    ids = list(zip(d["task"],d["scene"],strict=True))
    calls = {}
    for key,t,c in zip(ids,d["call"],d["cell"],strict=True):
        if c!=0 or int(t)<=calls.get(key,-1):
            raise ValueError("Only chronological native recordings support continuous memory")
        calls[key]=int(t)
    return ids


def fraction(yhat, resid, mask, w):
    v = w[:,None]*mask
    den = np.sum(dot(yhat,yhat)*v)
    return float(np.clip(np.sum(dot(yhat,resid)*v)/den,0.,1.)) if den>0. else 0.


def adapt(b1,b2,h,sequence=None):
    local = apply(b2,update(b1,h["error"],h["ok"]))
    camera = apply(b2,update(b1,h["observation"],h["ok"]))
    video = apply(b2,update(b1,h["video"],h["eligible"]))
    matched = apply(b2,update(b1,h["error"],h["eligible"]))
    estimates = dict(local=local,camera=camera,video=video,matched=matched)
    if sequence is not None:
        estimates["episode"] = apply(b2,update(b1,h["error"],h["ok"],sequence))
        estimates["fast"] = apply(b2,update(b1,h["error"],h["ok"],sequence,forget=.5))
    return estimates


@dataclass
class Fit:
    models: dict
    size: np.ndarray
    fraction: float

    def predict(self,x,q,sequence=None):
        g0 = geometry(x,earlier(x),True)
        g = geometry(x,q)
        old = forecast(self.models["current"],g0,g0["features"])[:,0]
        blocks, observed = history(x,old)
        y = {k:forecast(v,g,augment(g,blocks[k])) for k,v in self.models.items()}
        initial = y["current"]
        basis = regressors(g,initial)/self.size
        previous = regressors(g0,old[:,None])[:,0]/self.size
        shift = adapt(previous,basis,observed,sequence)
        y.update({k:initial+v for k,v in shift.items()})
        y["shrink"] = initial+self.fraction*shift["local"]
        y["common"] = initial+observed["error"][:,None]
        y["constant"] = np.zeros_like(initial)
        y["gate"] = g["gate"]
        y["hand"] = g["follow"]
        a = y["common"]-y["common"][:,:1]
        np.testing.assert_allclose(a,initial-initial[:,:1],atol=1.e-10)
        if not np.isfinite(np.stack(list(y.values()))).all():
            raise ValueError("Invalid estimates")
        return y


def rows(g,mask):
    return {k:v[mask] for k,v in g.items()}


def fit(d,x,movements,measurements,seed,design="random",trees=TREES):
    """Expose one camera outcome at each training state and fit identical histories."""
    if set(measurements)!={"change","valid","job"} or design not in ("random","native"):
        raise ValueError("Only camera targets are eligible for training")
    n,k = movements["tip"].shape[:2]
    if k!=25 or np.any((d["scene"]<2100)|(d["scene"]>=2132)):
        raise ValueError("Use only the original training layouts")
    choice = (np.random.default_rng(seed).integers(1,k,n) if design=="random"
              else np.zeros(n,int))
    y,mask = (measurements[j][np.arange(n),choice] for j in ("change","valid"))
    g = geometry(x,choose(movements,choice))
    a = geometry(x,earlier(x),True)
    w = stable_mix(d["task"],d["scene"],n)
    old, later = np.zeros_like(y),np.zeros_like(y)
    for fold in range(4):
        hold = d["scene"]%4==fold
        if not hold.any():
            continue
        fit_rows = ~hold
        model = train_one(rows(g,fit_rows),g["features"][fit_rows],y[fit_rows],mask[fit_rows],
                          w[fit_rows],seed,trees)
        old[hold] = forecast(model,rows(a,hold),a["features"][hold])[:,0]
        later[hold] = forecast(model,rows(g,hold),g["features"][hold])[:,0]
    views,obs = history(x,old)
    models = {name:train_one(g,augment(g,z),y,mask,w,seed,trees) for name,z in views.items()}
    r = regressors(g,later[:,None])[:,0]
    s = scale(r,g["valid"][:,0],w)
    b = regressors(a,old[:,None])[:,0]/s
    z = update(b,obs["error"],obs["ok"])
    coef = fraction(apply((r/s)[:,None],z)[:,0],y-later,mask,w)
    return Fit(models,s,coef),choice
