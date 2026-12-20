"""Test whether a measured error in hand coupling transfers across commands.

Each fitted learner sees one action outcome per state. The forecast model
maps measured configuration and the six proposed commands to a body
displacement in millimeters. A causal update can change the gain along
the next path, or a learned model can condition on the same earlier motion.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

import midpoint_update as base
from midpoint_update import length,dot
from continuation_learning import response,decode
from motion_baseline import RADIUS,LEVEL,HZ
from response_score import stable_mix
from stereo_observations import observe
from image_tracks import project

MM = 1000.
NOISE_MM = 6.
VIEWS = ("current","history","prior","error","visual","surprise")
MODELS = (*VIEWS,"drop","grip","screen","rest","local","shrink","raw","shift","follow")


def rules(delta,commands,relative,initial,valid,screen):
    """Apply the earlier grasp and gravity model to each of three colors."""
    n,k,t,_ = delta.shape
    if t!=6 or commands.shape!=(n,k,t) or relative.shape!=(n,3,3):
        raise ValueError("Use six proposed steps and three colors")
    path = delta[:,:,None]
    step = np.diff(path,axis=3,prepend=np.zeros_like(path[:,:,:,:1]))
    gated = (step*(commands[:,:,None,:,None]>=.5)).sum(3)
    hand = np.broadcast_to(initial[:,None,:,3],(n,k,3))
    held = (length(relative)[:,None]<=RADIUS)&(hand>.10)&(hand<.90)
    release = np.zeros_like(held,dtype=int)
    center = relative[:,None]
    start = move = np.zeros((n,k,3,3))
    for j in range(t):
        new = path[:,:,:,j]
        dist = length(start-(center+move))
        closing = commands[:,:,None,j]
        acquire = (dist<=RADIUS)&(closing>=.5)
        lose = held&(closing<.20)
        release = np.where(lose,1,np.where(release>0,release+1,0))
        held = (held&~lose)|acquire
        release = np.where(held,0,release)
        move = move+(new-start)*held[...,None]
        start = new
    fall = np.minimum(.5*9810.*(release/HZ)**2,np.maximum(initial[:,None,:,2]+move[...,2]-LEVEL,0.))
    drop = move.copy()
    drop[...,2] -= fall
    return dict(drop=np.where(valid[:,None,:,None],drop,screen),
                grip=np.where(valid[:,None,:,None],move,screen),step=np.broadcast_to(gated,move.shape))


def geometry(x,q,path,previous=False):
    v = base.geometry(x,q,previous)
    if path.shape!=(*q["tip"].shape[:-1],3):
        raise ValueError("Provide one 3D control path per camera projection")
    np.testing.assert_allclose(project(path),q["tip"],atol=1.e-7)
    o = observe(x)
    j = 1 if previous else 2
    pose = x["hand"][:,3 if previous else 9]
    closure = pose[:,7]
    distance = v["distance"]
    width = np.clip(2.*length(x["seen"][:,j,0,:,4:6]),4.,21.)
    near = (distance<=width[:,None]+5.)&v["valid"]&(closure[:,None,None]>.32)
    n,k = distance.shape[:2]
    hand = o["tip"][:,j]
    delta = MM*(path-hand[:,None,None])
    u = np.diff(delta,axis=2,prepend=np.zeros_like(delta[:,:,:1]))
    gated = (u*(q["grip"][...,None]>=.5)).sum(2)
    screen = gated[:,:,None]*near[...,None]
    loc,valid = MM*o["point"][:,j],o["valid"][:,j]
    relative = (loc-MM*hand[:,None])*valid[...,None]
    initial = np.concatenate([loc,np.broadcast_to(closure[:,None,None],(n,3,1))],-1)
    trial = rules(delta,q["grip"],relative,initial,valid,screen)
    reach = length(delta[:,:,None]-relative[:,None,:,None])
    stats = np.stack((valid,length(relative),np.clip(MM*o["gap"][:,j],0.,50.),o["sin2"][:,j]),-1)
    center = np.concatenate((relative,loc,stats),-1)
    def repeat(a):
        return np.broadcast_to(a[:,None],(n,k,3,a.shape[-1]))
    def spread(a):
        return np.broadcast_to(a[:,:,None],(n,k,3,a.shape[-1]))
    delta3 = spread(delta[:,:,-1])
    feat = np.concatenate([v["features"],repeat(center),reach,reach.min(-1,keepdims=True),
                           spread(delta.reshape(n,k,-1)),screen,trial["grip"],trial["drop"]],-1)
    return dict(features=feat,valid=v["valid"],displacement=delta3,screen=screen,**trial)


def ratio(y,motion):
    return dot(y,motion)/(dot(motion,motion)+NOISE_MM**2)


def earlier(x,prior):
    if prior.shape!=(len(x["hand"]),3,3) or not np.isfinite(prior).all():
        raise ValueError("Supply one three-dimensional prediction per color")
    o = observe(x)
    ok = o["valid"][:,2]&o["valid"][:,1]
    movement = MM*(o["tip"][:,2]-o["tip"][:,1])[:,None]
    z = MM*(o["point"][:,2]-o["point"][:,1])*ok[...,None]
    a = np.broadcast_to(movement,z.shape)
    want = prior*ok[...,None]
    err = z-want
    speed = ratio(z,a)
    error = ratio(err,a)
    blocks,_ = base.history(x,np.zeros_like(want[...,:2]))
    hand = np.concatenate((ok[...,None],z,a,speed[...,None],length(z-a)[...,None]*ok[...,None]),-1)
    common = np.concatenate([blocks["observed"],hand],-1)
    def attach(data):
        return np.concatenate([common,data],-1)
    features = dict(current=common[...,:0],history=common,prior=attach(want),
                    error=attach(err),visual=attach(blocks["visual"][...,-6:]),
                    surprise=attach(blocks["surprise"][...,-6:]))
    return features,dict(observed=z,err=err,ok=ok,raw=speed,local=error)


def candidates(g,history):
    feed = history["ok"][:,None,:,None]
    screen = g["screen"]
    regular = {"drop":g["drop"],"grip":g["grip"],"screen":screen,"rest":np.zeros_like(screen)}
    shift = np.broadcast_to(history["err"][:,None],screen.shape)
    updates = {k:screen*np.clip(history[k][:,None,:,None],-1.,1.) for k in ("raw","local")}
    short = np.clip(history["raw"][:,None,:,None],0.,1.)*screen
    regular["follow"] = np.where(feed,short,screen)
    return regular,dict(shift=shift,**updates)


def learn(g,inputs,y,mask,w,seed,trees):
    keep = g["valid"][:,0]&mask
    if inputs.shape[:3]!=(len(y),1,3) or y.shape!=(*mask.shape,3) or keep.sum()<20:
        raise ValueError("Require a single selected camera measurement per training decision")
    z = response(y,g["displacement"][:,0])
    net = ExtraTreesRegressor(n_estimators=trees,min_samples_leaf=3,max_features=.6,
                              n_jobs=1,random_state=seed)
    return net.fit(inputs[:,0][keep],z[keep],sample_weight=np.broadcast_to(w[:,None],keep.shape)[keep])


def predict(m,g,features):
    out = m.predict(features.reshape(-1,features.shape[-1])).reshape(*features.shape[:3],4)
    return decode(out,g["displacement"])*g["valid"][...,None]


@dataclass
class Fit:
    estimators: dict
    fraction: float

    def evaluate(self,x,q,path,past):
        g = geometry(x,q,path)
        early = geometry(x,base.earlier(x),past,True)
        y = predict(self.estimators["current"],early,early["features"])[:,0]
        views,h = earlier(x,y)
        output = {k:predict(m,g,base.augment(g,views[k])) for k,m in self.estimators.items()}
        simple,change = candidates(g,h)
        output.update(simple)
        output.update({k:output["current"]+v for k,v in change.items()})
        output["shrink"] = output["current"]+self.fraction*change["local"]
        if set(output)!=set(MODELS) or not np.isfinite(np.stack(list(output.values()))).all():
            raise ValueError("Check the fitted predictions")
        return {k:output[k] for k in MODELS}


def exposure(d,seed,design):
    if (set(d)!={"task","scene","call","cell"} or np.any((d["scene"]<2100)|(d["scene"]>=2132))
        or design not in ("native","random")):
        raise ValueError("Use auxiliary training episodes only")
    n = len(d["scene"])
    return np.random.default_rng(seed).integers(1,25,n) if design=="random" else np.zeros(n,int)


def selected(source,choice):
    if (choice.shape!=(len(source["valid"]),) or not np.issubdtype(choice.dtype,np.integer)
        or np.any(choice<0) or np.any(choice>=25)):
        raise ValueError("Require one permitted outcome per state")
    return {key:source[key][np.arange(len(choice)),choice] for key in ("change","valid")}


def fit(d,x,q,paths,choice,feedback,seed,trees=base.TREES):
    if (set(feedback)!={"valid","change"} or feedback["change"].shape!=(len(choice),3,3)
        or not np.isfinite(feedback["change"]).all() or feedback["valid"].shape!=(len(choice),3)
        or np.any((d["scene"]<2100)|(d["scene"]>=2132))):
        raise ValueError("Only single-exposure training labels are eligible")
    g = geometry(x,base.choose(q,choice),paths["large"][np.arange(len(choice)),choice][:,None])
    a = geometry(x,base.earlier(x),paths["past"],True)
    y,mask = feedback["change"], feedback["valid"]
    w = stable_mix(d["task"],d["scene"],len(choice))
    first,second = np.zeros_like(y),np.zeros_like(y)
    for fold in range(4):
        test = d["scene"]%4==fold
        train = ~test
        net = learn(base.rows(g,train),g["features"][train],y[train],mask[train],w[train],seed,trees)
        first[test] = predict(net,base.rows(a,test),a["features"][test])[:,0]
        second[test] = predict(net,base.rows(g,test),g["features"][test])[:,0]
    views,records = earlier(x,first)
    _,shifts = candidates(g,records)
    fraction = base.fraction(shifts["local"][:,0],y-second,mask,w)
    models = {k:learn(g,base.augment(g,a),y,mask,w,seed,trees) for k,a in views.items()}
    return Fit(models,fraction)
