"""Fit the change in an object's image position when a proposed command changes.

At a fixed state, encode each candidate trajectory once. The difference
between two encodings predicts a change of motion. This symmetry makes the
estimated change exactly zero for identical inputs and reverses the sign
when the pair is reversed. The learned weights describe when an object
follows some of the fingertip movement and when it follows a different path.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from contrast_practice import STEPS
from image_tracks import project
from practice_observations import EXPOSE
from response_data import PINCH

IDX = np.array(STEPS)-1
RIDGE = 180.
LIMIT = 3.
WORK = 16
VIEWS = ("hand","video")


def filter_path(trajectory, initial, amount):
    """Smooth only past commands. The unfiltered path is retained separately."""
    z = initial[:,None]
    out = []
    for i in range(trajectory.shape[2]):
        z = z+(trajectory[:,:,i]-z)*amount
        out.append(z)
    return np.stack(out,axis=2)


def screen_paths(hand,commands):
    """Project the nominal fingertip midpoint at the start and along each path."""
    q = hand.astype(float)
    c = commands.astype(float)
    n,m = c.shape[:2]
    if (q.shape!=(n,8) or c.shape!=(n,m,15,13) or not np.isfinite(q).all()
            or not np.isfinite(c).all()):
        raise ValueError("Require finite starting poses and 15 commands per proposal")
    rotation = Rotation.from_quat(q[:,3:7],scalar_first=True).as_matrix()
    start = q[:,:3]+PINCH*rotation[:,:,2]
    tip = c[...,:3]+PINCH*c[...,[5,8,11]]
    q0 = np.clip(q[:,7],0.,1.)
    g = np.clip(c[...,12],0.,1.)
    return project(start),project(tip),q0,g


def norm(x):
    return np.linalg.norm(x,axis=-1)


def gaussian(d,s):
    return np.exp(-.5*np.square(d/s))


def _encode(inputs,profile,view):
    start,tip,first,close = screen_paths(inputs["hand"],inputs["commands"])
    n,m = tip.shape[:2]
    now = inputs["now"][:,profile,0].astype(float)
    valid = now[...,0]>0
    center = now[...,1:3]
    width = np.clip(2.*np.sqrt(now[...,4]**2+now[...,5]**2),4.,21.)
    distance = norm(start[:,None]-center)
    close0 = gaussian(distance,width+3.)
    tight0 = gaussian(distance,.60*width+2.)
    within = gaussian(distance,2.*width+5.)
    grasp = first[:,None]*close0
    gate = (distance<=width+5.)&(first[:,None]>.32)&valid

    # Every feature of a particular action is independent of the other actions.
    current = start[:,None,None]
    step = np.diff(tip,axis=2,prepend=np.broadcast_to(current,tip[:,:,:1].shape))
    smooth = filter_path(tip,start,.45)
    finger = filter_path(close,first,.40)
    delta = tip[:,:,IDX]-current
    lag = smooth[:,:,IDX]-current
    sight = tip[:,:,:,None]-center[:,None,None]
    near = gaussian(norm(sight),width[:,None,None]+3.)
    dc = close[:,:,IDX]-first[:,None,None]
    attended = near*close[:,:,:,None]

    def integrated(x):
        return (step[:,:,:,None,:]*x[...,None]).cumsum(2)[:,:,IDX]
    def multiply(vector,*weights):
        return [vector*w[:,None,None,:,None] for w in weights]
    def colors(z):
        return np.broadcast_to(z[:,:,:,None],(n,m,3,3,2))
    hand = colors(delta)
    inertia = colors(lag)
    moved_while_closed = colors((step*close[...,None]).cumsum(2)[:,:,IDX])
    delayed = colors((step*finger[...,None]).cumsum(2)[:,:,IDX])
    grip = delta*dc[...,None]
    terms = multiply(hand,np.ones_like(close0),close0,tight0,within,grasp,
                     tight0*first[:,None],within*first[:,None],first[:,None]*np.ones_like(close0))
    terms += multiply(inertia-hand,close0,grasp)
    terms += multiply(moved_while_closed,close0,tight0,within)
    terms += multiply(delayed-moved_while_closed,close0,grasp)
    terms += multiply(colors(grip),close0,grasp)
    terms += [integrated(near),integrated(attended),integrated(near*finger[:,:,:,None])]
    terms += [integrated(near*near),integrated(attended*near)]
    # Radial displacement and a vertical image-plane change during release.
    radial = (start[:,None]-center)*close0[...,None]
    release = np.maximum(0.,first[:,None,None]-finger[:,:,IDX])
    terms += [dc[...,None,None]*radial[:,None,None],
              release[...,None,None]*radial[:,None,None],
              release[...,None,None]*grasp[:,None,None,:,None]*np.array([0.,5.])]
    if view=="video":
        pred = inputs["video"][:,:,profile,0].astype(float)
        if pred.shape!=(n,3,3,8) or not np.isfinite(pred).all():
            raise ValueError("Invalid proposed color tracks")
        seen = (pred[...,0]>0)&valid[:,None]
        movie = (pred[...,1:3]-center[:,None])*seen[...,None]
        speed = norm(movie)
        motion = np.minimum(speed/6.,1.)
        end = np.minimum(speed[:,-1]/6.,1.)
        terms += [hand*motion[:,None,:,:,None],
                  hand*seen[:,None,:,:,None],
                  hand*(motion*close0[:,None])[:,None,:,:,None],
                  hand*(motion*grasp[:,None])[:,None,:,:,None]]
        terms += multiply(hand,end,end*close0,end*grasp)
        terms += multiply(moved_while_closed,end*close0)
        terms += [movie[:,None]*dc[...,None,None]*close0[:,None,None,:,None],
                  movie[:,None]*release[...,None,None]*close0[:,None,None,:,None]]
    features = np.stack(terms,axis=-1)*valid[:,None,None,:,None,None]
    simple = hand*gate[:,None,None,:,None]
    # Keep the ungated command-only control even if the region is absent.
    return dict(x=features,hand=hand,gate=simple)


def encode(inputs,profile,view):
    if set(inputs)!=set(EXPOSE) or view not in VIEWS or profile not in (0,1):
        raise ValueError("Supply only observed state, commands and proposed images")
    n = len(inputs["hand"])
    if not n or any(len(a)!=n for a in inputs.values()):
        raise ValueError("Missing input")
    if inputs["now"].shape!=(n,2,2,3,8) or not np.isfinite(inputs["now"]).all():
        raise ValueError("Invalid current observation")
    chunks = [_encode({k:v[i:i+WORK] for k,v in inputs.items()},profile,view) for i in range(0,n,WORK)]
    return {k:np.concatenate([a[k] for a in chunks]) for k in chunks[0]}


def measure(inputs, observations, rows, left, right, profile):
    """Reveal just the selected endpoints. Use -1 for the available starting image."""
    n = len(inputs["hand"])
    m = inputs["commands"].shape[1]
    q = len(rows)
    for vector,lower,upper in ((rows,0,n),(left,-1,m),(right,0,m)):
        if (vector.shape!=(q,) or not np.issubdtype(vector.dtype,np.integer) or
            np.any(vector<lower) or np.any(vector>=upper)):
            raise ValueError("Invalid measurement selection")
    if len(np.unique(rows))!=q or np.any(left==right) or set(observations)!={"camera"}:
        raise ValueError("Require distinct measurements and one pair per state")
    base = inputs["now"][rows,profile,0]
    a = np.broadcast_to(base[:,None],(q,3,3,8)).copy()
    take = left>=0
    data = observations["camera"]
    a[take] = data[rows[take],left[take],: ,profile,0]
    b = data[rows,right,:,profile,0]
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Missing selected observation")
    visible = (base[:,None,:,0]>0)&(a[...,0]>0)&(b[...,0]>0)
    y = (b[...,1:3].astype(float)-a[...,1:3])*visible[...,None]
    return y,visible


def difference(design,rows,left,right):
    d = design[rows,right].copy()
    j = left>=0
    d[j] -= design[rows[j],left[j]]
    return d


def solve(x,y,ok,weights=None,penalty=RIDGE,prior=None):
    """Minimize the sum of squared vector errors with a ridge penalty.

    Downweight very large residuals once. This limits the influence of
    color tracking jumps without using access to privileged object state.
    """
    if (x.shape[:-1]!=y.shape or y.shape[:-1]!=ok.shape or y.shape[-1]!=2 or
        not np.isfinite(x).all() or not np.isfinite(y).all() or penalty<=0.):
        raise ValueError("Invalid coupling observations")
    features = np.asarray(x[ok],float)
    target = np.asarray(y[ok],float)
    p = x.shape[-1]
    if not len(target):
        raise ValueError("No measured object is visible")
    if weights is None:
        weights = np.ones(len(x))
    w = np.broadcast_to(weights[:,None,None],ok.shape)[ok]
    if np.any(w<0.) or not np.isfinite(w).all():
        raise ValueError("Invalid weight")
    center = np.zeros(p) if prior is None else np.asarray(prior,dtype=float)
    def step(weight):
        mat = np.einsum("nij,nik,n->jk",features,features,weight,optimize=True)
        b = np.einsum("nij,ni,n->j",features,target,weight,optimize=True)
        return np.linalg.solve(mat+penalty*np.eye(p),b+penalty*center)
    est = step(w)
    e = norm(np.einsum("nid,d->ni",features,est)-target)
    return step(w*np.minimum(1.,LIMIT/np.maximum(e,1.e-8)))
