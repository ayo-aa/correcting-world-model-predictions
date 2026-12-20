"""Compare direct action ranking and prediction during a timed closing movement."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HISTORY, H, END = 6, 12, 36
SCALE = 20.
DIM = 28
SEEDS = (1729,2718,3141)
MODES = ("direct","predictive")


def commands(past, original):
    """Build every arm-delay and finger-offset trajectory before observing contact."""
    n = len(past)
    assert past.shape==(n,HISTORY,13) and original.shape==(n,H,13)
    u = np.concatenate([past,original],axis=1)
    per_lag = u[:,HISTORY + np.arange(H)[None,:]-np.arange(5)[:,None]]
    arms = np.broadcast_to(per_lag[:,:,None,:,:12],(n,5,5,H,12))
    grip = np.broadcast_to(per_lag[:,None,:,:,12:],(n,5,5,H,1))
    return np.concatenate([arms,grip],axis=-1)


def encode(past, requested, prior_hand, prior_obj, size, mask):
    """Encode the six completed transitions and the twelve proposed ones.

    Rows correspond to a hypothesized arm delay and a proposed finger offset.
    The offset only enters via executed finger requests. Equal commands at the
    same assumed delay therefore produce the same estimate.
    """
    n = len(past)
    assert prior_hand.shape==(n,HISTORY+1,11)
    assert prior_obj.shape[:2]==(n,HISTORY+1) and prior_obj.shape[2:]==size.shape[1:]
    assert mask.shape==size.shape[:2] and mask.any(1).all()
    h0 = prior_hand[:,-1]
    delta = prior_obj[:,-1] - h0[:,None,4:7]
    closest = np.argmin(np.where(mask,np.linalg.norm(delta,axis=-1),np.inf),1)
    a = np.arange(n)
    p0 = delta[a,closest]
    finger = prior_hand[:,1:,3:4]
    object_rel = prior_obj[a,:,closest][:,1:] - h0[:,None,4:7]
    pinch = prior_hand[:,1:,4:7]-h0[:,None,4:7]
    timed = commands(past,requested)
    def same(x):
        return np.broadcast_to(x[:,None,None],(n,5,5,*x.shape[1:]))
    u = np.concatenate([same(past),timed],axis=-2).copy()
    u[...,:3] = (u[...,:3]-h0[:,None,None,None,:3])*SCALE
    u[...,12] -= h0[:,None,None,None,3]
    current = np.concatenate([p0*SCALE,h0[:,3:4],size[a,closest]*SCALE],axis=-1)
    anchor = np.broadcast_to(current[:,None,None,None,:],(n,5,5,HISTORY+H,7))
    observed = np.concatenate([pinch*SCALE, object_rel*SCALE, finger],axis=-1)
    observed = same(np.pad(observed,((0,0),(0,H),(0,0))))
    available = np.broadcast_to((np.arange(HISTORY+H)<HISTORY)[None,None,None,:,None],
                                (n,5,5,HISTORY+H,1))
    x = np.concatenate([u,anchor,observed,available],axis=-1).astype("f4")
    assert x.shape==(n,5,5,HISTORY+H,DIM) and np.isfinite(x).all()
    return x, closest


class WindowGRU(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.memory = nn.GRU(DIM,width,batch_first=True)
        self.ranker = nn.Sequential(nn.Linear(width,16),nn.SiLU(),nn.Linear(16,1))
        self.local = nn.Linear(width,8)
        self.next = nn.Linear(width,(END-H)*8)

    def forward(self, x, forecast=True):
        shape = x.shape[:-2]
        seq,_ = self.memory(x.reshape(-1,HISTORY+H,DIM))
        end = seq[:,-1]
        value = self.ranker(end).reshape(shape)
        relative = value-value.mean(-1,keepdim=True)
        if not forecast:
            return relative,None
        first = self.local(seq[:,HISTORY:])
        later = self.next(end).reshape(len(end),END-H,8)
        output = torch.cat((first,later),1).reshape(*shape,END,8)
        return relative,output


def surface_mask(restricted=False):
    w = np.ones((5,3),dtype="f4")
    if restricted:
        w[1::2,:] = 0.
        w[2,2] = w[4,1] = 0.
    return w


def averages(success, outcomes, restricted=False):
    # success [layout, delay, offset, surface], physical [layout,delay,offset,surface,tick,variable]
    w = surface_mask(restricted)
    w = w / np.maximum(w.sum(1,keepdims=True),1.)
    y = np.einsum("ldcs,ds->ldc",success.astype("f4"),w)
    target = np.einsum("ldcstv,ds->ldctv",outcomes.astype("f4"),w)
    assert target.shape==(*y.shape,END,8)
    return y-y.mean(2,keepdims=True), target


def objective(result, y, target, valid, delays):
    """Average surface responses before comparing the five offset choices."""
    value, prediction = result
    score = ((value-y).square()*delays[None,:,None]).sum()/(len(y)*5*delays.sum())
    if prediction is None:
        return score,score
    mask = valid[:,None,None,:]*delays[None,:,None,None]
    norm = mask.sum()*5
    error = prediction[...,:6]-target[...,:6]
    diff = error-error.mean(2,keepdim=True)
    def motion(e):
        return (F.smooth_l1_loss(e,torch.zeros_like(e),reduction="none",beta=.1).mean(-1)*mask).sum()/norm
    contact = F.binary_cross_entropy_with_logits(prediction[...,6:],target[...,6:],reduction="none")
    aux = motion(error)+motion(diff)+.25*(contact.mean(-1)*mask).sum()/norm
    return score+.05*aux,score
