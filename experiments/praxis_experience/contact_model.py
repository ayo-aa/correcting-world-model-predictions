"""Two possible surfaces, one measured practice movement and a new action.

The outcome model represents the center of two possible paths and their
difference. Recognition uses only a completed practice move. No part of
the network reads a future motion on the query or the target identity.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from physical_gru import features
from response_design import HISTORY, HORIZON as H, MAX_OBJECTS as K

CONTEXT=HISTORY*24+8+15
PER_OBJECT=15
STEP=13+3+1+3+1+1


def encode(x):
    past,h,obj,size,mask,u=x
    n=len(h)
    global_state,items,relative,cmd,_=features(x)
    initial=torch.cat((global_state[:,None].expand(-1,K,-1),items),-1)
    motion=torch.cat((cmd[...,:3],cmd[...,12:13]),-1)
    delta=motion-F.pad(motion[:,:-1],(0,0,1,0))
    hand=motion[:,None,:,:3]
    direction=relative[:,:,None,:]-hand
    d2=direction.square().sum(-1,keepdim=True)
    near=torch.exp(-.5*d2)*mask[:,:,None,None]
    start=torch.exp(-.5*relative.square().sum(-1))*mask
    gate=torch.maximum(near.cummax(2).values,start[:,:,None,None])
    common=torch.cat((cmd,delta,u[...,12:13]),-1)[:,None].expand(-1,K,-1,-1)
    step=torch.cat((common,direction.clamp(-4.,4.),near),-1)
    assert step.shape==(n,K,H,STEP)
    return initial,step,gate.transpose(1,2),hand.transpose(1,2)


class SurfaceMotion(nn.Module):
    """Predict symmetric low and high friction trajectories in 50 mm units."""
    def __init__(self,width=80):
        super().__init__()
        self.width=width
        self.context=nn.Sequential(nn.Linear(CONTEXT+PER_OBJECT,width),nn.Tanh())
        self.core=nn.GRU(STEP,width,batch_first=True)
        self.out=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,10))

    def forward(self,x):
        start,steps,gate,wrist=encode(x)
        h0=self.context(start).reshape(1,-1,self.width).contiguous()
        y,_=self.core(steps.flatten(0,1),h0)
        v=self.out(y).view(len(start),K,H,-1).transpose(1,2)
        mean=gate*(v[...,:3]+v[...,3:4].sigmoid()*wrist)
        difference=gate*(v[...,4:7]+v[...,7:8].tanh()*wrist)
        contact=v[...,8:10].permute(0,3,1,2)
        return mean,difference,contact

    @staticmethod
    def mix(center,delta,probability):
        """Condition a path on P(high) inferred from a past movement."""
        return center+(probability.reshape(-1,1,1,1)-.5)*delta


class SurfaceRecognition(nn.Module):
    """Infer P(high) from issued commands and measured hand and object motion."""
    def __init__(self,width=48):
        super().__init__()
        self.width=width
        self.init=nn.Sequential(nn.Linear(CONTEXT+PER_OBJECT,width),nn.Tanh())
        self.core=nn.GRU(STEP+4+4+3+3+3,width,batch_first=True)
        self.out=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,1))

    def forward(self,x,hand,objects):
        start,steps,gate,_=encode(x)
        relative=(x[2][:,-1]-x[1][:,-1:,4:7])*20.
        d=relative[:,None]+objects-hand[:,:,None,:3]
        vo=objects-F.pad(objects[:,:-1],(0,0,0,0,1,0))
        vh=hand-F.pad(hand[:,:-1],(0,0,1,0))
        common=torch.cat((hand,vh),-1)[:,:,None].expand(-1,-1,K,-1)
        cond=torch.cat((common,objects,vo,d.clamp(-4.,4.)),-1).transpose(1,2)
        z=torch.cat((steps,cond),-1).flatten(0,1)
        initial=self.init(start).reshape(1,-1,self.width).contiguous()
        _,final=self.core(z,initial)
        evidence=self.out(final[0]).view(len(x[0]),K)
        return (gate[:,-1,:,0]*evidence).sum(1)


def target(a,idx,act):
    x=tuple(a[k][idx] for k in ("past","prior_hand","prior_obj","size","mask"))+(a["requested"][idx,act],)
    measurements=a["hand"][idx,1:,act]-x[1][:,-1,None,None]
    hand=torch.cat((measurements[...,4:7]*20.,measurements[...,3:4]),-1)
    obj=(a["obj"][idx,1:,act]-x[2][:,-1,None,None])*20.
    touch=(a["touch"][idx,1:,act]>0.).float()
    return x,hand,obj,touch


def combined(y):
    center,delta,_=y
    return torch.stack((center-.5*delta,center+.5*delta),1)


def motion_loss(outcomes,obj,touch,mask,strength):
    center,delta,contact=outcomes
    error=combined(outcomes)-obj
    effect=delta-(obj[:,1]-obj[:,0])
    use=mask[:,None,:]
    norm=(H*mask.sum()).clamp_min(1)
    def dist(a):
        return (a.square().sum(-1)+.0004).sqrt()-.02
    path=(dist(error)*use[:,None]).sum()/(2.*norm)
    event=(F.binary_cross_entropy_with_logits(contact,touch,reduction="none")*use[:,None]).sum()/(2.*norm)
    diff=(dist(effect)*use).sum()/norm
    return path+.10*event+strength*diff


def recognition_inputs(x,hand,obj,noise,generator):
    # Simulate optional i.i.d. position uncertainty on the executed observation.
    rows=tuple(v.repeat_interleave(2,dim=0) for v in x)
    h=hand.flatten(0,1)
    p=obj.flatten(0,1)
    if noise:
        h=h.clone()
        h[...,:3]+=torch.randn(h[...,:3].shape,device=h.device,generator=generator)*noise/50.
        p=p+torch.randn(p.shape,device=p.device,generator=generator)*noise/50.
    return rows,h,p


def metrics(outcomes,obj,mask):
    err=combined(outcomes)-obj
    target=obj[:,1]-obj[:,0]
    diff=outcomes[1]-target
    def average(r):
        return (r*mask[:,None,:]).sum((1,2))/(mask.sum(1)*H)
    return torch.stack((average(target.norm(dim=-1))*50.,average(diff.norm(dim=-1))*50.,
                        average(err.norm(dim=-1).mean(1))*50.,average(diff.square().sum(-1))*2500.,
                        average(outcomes[1].norm(dim=-1))*50.),1)
