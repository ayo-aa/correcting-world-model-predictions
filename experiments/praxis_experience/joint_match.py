"""Learn the odds that an earlier movement describes the present actuator response."""
from __future__ import annotations
from pathlib import Path
import argparse
import json
import time
import numpy as np
import torch
from torch import nn
import joint_corpus as corpus
import joint_model as jm
from joint_response import require
from collect_response import sha

HERE=Path(__file__).resolve().parent
FILES=("joint_match.py","joint_model.py","joint_corpus.py","joint_response.py")
SEEDS=(7117,10247,38501)
TRAIN_STEPS=1600
INPUTS=17


def features(u,y,theta):
    """Compare measured and predicted joint errors using the shared initial angle."""
    b,g=theta.unbind(1)
    rho=(-1./(1.5*(1.+g))).exp()
    error=y-u
    d=u[:,1:]-u[:,:-1]
    n,h,_=d.shape
    # Closed form of the same first-order motor model used for forecasting.
    t=torch.arange(h,device=u.device)
    lag=t[:,None]-t[None,:]
    power=rho[:,None,None,:]**lag.clamp_min(0)[None,:,:,None]
    drive=(1.-rho[:,None])*(b[:,None]-1.5*g[:,None]*d)
    predicted=(power*(lag>=0)[None,:,:,None]*drive[:,None]).sum(2)
    predicted=predicted+rho[:,None,:]**(t[None,:,None]+1)*error[:,:1]
    delta=error[:,1:]-predicted
    dx=d/.025
    prev=torch.cat([torch.zeros_like(dx[:,:1]),dx[:,:-1]],1)
    vals=(dx,prev,u[:,1:]/2.,error[:,:-1]/.01,error[:,1:]/.01,predicted/.01,
          delta/.003,delta.abs()/.003,b[:,None].expand_as(d)/.01,g[:,None].expand_as(d)/.3)
    joints=torch.eye(7,dtype=u.dtype,device=u.device).expand(n,h,7,7)
    return torch.cat([torch.stack(vals,-1),joints],-1).transpose(1,2).reshape(n*7,h,INPUTS)


class Matcher(nn.Module):
    """One recurrent comparison per joint. A symmetric readout pools evidence."""
    def __init__(self):
        super().__init__()
        self.encode=nn.GRU(INPUTS,24,batch_first=True)
        self.vote=nn.Sequential(nn.Linear(24,16),nn.SiLU(),nn.Linear(16,8))
        self.read=nn.Sequential(nn.Linear(16,16),nn.SiLU(),nn.Linear(16,1))

    def forward(self,u,y,theta):
        h=self.encode(features(u,y,theta))[1][0]
        per=self.vote(h).reshape(len(u),7,8)
        return self.read(torch.cat((per.mean(1),per.amax(1)),1))[:,0]


def preprocess(base,split):
    """Freeze only the support encodings. Each query can receive new sensor noise."""
    u,y=corpus.read(base/"runs",split)
    encoders=jm.load(base/"fit-joint-cpu","gru")
    rng=np.random.default_rng(88191+(split=="select"))
    keys=[]
    for _ in range(3):
        a=y.copy()
        a[:,:,1:]+=rng.normal(0.,jm.NOISE,size=a[:,:,1:].shape)
        keys.append(jm.infer(encoders,u,a))
    tasks=np.full(u.shape[:2],-1,dtype=int)
    for record,indices in corpus.plan(base/"runs",split)[1]:
        tasks[tuple(indices.T)]=corpus.GROUPS["train"].index(record["task"])
    require(np.all(tasks>=0) and all(len(set(r))==corpus.MOVES for r in tasks),"Missing task assignments")
    return u,y,np.stack(keys,2),tasks


def sample(data,n,k,gen):
    """Balanced independent and matched pairs. Neither identity enters the model."""
    u,y,keys,tasks=data
    count,moves,_,_=u.shape
    def uniform(high):
        return torch.randint(high,(n,),device=u.device,generator=gen)
    ids=uniform(count)
    truth=uniform(2)
    other=(ids+1+uniform(count-1))%count
    index=torch.where(truth.bool(),ids,other)
    i=uniform(moves)
    # For both labels draw uniformly over support movements on a different task.
    valid=tasks[index]!=tasks[ids,i,None]
    weights=torch.rand((n,moves),device=u.device,generator=gen)
    j=weights.masked_fill(~valid,-1.).argmax(1)
    query=u[ids,i,:k+1]
    observed=y[ids,i,:k+1].clone()
    observed[:,1:]+=jm.NOISE*torch.randn((n,k,7),device=u.device,generator=gen)
    return query,observed,keys[index,j,uniform(keys.shape[2])],truth.float()


def valid_samples(valid):
    generator=torch.Generator(device=valid[0].device).manual_seed(211738)
    return [sample(valid,2048,k,generator) for k in (2,12)]


def one(seed,source,validation,steps,batch,every,device):
    start=time.monotonic()
    torch.manual_seed(seed)
    gen=torch.Generator(device=device).manual_seed(seed+1)
    net=Matcher().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.001)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0001)
    loss=nn.BCEWithLogitsLoss()
    best=None
    rows=[]
    for step in range(steps+1):
        if step:
            net.train()
            u,y,p,t=sample(source,batch,2 if step%2 else 12,gen)
            cost=loss(net(u,y,p),t)
            opt.zero_grad(set_to_none=True)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
            schedule.step()
        if step%every==0 or step==steps:
            net.eval()
            with torch.inference_mode():
                metrics=[]
                for u,y,p,t in validation:
                    pred=torch.cat([net(*z) for z in zip(*(v.split(256) for v in (u,y,p)),strict=True)])
                    metrics.append(float(loss(pred,t)))
            score=float(np.mean(metrics))
            rows.append([step,*metrics])
            require(np.isfinite(score),"Invalid validation score")
            if best is None or score<best[0]:
                best=(score,step,{name:v.detach().cpu().clone() for name,v in net.state_dict().items()})
    return dict(seed=seed,loss=best[0],best=best[1],metrics=rows,seconds=time.monotonic()-start,
                parameters=sum(v.numel() for v in net.parameters())),best[2]


def sources(base):
    return {f:sha(base/f/"complete.json") for f in (
        "fit-joint-cpu","runs/joint-corpus-train-v1","runs/joint-corpus-select-v1")}


def train(base,dest,device="cpu",steps=TRAIN_STEPS,batch=256,every=50,seeds=SEEDS):
    torch.set_num_threads(1)
    require(steps>0 and batch>0 and every>0 and (device=="cpu" or torch.cuda.is_available()),
            "Invalid training request")
    dest.mkdir(exist_ok=False)
    report=dict(format="joint-match-v2",versions={k:sha(HERE/k) for k in FILES},sources=sources(base),
                seeds=list(seeds),steps=steps,batch=batch,every=every,torch=str(torch.__version__),
                device=torch.cuda.get_device_name(0) if device=="cuda" else "cpu",fits=[])
    train_set=jm.batch_data(preprocess(base,"train"),device)
    valid=valid_samples(jm.batch_data(preprocess(base,"select"),device))
    for seed in seeds:
        metrics,state=one(seed,train_set,valid,steps,batch,every,device)
        file=dest/f"match-{seed}.pt"
        torch.save(state,file)
        metrics.update(file=file.name,sha=sha(file))
        report["fits"].append(metrics)
        print(seed,metrics["best"],metrics["loss"],metrics["parameters"],metrics["seconds"],flush=True)
        (dest/"progress.json").write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n")
    (dest/"progress.json").replace(dest/"complete.json")


def load(base,dest):
    report=json.loads((dest/"complete.json").read_text())
    require(report["format"]=="joint-match-v2" and report["versions"]=={k:sha(HERE/k) for k in FILES}
        and report["sources"]==sources(base) and report["steps"]==TRAIN_STEPS
        and report["every"]==50 and report["batch"]==256
        and [r["seed"] for r in report["fits"]]==list(SEEDS),"Wrong training run")
    nets=[]
    for row in report["fits"]:
        path=dest/row["file"]
        require(sha(path)==row["sha"],"Changed model")
        model=Matcher()
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        nets.append(model.eval())
    return nets


@torch.inference_mode()
def log_ratio(models,u,y,memories):
    """Average the log odds from the three independently initialized balanced fits."""
    u,y,p=(np.asarray(x,dtype=float) for x in (u,y,memories))
    require(len(u)>0 and len(models)>0 and u.ndim==3 and u.shape==y.shape and u.shape[1] in (3,13)
            and u.shape[2]==7 and p.ndim==4 and p.shape[0]==len(u) and p.shape[1]>=1
            and p.shape[2:]==(2,7) and (p[:,:,1]>-1).all()
            and all(np.isfinite(x).all() for x in (u,y,p)),"Invalid measurement or memory")
    n,width=p.shape[:2]
    data=jm.batch_data((u.repeat(width,0),y.repeat(width,0),p.reshape(-1,2,7)),"cpu")
    out=[]
    for trio in zip(*(d.split(384) for d in data),strict=True):
        out.append(torch.stack([net(*trio) for net in models]).mean(0))
    score=torch.cat(out).double().numpy().reshape(n,width)
    require(np.isfinite(score).all(),"Non-finite likelihood ratio")
    return score


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    train(**vars(p.parse_args()))
