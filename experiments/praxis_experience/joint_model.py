"""Infer a reusable joint response from one movement by predicting a different movement.

Every estimator uses joint angles and requested positions only. The training
objective sees actual positions from another task with the same mechanics.
No actuator parameter, identifier, scene label or task score enters the network.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

SEEDS=(1729,2718,3141)
METHODS=("gru","mlp")
NOISE=.001
PROBES=("ordinary","hold","proximal","distal","sweep","reversals")
DIM=7
H=12
F=12
HERE=Path(__file__).resolve().parent


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def check(value,note):
    if not value:
        raise ValueError(note)


def read(folder,role):
    """Load the two measured fields, joining observations by experiment and no outcome."""
    file=folder/"complete.json"
    manifest=json.loads(file.read_text())
    sizes={"fit":(120,65),"select":(16,17),"practice":(24,25),"test":(54,25)}
    n,m=sizes[role]
    check(manifest["role"]==role and manifest["N"]==m and tuple(manifest["options"])==PROBES
          and manifest["trials"]==n*m*6 and all(sha(HERE/k)==s for k,s in manifest["programs"].items()),
          "Unexpected sampling protocol, role or collector")
    rows=sorted(manifest["rows"],key=lambda r:r["scene"])
    check(len({r["scene"] for r in rows})==len(rows)==n,"Duplicate or absent layout")
    x,y=[],[]
    for row in rows:
        p=folder/row["file"]
        check(p.parent==folder and sha(p)==row["sha"] and row["role"]==role,
              "Changed or misplaced calibration trajectory")
        with np.load(p,allow_pickle=False) as z:
            check(int(z["scene"])==row["scene"] and str(z["role"])==role and str(z["task"])==row["task"],
                  "Wrong scene or task")
            x.append(z["joint"])
            y.append(z["observed"])
    x,y=np.stack(x),np.stack(y)
    check(x.shape==(n,6,13,7) and y.shape==(n,m,6,13,7) and np.isfinite(x).all() and np.isfinite(y).all(),
          "Invalid joint trajectory shape or value")
    return x,y,rows


def features(u,y):
    """One sequence per joint, with a joint indicator shared across tasks."""
    step=u[:,1:]-u[:,:-1]
    error=y-u
    dx=step/.02
    previous=torch.cat((torch.zeros_like(dx[:,:1]),dx[:,:-1]),1)
    scalar=torch.stack((dx,previous,error[:,1:]/.01,error[:,:-1]/.01,u[:,1:]/2.),-1)
    indic=torch.eye(DIM,dtype=u.dtype,device=u.device).expand(len(u),H,-1,-1)
    return torch.cat((scalar,indic),-1).transpose(1,2).reshape(-1,H,F)


class Observer(nn.Module):
    def __init__(self,kind="gru"):
        super().__init__()
        self.kind=kind
        if kind=="gru":
            self.encode=nn.GRU(F,32,batch_first=True)
            self.head=nn.Linear(32,2)
        elif kind=="mlp":
            self.encode=nn.Sequential(nn.Flatten(),nn.Linear(H*F,30),nn.Tanh())
            self.head=nn.Linear(30,2)
        else:
            raise ValueError(kind)

    def forward(self,u,measured):
        z=features(u,measured)
        hidden=self.encode(z)[1][0] if self.kind=="gru" else self.encode(z)
        raw=self.head(hidden).reshape(len(u),DIM,2).tanh()
        return torch.stack((.025*raw[:,:,0], .125+.725*raw[:,:,1]),1)


def forecast(command,initial,theta):
    """Integrate first-order servo errors from the initial observation at 15 Hz."""
    b,g=theta.unbind(1)
    rho=(-1./(1.5*(1.+g))).exp()
    # Sum the known geometric series as a triangular causal matrix.
    tick=torch.arange(H,device=command.device)
    order=tick[:,None]-tick
    powers=rho[:,None,None,:]**order.clamp_min(0)[None,:,:,None]
    weights=powers*(order>=0)[None,:,:,None]
    dx=command[:,1:]-command[:,:-1]
    initial_error=initial-command[:,0]
    drive=(1.-rho[:,None])*(b[:,None]-1.5*g[:,None]*dx)
    errors=torch.einsum("btki,bki->bti",weights,drive)
    errors=errors+(rho[:,None,:]**(tick[None,:,None]+1))*initial_error[:,None,:]
    return command[:,1:]+errors


def train_pair(source,batch):
    """Generate an ordered pair with different objectives under the same actuator response."""
    x,y=source
    dev=x.device
    task=torch.randint(6,(batch,),device=dev)
    other=(task+torch.randint(1,6,(batch,),device=dev))%6
    i=20*task+torch.randint(20,(batch,),device=dev)
    j=20*other+torch.randint(20,(batch,),device=dev)
    condition=torch.randint(1,65,(batch,),device=dev)
    condition[torch.rand(batch,device=dev)<.12]=0
    # Half the experience is routine, and three quarters of prediction targets are routine.
    p=torch.randint(1,6,(batch,),device=dev)
    p[torch.rand(batch,device=dev)<.5]=0
    k=torch.randint(1,6,(batch,),device=dev)
    k[torch.rand(batch,device=dev)<.75]=0
    u=x[i,p]
    previous=y[i,condition,p]
    noise=torch.randn_like(previous)*NOISE
    noise[:,0]=0.
    return u,previous+noise,x[j,k],y[j,condition,k]


def validation_pairs(x,y):
    """Cycle through different tray layouts with independent measurements on a fixed draw."""
    n=len(x)
    i,c,p=np.indices((n,y.shape[1],len(PROBES))).reshape(3,-1)
    j=(i+5)%n
    m=y[i,c,p].copy()
    m[:,1:]+=np.random.default_rng(632123).normal(0.,NOISE,size=m[:,1:].shape)
    return x[i,p],m,x[j,0],y[j,c,0]


def decompose(pair):
    u,y,future,target=pair
    return u,y,future,target[:,0],target[:,1:]


def train_one(kind,seed,source,selection,steps,batch,every,device):
    torch.manual_seed(seed)
    net=Observer(kind).to(device)
    optim=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.0003)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optim,steps,eta_min=.0002)
    before=time.monotonic()
    report=[]
    best=None
    for step in range(1,steps+1):
        net.train()
        u,y,next_u,start,actual=decompose(train_pair(source,batch))
        estimate=net(u,y)
        error=1000.*(forecast(next_u,start,estimate)-actual)
        loss=torch.nn.functional.smooth_l1_loss(error,torch.zeros_like(error),beta=1.)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        optim.step()
        schedule.step()
        if step%every==0 or step in (1,steps):
            net.eval()
            with torch.inference_mode():
                u,y,next_u,start,actual=decompose(selection)
                forecast_y=forecast(next_u,start,net(u,y))
                errors=(forecast_y-actual).abs().mean((1,2))*1000.
                v=errors.reshape(-1,len(PROBES)).mean(0).cpu().numpy()
                metric=float(v[0])
                check(np.isfinite(v).all(),"Nonfinite validation score")
                report.append(dict(step=step,by_probe=v.tolist(),ordinary_mrad=metric))
                if best is None or metric<best["score"]:
                    best=dict(step=step,score=metric,state={k:t.detach().cpu().clone() for k,t in net.state_dict().items()})
    info=dict(kind=kind,seed=int(seed),updates=steps,parameters=sum(p.numel() for p in net.parameters()),
              best_step=best["step"],best_mrad=best["score"],validation=report,seconds=time.monotonic()-before)
    return info,best["state"]


def batch_data(a,device):
    return tuple(torch.as_tensor(z,dtype=torch.float32,device=device) for z in a)


def run(runs,dest,device="cpu",steps=1600,batch=80,every=100,seeds=SEEDS,kinds=METHODS):
    check(steps>0 and batch>0 and every>0 and (device=="cpu" or torch.cuda.is_available()),"Invalid training request")
    torch.set_num_threads(1)
    train=runs/"joint-probe-fit-v1"
    val=runs/"joint-probe-select-v1"
    x,y,r=read(train,"fit")
    tasks=np.array([v["task"] for v in r]).reshape(6,20)
    check(len(np.unique(tasks))==6 and np.all(tasks==tasks[:,:1]),"Task order is incompatible with pair sampling")
    vs,vt,_=read(val,"select")
    selection=batch_data(validation_pairs(vs,vt),device)
    source=batch_data((x,y),device)
    dest.mkdir(parents=True,exist_ok=False)
    result=dict(program=sha(Path(__file__)),train=sha(train/"complete.json"),validation=sha(val/"complete.json"),
        device=torch.cuda.get_device_name(0) if device=="cuda" else "cpu",torch=str(torch.__version__),
        batch=batch,steps=steps,seeds=list(seeds),kinds=list(kinds),measure_noise=NOISE,fits=[])
    for kind in kinds:
        for seed in seeds:
            record,state=train_one(kind,seed,source,selection,steps,batch,every,device)
            path=dest/f"{kind}-{seed}.pt"
            torch.save(state,path)
            record.update(file=path.name,sha=sha(path))
            print(kind,seed,record["best_step"],round(record["best_mrad"],4),round(record["seconds"],2),flush=True)
            result["fits"].append(record)
            (dest/"progress.json").write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    (dest/"progress.json").replace(dest/"complete.json")
    return result


def load(folder,kind):
    result=json.loads((folder/"complete.json").read_text())
    check(result["program"]==sha(Path(__file__)) and result["steps"]==1600,"Changed training code or schedule")
    records=[r for r in result["fits"] if r["kind"]==kind]
    check([r["seed"] for r in records]==list(SEEDS),"Expected all three fits")
    nets=[]
    for r in records:
        path=folder/r["file"]
        check(sha(path)==r["sha"],"Changed estimator")
        net=Observer(kind)
        net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        nets.append(net.eval())
    return nets


@torch.inference_mode()
def infer(nets,u,y):
    check(u.shape==y.shape and u.shape[-2:]==(13,7),"Expected unmodified angle trajectories")
    a,b=batch_data((u.reshape(-1,13,7),y.reshape(-1,13,7)),"cpu")
    pieces=[]
    for start in range(0,len(a),512):
        pieces.append(torch.stack([net(a[start:start+512],b[start:start+512]) for net in nets]).mean(0))
    return torch.cat(pieces).numpy().reshape(*u.shape[:-2],2,7)


if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs",type=Path)
    cli.add_argument("dest",type=Path)
    cli.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    cli.add_argument("--steps",type=int,default=1600)
    cli.add_argument("--batch",type=int,default=80)
    cli.add_argument("--every",type=int,default=100)
    run(**vars(cli.parse_args()))
