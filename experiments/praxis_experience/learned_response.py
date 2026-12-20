"""Learn a transferable hand-response correction from one earlier movement.

Only the loader knows setting IDs. Both fitting and support use the source task.
The destination is a different task and scene. The 8 query movements are never
offered as probes. Each fork starts from the recorded state. This estimates a
local hand response, not an object forecast or a full episode success rate.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import torch
from torch import nn
from arm_branches import perturb, WORLDS, FIT, MOVES, BASE

TASKS=("peg_in_hole_6mm","stack_three_blocks")
H=12
READ=(3,6,12)
SEEDS=(327,431,532)


def read(root,task,split):
    root=Path(root)
    arm=root/"experience-arm-v1"
    tape=root/"experience-tapes-v1"
    audit=root/"praxis-audit-14498238"
    if not arm.exists():
        arm,tape,audit=(root/x for x in ("arm","tapes","audit"))
    data=[]
    indices=range(2100,2132) if split=="train" else range(2200,2208)
    for scene in indices:
        file=f"{task}-{scene}.npz"
        with np.load(arm/file) as a,np.load(tape/file)as t,np.load(audit/file)as r:
            m=json.loads(r["metadata"].item())
            assert m["passed"] and m["split"]==split and m["task"]==task and m["scene"]==scene
            assert m["digest"]==t["original_sha"].item()==a["original_sha"].item()
            assert a["nominal_bitwise"].item() and a["source_job"].item()==m["job"]
            assert a["task"].item()==task and a["scene"].item()==scene
            for k,v in [("worlds",WORLDS),("moves",MOVES),("tick",r["tick"]),("call",r["call"])]:
                np.testing.assert_array_equal(a[k],v)
            assert tuple(a["horizons"][:3])==READ
            assert not a["flags"][...,2].any()
            pose=t["pose"]
            cmds=np.stack([perturb(pose[i:i+w]) for i,w in zip(a["tick"],t["proposed"][a["call"]],strict=True)])
            np.testing.assert_array_equal(cmds[:,0,:H],r["commands"][:,:H,:12])
            sensor=a["sensor"][:,:,:,:3,:3]
            np.testing.assert_array_equal(sensor[:,BASE,0],r["hand"][:,:3,:3])
            origin=r["hand0"][:,:3]
            x=(cmds[:,:,:H,:3]-origin[:,None,None])*1000
            y=(sensor-origin[:,None,None,None])*1000
            data.append((x,y,np.repeat(scene,len(x)),a["call"]))
    return tuple(torch.as_tensor(np.concatenate(p),dtype=torch.float32 if i<2 else torch.long)
                 for i,p in enumerate(zip(*data,strict=True)))


def signature(u,y):
    # Per-observation normalized agreement of hand motion with every
    # preceding command. Future query outcomes never enter here.
    z=torch.cat((torch.zeros_like(u[:,:1]),u),dim=1)
    r=torch.tensor(READ,device=u.device)
    past=z[:,(r[:,None]-torch.arange(H+1,device=u.device)).clamp(min=0)]
    length=(past[:,:,:1]-past).norm(dim=-1).amax(-1,keepdim=True).clamp(min=1.)
    return ((past-y[:,:,None]).norm(dim=-1)/length).clamp(max=4.).flatten(1)


class MotionCorrection(nn.Module):
    """The prior and observation-dependent residual share one response filter."""
    def __init__(self):
        super().__init__()
        self.base=nn.Parameter(torch.zeros(H+1))
        self.adapt=nn.Sequential(nn.Linear(3*(H+1),48),nn.GELU(),nn.Linear(48,H+1))
        nn.init.zeros_(self.adapt[-1].weight)
        nn.init.zeros_(self.adapt[-1].bias)

    def forward(self,query,support=None):
        logits=self.base if support is None else self.base+self.adapt(support)
        # A convex sum over the original state and the twelve query commands.
        return (logits.softmax(-1)[...,1:,None]*query.flip(-2)).sum(dim=-2)


def fit(tr,seed,steps=1200):
    torch.manual_seed(seed)
    x,y,scene,_=tr
    model=MotionCorrection()
    for phase in ("prior","residual"):
        params=[model.base] if phase=="prior" else list(model.adapt.parameters())
        model.base.requires_grad_(phase=="prior")
        opt=torch.optim.Adam(params,lr=.06 if phase=="prior" else .004)
        for _ in range(400 if phase=="prior" else steps):
            q=torch.randint(len(x),(192,))
            s=torch.randint(len(x),(192,))
            keep=scene[q]!=scene[s]
            q,s=q[keep],s[keep]
            w=torch.randint(len(FIT),(len(q),))
            a=torch.randint(3,11,(len(q),))
            probe=torch.randint(3,(len(q),))
            z=signature(x[s,probe],y[s,w,probe]) if phase=="residual" else None
            pred=model(x[q,a],z)
            err=pred-y[q,w,a,-1]
            loss=(err.square().sum(-1)+.09).sqrt().mean()
            if not torch.isfinite(loss):raise ValueError("non-finite loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model.eval()


def train(root,out):
    out.mkdir(parents=True,exist_ok=True)
    for t in TASKS:
        tr=read(root,t,"train")
        print(t,"training windows",len(tr[0]),flush=True)
        for seed in SEEDS:
            path=out/f"{t}-{seed}.pt"
            if path.exists():raise FileExistsError(path)
            model=fit(tr,seed)
            torch.save(model.state_dict(),path)
            print(t,seed,hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    train(args.root,args.out)
