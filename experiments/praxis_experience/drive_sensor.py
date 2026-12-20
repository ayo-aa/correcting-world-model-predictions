"""Predict a gripper sensor response from its proposal, starting measurements and a hypothesis.

Fit each predictor on ordinary motions only. No delivered command, test label,
target object, simulator state or future measurement enters the predictor.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
import torch
from torch import nn

from collect_response import sha
from drive_response import DELAYS, REGIMES
from opening_probe import LABELS, versions

OFFSET = .1558
WIDTH = .085
NOMINAL = 0
HORIZON = 12
CHANNELS = (4, 5, 6, 3)
SEEDS = (1729, 2718, 3141)


def check(flag, note):
    if not flag:
        raise ValueError(note)


@dataclass(frozen=True)
class Proposals:
    past: np.ndarray
    before: np.ndarray
    request: np.ndarray

    def __post_init__(self):
        n = len(self.past)
        for v, dim in ((self.past, (n, 6, 13)), (self.before, (n, 7, 11)),
                       (self.request, (n, len(LABELS), HORIZON, 13))):
            check(v.shape == dim and np.isfinite(v).all(), "Invalid observation history or proposal")
        check(np.allclose(np.linalg.norm(self.before[..., 4:7] - self.before[..., :3], axis=-1),
                          OFFSET, rtol=0., atol=1.e-6), "Unexpected policy frame or pinch geometry")
        for v in (self.past[...,12], self.request[...,12]):
            check((v >= 0.).all() and (v <= 1.).all(), "Finger position outside the controller range")


def read(folder, role):
    """Only the fitting reader exposes ordinary responses for training."""
    folder = Path(folder)
    info = json.loads((folder/"complete.json").read_text())
    protocol = info["protocol"]
    check(info["verified"] and protocol["version"] == versions() and
          protocol["labels"] == list(LABELS) and protocol["delays"] == list(DELAYS)
          and protocol["regimes"] == [list(x) for x in REGIMES], "Opening protocol changed")
    ids = {"fit": sorted(41000+100*t+i for t in range(6) for i in range(20)),
           "select": list(range(42000,42016)),
           "practice": [43000+t*100+i for t in range(2) for i in range(12)]}
    rows = sorted([r for r in info["rows"] if r["role"] == role], key=lambda r:r["scene"])
    check([r["scene"] for r in rows] == ids[role], "Expected a full set of unique assigned layouts")
    values = []
    for row in rows:
        path = folder/row["file"]
        check(path.parent == folder and sha(path) == row["sha"], "Incomplete or changed data")
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["metadata"]))
            check(meta["verified"] and meta["protocol"] == protocol and
                  all(meta[k] == row[k] for k in ("role", "task", "scene")), "Unexpected record")
            hand = z["hand"]
            if role == "fit":
                hand = hand[0,0]
            else:
                hand = hand.reshape(12,5,12,11)
            values.append((z["past"],z["prior_hand"],z["requested"],hand[...,CHANNELS]))
    past, before, request, received = (np.stack(v) for v in zip(*values, strict=True))
    return Proposals(past,before,request), received, rows


def pinch(pose):
    """Map the wrist request to the nominal midpoint between the pads in metres."""
    matrix = pose[...,3:12].reshape(*pose.shape[:-1], 3, 3)
    u, _, vh = np.linalg.svd(matrix)
    u[..., :, -1] *= np.where(np.linalg.det(u @ vh) < 0., -1., 1.)[...,None]
    return pose[...,:3] + OFFSET*(u @ vh)[...,:,2]


def geometry(x):
    """Predict three delay responses and project the requested tool pose to pinch XYZ."""
    prior = pinch(x.past)[:,None].repeat(len(LABELS),1)
    future = pinch(x.request)
    bank = np.concatenate((prior,future),axis=2)
    return np.stack([bank[:,:,6-d:6-d+HORIZON] for d in DELAYS],axis=1)


def filtered(x):
    """Hypothesize four effects on a proposed request without reading executed commands."""
    desired = x.request[...,12]
    R = np.array(REGIMES)
    y = np.broadcast_to(x.past[:,-1,12,None,None], (len(desired), len(R), len(LABELS))).copy()
    out = []
    for k in range(HORIZON):
        target = desired[:,None,:,k]
        alpha = np.where(target >= y,R[None,:,None,0],R[None,:,None,1])
        y = np.where(alpha == 1., target, y + alpha*(target-y))
        out.append(y)
    return np.stack(out, -1)


def inputs(x, nominal=False):
    """Every model sees the same requested trajectory under the proposed interface."""
    u = x.request[:,None,...,12] if nominal else filtered(x)
    return u, np.broadcast_to(x.before[:,-1,3,None,None], u.shape[:-1])


def lowpass(u, y0, gain):
    y = y0
    out = []
    for k in range(HORIZON):
        y = y + gain*(u[...,k]-y)
        out.append(y)
    return np.stack(out,-1)


def linear_features(u, y0):
    """A causal distributed-lag model with an intercept and starting measurement."""
    steps = np.arange(HORIZON)
    j = steps[:,None]-steps
    return np.concatenate((np.where(j>=0,u[...,j.clip(0)],y0[...,None,None]),
                           np.ones((*u.shape,1))),axis=-1)


def static_fit(x, measured):
    check(measured.shape==(len(x.past),len(LABELS),HORIZON,4), "Use ordinary measurements only")
    u, y0 = inputs(x,True)
    y = measured[:,None,...,3]
    # A single calibrated mechanical time constant. Evaluate on whole movements.
    gains = np.linspace(.01,1.,199)
    mse = np.array([np.mean((lowpass(u,y0,g)-y)**2) for g in gains])
    phi = linear_features(u,y0).reshape(-1,HORIZON+1)
    lag = np.linalg.solve(phi.T@phi+.001*np.eye(HORIZON+1),phi.T@y.reshape(-1))
    return dict(gain=float(gains[np.argmin(mse)]),lag=lag.tolist())


class Closure(nn.Module):
    """A shared GRU forecasts closure from the proposed drive signal without teacher forcing."""
    def __init__(self,width=32):
        super().__init__()
        self.init = nn.Linear(1,width)
        self.core = nn.GRU(2,width,batch_first=True)
        self.head = nn.Linear(width,1)

    def forward(self,u,y0):
        previous = torch.cat((y0[:,None],u[:,:-1]),1)
        features = torch.stack((u,u-previous),-1)
        hidden,_ = self.core(features, self.init(y0[:,None]).tanh().unsqueeze(0))
        return self.head(hidden).squeeze(-1)


def tensors(x):
    u,y0 = inputs(x,True)
    return tuple(torch.tensor(a.copy(),dtype=torch.float32) for a in
                 (u.reshape(-1,HORIZON), y0.reshape(-1)))


def train(x, y, seed, steps=650):
    """Use a fixed update count and one of three independent initializations."""
    check(y.shape == (len(x.past),len(LABELS),HORIZON,4), "Use ordinary measurements only")
    torch.manual_seed(seed)
    model = Closure()
    u,y0 = tensors(x)
    target = torch.tensor(y[...,3].reshape(-1,HORIZON),dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.007, weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.0004)
    log = {}
    for step in range(1,steps+1):
        i = torch.randint(len(u),(96,))
        loss = (model(u[i],y0[i])-target[i]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step()
        schedule.step()
        if step in (1,50,100,250,500,steps):
            with torch.no_grad():
                log[step] = float(((model(u,y0)-target).abs().mean()*WIDTH*1000).item())
    return model.eval(), log


@torch.inference_mode()
def predict(x, static, models):
    """Return projected pinch XYZ and closure for each hypothesis and each movement."""
    bank = geometry(x)
    u, y0 = inputs(x)
    a = torch.tensor(u.reshape(-1,HORIZON),dtype=torch.float32)
    b = torch.tensor(y0.copy().reshape(-1),dtype=torch.float32)
    output = { "physical":lowpass(u,y0,static["gain"]),
               "linear":linear_features(u,y0)@np.array(static["lag"]),
               "gru":torch.stack([m(a,b) for m in models]).mean(0).numpy().reshape(u.shape)}
    result = {}
    for method, obs in output.items():
        array = np.empty((len(u),3,4,len(LABELS),HORIZON,4),dtype=np.float64)
        array[...,:3] = bank[:,:,None]
        array[...,3] = obs[:,None].clip(0.,1.)
        result[method] = array.reshape(len(u),12,len(LABELS),HORIZON,4)
    return result


def load(folder):
    info = json.loads((folder/"model.json").read_text())
    networks = []
    for file,digest in info["models"].items():
        check(sha(folder/file) == digest,"Training checkpoint changed")
        m = Closure()
        m.load_state_dict(torch.load(folder/file,map_location="cpu",weights_only=True))
        networks.append(m.eval())
    check(len(networks)==len(SEEDS),"Missing ensemble member")
    return info["static"], networks


def fit(folder,dest,steps=650):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x, y, rows = read(folder,"fit")
    dest.mkdir(parents=True, exist_ok=False)
    info = dict(models={}, errors_mm={}, scenes=[r["scene"] for r in rows],
                data=sha(folder/"complete.json"), program=sha(Path(__file__)),
                static=static_fit(x,y), steps=steps, measured="ordinary", seeds=SEEDS)
    for seed in SEEDS:
        net, log = train(x,y,seed,steps)
        name = f"closure-{seed}.pt"
        torch.save(net.state_dict(),dest/name)
        info["models"][name] = sha(dest/name)
        info["errors_mm"][seed] = log
        info["parameters"] = sum(p.numel() for p in net.parameters())
        print(seed, log, flush=True)
    (dest/"model.json").write_text(json.dumps(info,indent=2,sort_keys=True)+"\n")
    return info


if __name__=="__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--steps",type=int,default=650)
    fit(**vars(p.parse_args()))
