"""Post-hoc matched feedforward alternative to the recurrent likelihood reader.

The support encoder remains frozen. Each tick has exactly the original 17
per-joint features. Two dense layers operate independently at every tick.
Learned per-channel coefficients pool temporal means and maxima. Both horizon
lengths exercise all parameters. The joint vote, readout, initialization of
those heads, data generators and selection criterion match joint_match v2.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn

import joint_match as match
import joint_model as jm
from joint_response import require
from collect_response import sha

HERE = Path(__file__).resolve().parent
REFERENCE = "e5c45a411893e6d5f0483e5f8cd634eff6ae94411635059f3409699359834047"
STREAM = "8fc73d8ea75da982800c993bd575e85438619eff0fbc6e7d6f7035e63eea04d6"
FILES = (*match.FILES,"joint_match_control.py","joint_prefix.py","joint_scales.py",
         "joint_recall.py","joint_recall_prior.py","joint_stream.py","joint_identify.py")
STEPS,BATCH,EVERY = 1600,256,50
HORIZONS = (2,12)


class FeedForward(match.Matcher):
    def __init__(self):
        # Construct identical seeded vote/read heads, then discard the GRU.
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(match.INPUTS,72),nn.SiLU(),nn.Linear(72,24),nn.Tanh())
        self.pool = nn.Parameter(torch.full((2,24),.5))

    def aggregate(self, x):
        h = self.encode(x)
        return self.pool[0]*h.mean(1) + self.pool[1]*h.amax(1)

    def forward(self,u,y,theta):
        h = self.aggregate(match.features(u,y,theta))
        per = self.vote(h).reshape(len(u),7,8)
        return self.read(torch.cat((per.mean(1),per.amax(1)),1))[:,0]


def fingerprint(digest, tensors):
    for value in tensors:
        x = value.detach().contiguous().cpu().numpy()
        digest.update(str((x.dtype,x.shape)).encode())
        digest.update(memoryview(x).cast("B"))


def valid_hash(samples):
    digest = hashlib.sha256()
    for data in samples:
        fingerprint(digest,data)
    return digest.hexdigest()


@torch.inference_mode()
def logits(net, data):
    u,y,p,_ = data
    return torch.cat([net(*z) for z in zip(*(v.split(256) for v in (u,y,p)),strict=True)])


def one(seed, source, validation, steps=STEPS, batch=BATCH, every=EVERY, model=FeedForward):
    """Follow the CPU reference schedule and hash every sampled input and label."""
    begin = time.monotonic()
    torch.manual_seed(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed+1)
    net = model().to("cpu")
    opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0001)
    loss = nn.BCEWithLogitsLoss()
    digest = hashlib.sha256()
    best = None
    rows = []
    for step in range(steps+1):
        if step:
            net.train()
            u,y,p,t = match.sample(source,batch,2 if step%2 else 12,gen)
            fingerprint(digest,(u,y,p,t))
            cost = loss(net(u,y,p),t)
            opt.zero_grad(set_to_none=True)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
            schedule.step()
        if step%every==0 or step==steps:
            net.eval()
            with torch.inference_mode():
                metrics = [float(loss(logits(net,data),data[-1])) for data in validation]
            score = float(np.mean(metrics))
            rows.append([step,*metrics])
            require(np.isfinite(score),"Invalid validation score.")
            if best is None or score < best[0]:
                best = (score,step,{key:v.detach().cpu().clone() for key,v in net.state_dict().items()})
    return dict(seed=seed,loss=best[0],best=best[1],metrics=rows,seconds=time.monotonic()-begin,
                draws=digest.hexdigest(),parameters=sum(v.numel() for v in net.parameters())),best[2]


def reference(base):
    source = base/"fit-match-v2"
    require(sha(source/"complete.json")==REFERENCE,"Wrong recurrent reference.")
    record = json.loads((source/"complete.json").read_text())
    require(record["device"]=="cpu" and record["torch"]==str(torch.__version__)
            and (record["steps"],record["batch"],record["every"])==(STEPS,BATCH,EVERY)
            and record["seeds"]==list(match.SEEDS),"Changed sampler, optimizer or CPU environment.")
    return record,match.load(base,source)


def versions():
    return {k:sha(HERE/k) for k in FILES}


def train(base,dest):
    torch.set_num_threads(1)
    ref,_ = reference(base)
    require(not dest.exists(),"Supply a new destination.")
    dest.mkdir()
    report = dict(format="joint-match-control-v1",reference=REFERENCE,versions=versions(),
                  sources=match.sources(base),torch=str(torch.__version__),device="cpu",steps=STEPS,
                  batch=BATCH,every=EVERY,seeds=list(match.SEEDS),fits=[],
                  architecture="17 to 72 SiLU to 24 tanh, per-channel learned mean and maximum pooling",
                  capacity=dict(encoder=3096,heads=825,total=3921,encoder_dense_macs_per_joint_tick=2952,
                                pool_multiplies_per_joint=48),
                  selection="Lowest mean of two validation BCEs every fifty updates, earliest tie",
                  status="Exploratory comparison on previously examined motor banks.")
    train_set = jm.batch_data(match.preprocess(base,"train"),"cpu")
    valid = match.valid_samples(jm.batch_data(match.preprocess(base,"select"),"cpu"))
    report["validation"] = valid_hash(valid)
    for seed,r in zip(match.SEEDS,ref["fits"],strict=True):
        info,state = one(seed,train_set,valid)
        require(info["parameters"]==r["parameters"]==3921,"Changed capacity.")
        path = dest/f"feedforward-{seed}.pt"
        torch.save(state,path)
        info.update(file=path.name,sha=sha(path))
        report["fits"].append(info)
        print(seed,info["best"],info["loss"],info["seconds"],flush=True)
        (dest/"progress.json").write_text(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+"\n")
    require(versions()==report["versions"] and match.sources(base)==report["sources"],"Training source changed.")
    (dest/"progress.json").replace(dest/"complete.json")


def load(base,dest):
    report = json.loads((dest/"complete.json").read_text())
    require(report["format"]=="joint-match-control-v1" and report["reference"]==REFERENCE
            and report["sources"]==match.sources(base) and report["versions"]==versions()
            and (report["steps"],report["batch"],report["every"])==(STEPS,BATCH,EVERY)
            and [r["seed"] for r in report["fits"]]==list(match.SEEDS),"Changed training lineage.")
    models = []
    for fit in report["fits"]:
        path = dest/fit["file"]
        require(path.parent==dest and sha(path)==fit["sha"],"Changed weights.")
        model = FeedForward()
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        models.append(model.eval())
    return models


def validation_metrics(nets, samples, fits):
    """Reproduce the selected single-seed BCEs before opening the development inputs."""
    result = {}
    for k,data in zip(HORIZONS,samples,strict=True):
        raw = torch.stack([logits(net,data) for net in nets])
        labels = data[-1]
        loss = nn.BCEWithLogitsLoss()
        bces = [float(loss(z,labels)) for z in raw]
        expected = [next(r for r in fit["metrics"] if r[0]==fit["best"])[1+HORIZONS.index(k)] for fit in fits]
        np.testing.assert_array_equal(bces,expected)
        ensemble = raw.mean(0)
        result[str(k)] = dict(n=len(labels),positives=int(labels.sum()),individual_bce=bces,
                              ensemble_bce=float(loss(ensemble,labels)),
                              ensemble_correct=int(((ensemble>0)==labels.bool()).sum()))
    result["mean_bce"] = float(np.mean([result[str(k)]["ensemble_bce"] for k in HORIZONS]))
    return result


def development(scores,flag,slot,local,memories,commands,truth):
    from scipy.special import logsumexp
    import joint_scales
    import joint_identify
    p = joint_scales.posterior(scores,np.zeros(len(scores)))
    logit = np.column_stack((scores-np.log(scores.shape[1]),np.zeros(len(scores))))
    logp = logit-logsumexp(logit,axis=1,keepdims=True)
    nll = -logp[np.arange(len(flag)),np.where(flag,slot,scores.shape[1])]
    mass = 1.-p[:,-1]
    yes = p[:,-1] < .5
    hit = yes & (p[:,:-1].argmax(1)==slot)
    brier = (mass-flag)**2
    summary = dict(nll=float(nll.mean()),brier=float(brier.mean()),
                   correct=int(hit[flag].sum()),wrong=int((yes & ~hit)[flag].sum()),
                   false_accepts=int(yes[~flag].sum()),extreme_false_accepts=int((mass[~flag]>.999).sum()),
                   return_n=int(flag.sum()),novel_n=int((~flag).sum()))
    measures = dict(nll=nll,brier=brier,correct=hit.astype(float),accepted=yes.astype(float))
    if local is not None:
        # Forecast only the ten unseen measurements after a two-transition prefix.
        estimate = joint_scales.combine(p,memories,local)
        path = joint_identify.predict(commands,truth[:,0],estimate)
        error = np.abs(path[:,2:]-truth[:,3:]).mean((1,2))*1000
        summary.update(return_mrad=float(error[flag].mean()),novel_mrad=float(error[~flag].mean()))
        measures["error_mrad"] = error
    return summary,measures,p


def evaluate(base,dest):
    import joint_recall as study
    from joint_recall_prior import interval
    import joint_prefix
    torch.set_num_threads(1)
    target = dest/"development.json"
    raw_file = dest/"development.npz"
    require(not target.exists() and not raw_file.exists(),"Evaluation already saved.")
    ref,gru = reference(base)
    ctrl = load(base,dest)
    train_info = json.loads((dest/"complete.json").read_text())
    valid = match.valid_samples(jm.batch_data(match.preprocess(base,"select"),"cpu"))
    require(train_info["validation"]==valid_hash(valid),"Validation pairs changed.")
    validation = {name:validation_metrics(nets,valid,data["fits"]) for name,nets,data in
                  (("gru",gru,ref),("feedforward",ctrl,train_info))}
    report = dict(format="joint-match-comparison-v1",control=sha(dest/"complete.json"),
                  reference=REFERENCE,validation=validation,stream=STREAM,versions=versions(),
                  local=dict(noise=.002,nodes=321),development={},interval=dict(unit="27 paired banks",
                  replicates=20000,seed=study.SEED+91),notes=[
                  "The test uses the original 27 development pairs with prior odds one to one.",
                  "Both methods reuse identical frozen recurrent support estimates and noisy queries.",
                  "Only the second network changes. The physical features already include temporal information.",
                  "Two measurements leave ten forecast targets. Twelve measurements permit recognition only.",
                  "Feedforward minus GRU deltas use raw fractions and mrad. Intervals condition on the layouts.",
                  "No bounded histories, task scores or behavioral tests enter this comparison."])
    require(sha(base/"runs/joint-stream-test-v1/complete.json")==STREAM,"Unexpected development measurements.")
    _,mem,queries,sources,targets = study.inputs(base,"test")
    require(mem.shape==(2592,8,2,7) and targets.shape==(432,3),"Wrong paired history dimensions.")
    flag,slot = study.labels(len(mem))
    blocks = np.arange(len(mem))//96
    saved = dict(sources=sources,targets=targets)
    for k in HORIZONS:
        q,y = study.prefix_pair(queries,k)
        local = joint_prefix.infer(q,y,noise=.002,nodes=321) if k==2 else None
        commands,truth = (v.repeat(2,axis=0) for v in (queries[0],queries[2]))
        result,measures = {},{}
        for name,nets in (("gru",gru),("feedforward",ctrl)):
            scores = match.log_ratio(nets,q,y,mem)
            summary,measures[name],p = development(scores,flag,slot,local,mem,commands,truth)
            summary["individual"] = [development(match.log_ratio([net],q,y,mem),flag,slot,local,
                                                   mem,commands,truth)[0] for net in nets]
            saved[f"{name}_{k}_logits"] = scores
            saved[f"{name}_{k}_probability"] = p
            result[name] = summary
        contrast = {}
        masks = {"all":np.ones(len(flag),bool),"return":flag,"novel":~flag}
        for label,mask in masks.items():
            items = {}
            for key in measures["gru"]:
                if (key=="correct" and label!="return") or (key=="accepted" and label=="all"):
                    continue
                delta = measures["feedforward"][key]-measures["gru"][key]
                item = interval(delta,mask,blocks)
                if key in ("correct","accepted"):
                    item.update(feedforward_only=int((delta[mask]>0).sum()),gru_only=int((delta[mask]<0).sum()))
                items[key] = item
            contrast[label] = items
        result["feedforward_minus_gru"] = contrast
        report["development"][str(k)] = result
    np.savez_compressed(raw_file,**saved)
    report["predictions"] = sha(raw_file)
    target.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print("Development comparison",sha(target))
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    parser.add_argument("dest",type=Path)
    parser.add_argument("--evaluate-only",action="store_true")
    args = parser.parse_args()
    if not args.evaluate_only:
        train(args.base,args.dest)
    evaluate(args.base,args.dest)
