"""Evaluate response memory across disjoint task/scene pairs. No fitted test parameters."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import torch
from learned_response import TASKS, H, READ, BASE, FIT, WORLDS, SEEDS, read, MotionCorrection, signature


def estimates(model,query,probe,actual,unrelated):
    n=query.shape[0]
    prediction=lambda obs:model(query,signature(probe,obs)[:,None])
    # Fit a discrete observation delay directly from the probe only.
    # Do not give the estimator the set of possible test-time delays.
    delay=torch.arange(5)
    indices=(torch.tensor(READ)[None]-1-delay[:,None]).clamp(min=0)
    diffs=(probe[:,indices]-actual[:,None]).square().sum((-1,-2))
    lag=diffs.argmin(-1)
    simple=query[torch.arange(n),:,H-1-lag,:]
    return {"prior":model(query),"memory":prediction(actual),
            "wrong":prediction(unrelated),"delay":simple,"command":query[:,:,-1]}


def measures(pred,y,x):
    # The six targets use commanded coordinates alone. Their values are hidden
    # when the observation and the memory update are chosen.
    e=(pred-y).norm(dim=-1).mean(-1)
    relative=((pred[:,::2]-pred[:,1::2])-(y[:,::2]-y[:,1::2])).norm(dim=-1).mean(-1)
    targets=x[:,:6,-1]
    forecast=(targets[:,:,None]-pred[:,None]).norm(dim=-1)
    truth=(targets[:,:,None]-y[:,None]).norm(dim=-1)
    choices=(forecast==forecast.amin(-1,keepdim=True)).float()
    cost=((truth*choices).sum(-1)/choices.sum(-1)).mean(-1)
    regret=cost-truth.amin(-1).mean(-1)
    return torch.stack((e,relative,cost,regret),-1)


def direction(root,folder,source,target):
    p,obs,pids,pcall=read(root,source,"eval")
    u,y,qids,_=read(root,target,"eval")
    assert len(set(pids.tolist()))==len(set(qids.tolist()))==8
    control=torch.where(pcall==0)[0]
    assert len(control)==8
    ordered=torch.equal(pids[control],torch.arange(2200,2208))
    assert ordered
    # Blocks consist of one peg scene and one different stack scene used in
    # opposite directions. The same first movement is reused across all calls.
    group=(qids-2200)^(4 if target==TASKS[1] else 0)
    i=control[(qids-2200)^4]
    assert bool((pids[i]!=qids).all())
    models=[]
    for seed in SEEDS:
        m=MotionCorrection()
        m.load_state_dict(torch.load(folder/f"{source}-{seed}.pt",map_location="cpu",weights_only=True))
        models.append(m.eval())
    results={}
    for cohort,worlds in [("unseen",range(len(FIT),len(WORLDS))),("normal",[BASE]),("fit",range(len(FIT)))]:
        out=[]
        for w in worlds:
            # Interchange fast and slow responses from the exact same
            # physical source command while keeping pad friction unchanged.
            f,d=WORLDS[w]
            other=WORLDS.index((f,4-d if d != 2 else 0))
            assert w != other
            for m in models:
                estimate=estimates(m,u[:,3:],p[i,0],obs[i,w,0],obs[i,other,0])
                values=torch.stack([measures(pred,y[:,w,3:,-1],u[:,3:]) for pred in estimate.values()])
                out.append(torch.stack([values[:,group==g].mean(1) for g in range(8)]))
        result=torch.stack(out).reshape(len(worlds),len(SEEDS),8,len(estimate),4)
        assert torch.isfinite(result).all()
        results[cohort]={k:v.numpy() for k,v in zip(estimate.keys(),result.unbind(3),strict=True)}
    return results,len(qids)


def seed_blocks(effects):
    """Pairs i and i xor 4 use the same two simulator and sampling seeds."""
    if effects.shape[0] != 8:
        raise ValueError("Expected eight reciprocal pairs")
    return (effects[:4]+effects[4:])/2


def contrast(effects):
    blocks=seed_blocks(effects)
    draws=np.array(list(itertools.product(range(4),repeat=4)))
    return {"gains_mm":effects.mean(0).tolist(),
            "pairs_better":(effects>0).sum(0).tolist(),
            "seed_blocks_better":(blocks>0).sum(0).tolist(),
            "interval_mm":np.quantile(blocks[draws].mean(1),[.025,.975],axis=0).T.tolist()}


def summarize(data):
    report={}
    for condition,table in data.items():
        a={k:v.mean((0,1)) for k,v in table.items()}
        assert a["memory"].shape==(8,4)
        means={k:v.mean(0).tolist()for k,v in a.items()}
        contrasts={}
        for k in ("prior","wrong","delay","command"):
            effect=a[k]-a["memory"]
            contrasts[k]=contrast(effect)
        report[condition]={"means_mm":means,"advantage_of_memory":contrasts}
    return report


@torch.no_grad()
def score(root,folder):
    torch.set_num_threads(1)
    output={"fields":["hand_endpoint_error","opposite_action_effect_error",
                "goal_distance","choice_regret"],"unit":"mm","paired_scenes":8,
                "training_repetitions":list(SEEDS),"support":"first original movement on another task and layout",
                "seed_blocks":4,"intervals":"Descriptive percentile ranges from all 256 block resamples"}
    combined=[]
    for source,target in (TASKS,TASKS[::-1]):
        results,count=direction(root,folder,source,target)
        output[target]=summarize(results)
        output[target]["target_windows"]=count
        combined.append(results)
    overall={c:{k:(v+combined[1][c][k])/2 for k,v in values.items()}
             for c,values in combined[0].items()}
    output["overall"]=summarize(overall)
    (folder/"paired_results.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
    np.savez_compressed(folder/"effects_by_scene.npz",**{f"d{i}_{c}_{k}":v for i,z in enumerate(combined)
                        for c,table in z.items() for k,v in table.items()})
    for c in overall:
        print(c,{k:np.round(v,4).tolist()for k,v in output["overall"][c]["means_mm"].items()})
    for k in ("prior","delay"):
        print(k,output["overall"]["unseen"]["advantage_of_memory"][k])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("weights",type=Path)
    args=p.parse_args()
    score(args.root,args.weights)
