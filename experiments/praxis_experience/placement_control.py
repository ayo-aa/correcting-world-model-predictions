"""Apply a single observation to four possible 12-tick continuations.

All physical measurements available to the controller precede the extension
of the current history. All outcome fields belong to the external evaluator.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from compare_feedback import Past, lag_fit, load_model
from physical_gru import expand_memory
from placement_goal import align_fingers
from response_design import HISTORY, HORIZON as H, MAX_OBJECTS as K, choices
from transition_panel import pad, sha

RULES=("native","advance","both","sync")
POLICIES=("feedback","wrong","off","empty","timing")
METHODS=RULES+POLICIES
SOURCE=4


def menu(u):
    assert u.shape==(H,13)
    return choices(u, -1 if u[:,12].mean()>=.5 else 1)


def prior_record(past, source, idx):
    # Indexing the completed recording belongs to the evaluation harness.
    return past.sample(torch.tensor([source]),torch.tensor([idx]))


def observations(when, commanded, hand, position, size, proposals):
    """History of requests and measured poses. The delivery queue is private."""
    assert when>=HISTORY and len(commanded)==when
    assert len(position)==len(hand)==when+1
    window=slice(when-HISTORY,when+1)
    assert 0<len(size)<=K
    state=(np.asarray(commanded[-HISTORY:]),np.asarray(hand[window]),
           pad(np.asarray(position[window]),-2),pad(size,-2),np.arange(K)<len(size))
    x=tuple(torch.as_tensor(v,dtype=torch.float32).unsqueeze(0).expand(4,*v.shape) for v in state)
    return (*x,torch.as_tensor(proposals,dtype=torch.float32))


class Predictor:
    def __init__(self, folders):
        self.models={name:[] for name in ("gru","empty","known_delay")}
        self.hashes={}
        for folder in map(Path,folders):
            model,name,seed=load_model(folder)
            self.models[name].append((seed,model))
            self.hashes[folder.name]=sha(folder/"best.pt")
        for group in self.models.values():
            group.sort(key=lambda item:item[0])
            assert [seed for seed,_ in group]==[1729,2718,3141]

    @torch.inference_mode()
    def observe(self, label, record):
        assert label in METHODS
        if label=="sync":
            return int(lag_fit(*record)[0])
        if label in RULES:
            return None
        kind={"timing":"known_delay","empty":"empty"}.get(label,"gru")
        results=[]
        for seed,model in self.models[kind]:
            if label=="timing":
                z=lag_fit(*record).float()/2.-1.
                v=torch.stack([z,z.square(),z*0.,z*0.],-1)
                memory=v,torch.zeros_like(v)
            elif label in ("off","empty"):
                memory=(torch.zeros(1,4),torch.zeros(1,4))
            else:
                memory=model.observe(*record)[:2]
            results.append((model,expand_memory(memory)))
        return results

    @staticmethod
    @torch.inference_mode()
    def select(label, memory, target, u, original, issued, hand, pos, size):
        """All controllers operate on the same native proposals and measured data."""
        candidates=menu(u)
        passed=np.zeros(4,dtype=bool)
        prediction=np.zeros((4,H,K,4),np.float32)
        if label=="sync":
            return align_fingers(np.asarray(original[-HISTORY:]),u,memory),-1,passed,prediction
        if label in RULES:
            choice={"native":0,"advance":1,"both":3}[label]
        else:
            x=observations(len(issued),issued,hand,pos,size,candidates)
            estimates=[]
            for model,m in memory:
                _,displacement,logit=model(x,m)
                xyz=x[2][:,-1:, :]+displacement/20.
                estimates.append(torch.cat((xyz,logit[...,:1].sigmoid()),-1))
            prediction=torch.stack(estimates).mean(0).numpy()
            assert np.isfinite(prediction).all()
            passed=target.evaluate(prediction[...,:3],prediction[...,3])
            # All false, or a passing original, keeps the original command.
            choice=int(np.argmax(passed))
        return candidates[choice],choice,passed,prediction
