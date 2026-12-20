"""Read verified 15 Hz proprioceptive histories.

Only the earlier executed choice supplies a learning target. Separate
physical records for the evaluator allow checks on what the sensors mean.
Reconstruct each three-dimensional displacement independently of the
software used for the original summary.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np

import grasp_trace
from partial_execution import H,sha


@dataclass
class Traces:
    closure: np.ndarray
    pads: np.ndarray
    movement: np.ndarray
    jobs: np.ndarray

    def selected(self,choices):
        """The learning interface never returns true contact or position."""
        n,m,_=self.closure.shape
        if (choices.shape!=(n,) or not np.issubdtype(choices.dtype,np.integer)
                or np.any(choices<0) or np.any(choices>=m)):
            raise ValueError("Select exactly one past measurement per state")
        x=self.closure[np.arange(n),choices].copy()
        if not np.isfinite(x).all() or np.any((x<0.)|(x>1.)):
            raise ValueError("Invalid historical closure")
        return x


def _slot(q,key):
    return list(zip(*(q[v] for v in key),strict=True))


def extract(root,query,name,partial=False):
    eq=np.testing.assert_array_equal
    training=set(query["split"])=={"train"}
    held=set(query["split"])=={"held"}
    n,m,d=query["finger"].shape
    counts={"ten":10,"large":25,"small":23}
    if (name not in counts or d!=H or m!=counts[name] or (name=="ten" and not training)
        or (name=="small" and training)):
        raise ValueError("Check the trace source and split")
    if name=="ten":
        design,base=grasp_trace.freeze(root/"grip-design")
        folder=root/"fingerpath"
        incoming=root/"spectrum"
    else:
        folder=root/(("small" if name=="small" else "continuation")+("-cross" if held else "-archive"))
        incoming=root/("cross" if held else "tapes")
    ids={k:j for j,k in enumerate(_slot(query,("task","scene","call","cell")))}
    if len(ids)!=n:
        raise ValueError("Multiple copies of a measurement")
    grip=np.full((n,m,H),np.nan)
    pad=np.zeros((n,m,H+1),np.uint8)
    xyz=np.full((n,m,H+1,3),np.nan)
    job=np.zeros(n,int)
    kept=np.zeros(n,bool)
    selected=set(_slot(query,("task","scene")))
    sources=[]
    for f in sorted(folder.glob("*.npz")):
        parts=f.stem.split("-")
        if (parts[0],int(parts[1])) not in selected:
            continue
        with np.load(f,allow_pickle=False) as stream:
            z=dict(stream)
        if str(z["source"])!=sha(incoming/f.name):
            raise ValueError("Changed movement source")
        task,scene=str(z["task"]),int(z["scene"])
        if name=="ten":
            if str(z["spec"])!=design or str(z["tape"])!=sha(root/"tapes"/f.name):
                raise ValueError("Unverified dense recording")
            with np.load(incoming/f.name,allow_pickle=False) as old:
                if str(old["protocol"])!=base:
                    raise ValueError("Different practice signature")
                for k in ("task","scene","tick","objects","call"):
                    eq(z[k],old[k])
                eq(z["hand"][:,:,-1],old["sensor"][:,1:])
                eq(z["position"][:,:,-1],old["actual"][:,1:])
                eq(z["position"][:,0,0],old["actual"][:,0])
            cell=np.zeros_like(z["call"])
            measured=z["hand"][...,7]
            contacts=z["contact"]
            pos=z["position"]
        else:
            if not bool(z["verified"]):
                raise ValueError("Unverified simulation")
            cell=z["cell"]
            measured=z["outcome"][...,3]
            contacts=z["contacts"]
            pos=z["positions"]
        if measured.shape!=(len(cell),m,H):
            raise ValueError("Incomplete reading")
        sources.append(f.name)
        for k,(call,variant) in enumerate(zip(z["call"],cell,strict=True)):
            idx=ids[(task,scene,int(call),int(variant))]
            if kept[idx]:
                raise ValueError("Second recording for same action")
            body=list(z["objects"]).index(query["body"][idx])
            pad[idx]=contacts[k,:,:,body]
            xyz[idx]=pos[k,:,:,body]
            grip[idx]=measured[k]
            job[idx]=int(z["job"])
            kept[idx]=True
    if not kept.any() or (not partial and not kept.all()):
        raise ValueError(f"Missing {n-int(kept.sum())} starting states")
    raw=xyz[kept]
    eq(raw[:,:,0],np.broadcast_to(raw[:,:1,0],raw[:,:,0].shape))
    eq(pad[kept,:,0],np.broadcast_to(pad[kept,:1,0],pad[kept,:,0].shape))
    movement=1000.*(raw-raw[:,:,:1])
    eq(movement[:,:,-1],query["displacement"][kept])
    if name!="ten":
        eq(pad[kept],query["contact"][kept])
    if not np.isfinite(grip[kept]).all() or not np.isfinite(movement).all():
        raise ValueError("Incomplete measurements")
    return Traces(grip[kept],pad[kept],movement,job[kept]),kept


def load(root,q,name):
    return extract(root,q,name)[0]
