"""Extract matched, pre-decision features and sealed motion targets from Praxis."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np


@dataclass
class Panel:
    data:dict
    meta:list
    task:np.ndarray
    seed:np.ndarray
    group:np.ndarray
    split:np.ndarray
    horizon:np.ndarray

    def __getitem__(self,k):
        return self.data[k]

    def index(self,h):
        return list(self.horizon).index(h)


def load_data(root):
    root=Path(root)
    info=json.loads((root/"audit.json").read_text())
    meta=info["episodes"]
    assert info["summary"]["passed"]==len(meta)==info["summary"]["expected"]
    tasks=[];seeds=[];groups=[];splits=[];parts={}
    for group,description in enumerate(meta):
        f=root/(description["name"]+".npz")
        with np.load(f,allow_pickle=False) as x:
            m=json.loads(str(x["metadata"]))
            if m!=description or not m["passed"] or m["maximum_error"]!=0:
                raise ValueError(f"Unverified recording {f}")
            if group==0:
                hor=x["horizons"]
            np.testing.assert_array_equal(x["horizons"],hor)
            k=m["eligible"]
            assert k>0 and np.all(np.diff(x["tick"])>=hor.max())
            np.testing.assert_array_equal(x["call"],np.arange(k))
            tasks.extend([m["task"]]*k)
            seeds.extend([m["scene"]]*k)
            groups.extend([group]*k)
            splits.extend([m["split"]]*k)
            for key in x.files:
                if key in ("metadata","horizons"):continue
                a=x[key]
                if len(a)!=k or not np.isfinite(a).all():
                    raise ValueError((f,key))
                parts.setdefault(key,[]).append(a)
    data={key:np.concatenate(x) for key,x in parts.items()}
    assert len(tasks)==info["summary"]["eligible"]
    return Panel(data,meta,np.array(tasks),np.array(seeds),np.array(groups),
                 np.array(splits),hor)


def motion(panel,h):
    """Use maximum block displacement and unpadded named objects."""
    j=panel.index(h)
    obj=(panel["objects"][:,j].astype(float)-panel["object0"])*1000.
    hand=(panel["hand"][:,j,:3].astype(float)-panel["hand0"][:,:3])*1000.
    goal=(panel["commands"][:,h-1,:3].astype(float)-panel["hand0"][:,:3])*1000.
    movable=np.arange(obj.shape[1])[None,:]<np.where(panel.task=="stack_three_blocks",3,1)[:,None]
    assert set(tuple(m["names"]) for m in panel.meta)=={("blue_peg","board"),("red_cube","green_block","blue_block")}
    obj=np.where(movable[:,:,None],obj,0.)
    return dict(displacement=np.linalg.norm(obj,axis=2).max(1),object_delta=obj[:,:3],
                hand_delta=hand,command_delta=goal,residual=hand-goal,
                grip=panel["hand"][:,j,-1].astype(float))
