"""Test a predicted placement using positions, object dimensions and contact.

The simulator supplies object tracks, sizes and visible fixtures. The prompt
specifies target colours. The score receives no simulator outcomes. There is
no continuation search or simulated reward inside the controller.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations

import numpy as np

from response_design import GROUP


@dataclass(frozen=True)
class Goal:
    task: str
    table: float
    hold: int
    active: tuple[int, ...]
    half: tuple[float, ...]
    bowl: tuple[float, ...] = ()
    radius: float = 0.
    base: int = -1

    def evaluate(self, xyz, contact):
        """Boolean hold test for each proposal. Ties keep the earliest row."""
        assert xyz.shape[-1]==3 and xyz.shape[:-1]==contact.shape
        assert xyz.shape[-3] >= self.hold
        pos=xyz[..., -self.hold:, :, :]
        free=contact[..., -self.hold:, :] < .5
        def top(a,b,tol):
            rel=pos[...,a,:]-pos[...,b,:]
            centered=np.linalg.norm(rel[...,:2],axis=-1) < tol
            above=abs(rel[...,2]-self.half[a]-self.half[b])<.012
            return centered & above & free[...,a]
        if GROUP[self.task]=="bowl":
            def placement(k):
                r=np.linalg.norm(pos[...,k,:2]-np.asarray(self.bowl),axis=-1)
                z=pos[...,k,2]-self.table-self.half[k]
                if self.task=="block_out_of_bowl":
                    return (r>.13) & (np.abs(z)<.01) & free[...,k]
                low=(abs(z-.006)<.012) if self.task=="block_in_small_bowl" else (z<.03)
                return (r < self.radius-self.half[k]) & low & free[...,k]
            return np.logical_and.reduce([placement(k) for k in self.active]).all(-1)
        if self.task=="stack_three_blocks":
            # The instruction allows every order. One order must hold throughout.
            def tower(a,b,c):
                level=abs(pos[...,c,2]-self.table-self.half[c])<.01
                return (level & top(a,b,.025) & top(b,c,.025)).all(-1)
            return np.logical_or.reduce([tower(*order) for order in permutations(self.active)])
        tol=.015 if self.task=="stack_small_block" else self.half[self.base]
        return top(self.active[0],self.base,tol).all(-1)


def extract(env,names):
    task=env.task
    assert GROUP[task.name] in ("bowl","stack")
    sizes=tuple(float(env.model.geom(n).size[2]) for n in names)
    index=0
    base=-1
    if task.name in ("color_block_in_bowl","stack_color_blocks"):
        from praxis_sim.suite_hard import block_name
        labels=[w for w in env.prompt.lower().replace(".","").split() if w in task.colours]
        index=names.index(block_name(labels[0]))
        if task.name=="stack_color_blocks":
            base=names.index(block_name(labels[1]))
    if task.name in ("stack_small_block","stack_block"):
        base=1
    active=(index,)
    if task.name in ("two_blocks_in_bowl","stack_three_blocks"):
        active=tuple(range(len(names)))
    return Goal(task.name,float(task.cfg.table_top_z),int(task.hold_ticks),active,sizes,
                tuple(map(float,getattr(task,"bowl_xy",()))),float(getattr(task,"radius",0.)),base)


def align_fingers(previous, current, delay):
    """The gripper receives the originally requested finger command d steps later."""
    assert current.ndim==2 and current.shape[-1]==13
    assert 0<=delay<=len(previous)
    if not delay:
        return current.copy()
    issued=current.copy()
    issued[:,12]=np.concatenate((previous[-delay:,12],current[:,12]))[:len(current)]
    return issued
