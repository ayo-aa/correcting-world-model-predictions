"""Paired, stratified inference for fixed selective-practice contrasts.

Each arm supplies three target movements and any number of paired effects.
Primary bootstrap draws resample entire arms within the five assigned groups.
Changed-arm summaries weight groups 0, 1, 2 and 3 equally. The combined family
weights groups 2 and 3 equally. Ordinary repetitions form their own group.

The crossed sensitivity independently resamples twelve layouts within each
of nine fixed tasks. A layout receives the same multiplicity across groups,
arms, target slots and effects. Each draw preserves equal task weights within
group, then applies the same fixed group weights. An empty group/task cell
makes that group's crossed draw undefined. Summaries report complete draws.

Inputs are fixed differences. For expected random comparators these intervals
condition on the supplied matching frequencies. A population bootstrap that
estimates those frequencies must rebuild its contrast in each draw. The public
iter_weights generator exposes the same randomization for a separate analysis.
No function reads observations, model files or task outcomes from disk.
"""
from __future__ import annotations

import numpy as np
from response_design import GROUPS

TASKS=tuple(GROUPS["bowl"]+GROUPS["stack"])
LAYOUTS=12
SEED=4310927
DRAWS=20000
SECTIONS={"changed":(0,1,2,3),"ordinary":(4,),"offset":(0,),"damping":(1,),"both":(2,3)}


def _require(value,message):
    if not value:
        raise ValueError(message)


def _integer(value,minimum):
    return isinstance(value,(int,np.integer)) and not isinstance(value,(bool,np.bool_)) and value>=minimum


def _groups(groups):
    g=np.asarray(groups)
    _require(g.ndim==1 and g.size and g.dtype.kind in "iu" and set(np.unique(g))==set(range(5)),
             "Supply all five integer groups 0 through 4, one label per arm.")
    return g.astype(np.int64,copy=True)


def iter_weights(groups,*,draws=DRAWS,seed=SEED,batch=128):
    """Yield (arm_counts, layout_counts) for successive replicate batches.

    Shapes are [batch,N] and [batch,108]. Every group keeps its original arm
    count. Every task has twelve total layout draws. Independent generators
    make results invariant to batch size. Counts are paired across all effects.
    """
    g=_groups(groups)
    _require(_integer(draws,2) and _integer(seed,0) and _integer(batch,1),"Invalid bootstrap options.")
    children=np.random.SeedSequence(int(seed)).spawn(5+len(TASKS))
    rng=[np.random.default_rng(s) for s in children]
    members=[np.flatnonzero(g==i) for i in range(5)]
    for start in range(0,int(draws),int(batch)):
        size=min(int(batch),int(draws)-start)
        arms=np.zeros((size,len(g)),np.int64)
        layouts=np.empty((size,len(TASKS)*LAYOUTS),np.int64)
        for i,idx in enumerate(members):
            arms[:,idx]=rng[i].multinomial(len(idx),np.full(len(idx),1./len(idx)),size=size)
        for task in range(len(TASKS)):
            layouts[:,task*LAYOUTS:(task+1)*LAYOUTS]=rng[5+task].multinomial(
                LAYOUTS,np.full(LAYOUTS,1./LAYOUTS),size=size)
        yield arms,layouts


class Paired:
    """Reuse a declared design across calls; each call uses identical bootstrap draws."""
    def __init__(self,goals,groups,*,draws=DRAWS,seed=SEED,batch=128):
        self.groups=_groups(groups)
        goal=np.asarray(goals)
        _require(goal.shape==(len(self.groups),3) and goal.dtype.kind in "iu"
                 and goal.min()>=0 and goal.max()<len(TASKS)*LAYOUTS,
                 "Expected three integer target layout IDs per arm, from 0 through 107.")
        _require(_integer(draws,2) and _integer(seed,0) and _integer(batch,1),"Invalid bootstrap options.")
        self.goals=goal.astype(np.int64,copy=True)
        self.goals.setflags(write=False);self.groups.setflags(write=False)
        self.draws,self.seed,self.batch=int(draws),int(seed),int(batch)
        self.members=[np.flatnonzero(self.groups==g) for g in range(5)]
        self.task=self.goals//LAYOUTS
        self.counts=np.array([np.bincount(self.goals[idx].ravel(),minlength=108) for idx in self.members])

    def _effects(self,effects):
        a=np.asarray(effects)
        _require(a.ndim in (2,3) and a.shape[:2]==self.goals.shape and a.dtype.kind in "fiu"
                 and a.size and np.isfinite(a).all(),"Supply finite real fixed differences [N,3] or [N,3,K].")
        return a.astype(float,copy=False).reshape(len(self.groups),3,-1)

    def _samples(self,x):
        """Return group-specific primary and crossed draws [5,draws,K]."""
        k=x.shape[-1]
        primary=np.empty((5,self.draws,k))
        crossed=np.full_like(primary,np.nan)
        arm_mean=x.mean(1)
        data=[]
        for idx in self.members:
            goal=self.goals[idx].ravel()
            local_arm=np.repeat(idx,3)
            values=x[idx].reshape(-1,k)
            per_task=[]
            for task in range(len(TASKS)):
                ids=np.flatnonzero(goal//LAYOUTS==task)
                per_task.append((local_arm[ids],goal[ids],values[ids]))
            data.append(per_task)
        cursor=0
        for arms,layouts in iter_weights(self.groups,draws=self.draws,seed=self.seed,batch=self.batch):
            n=len(arms)
            for group,idx in enumerate(self.members):
                primary[group,cursor:cursor+n]=arms[:,idx]@arm_mean[idx]/len(idx)
                total=np.zeros((n,k))
                valid=np.ones(n,bool)
                for cell_arm,cell_layout,values in data[group]:
                    weights=arms[:,cell_arm]*layouts[:,cell_layout]
                    denominator=weights.sum(1)
                    valid &= denominator>0
                    # Keep invalid rows finite during accumulation, then exclude
                    # those rows from the complete crossed-group draws below.
                    total += (weights@values)/np.maximum(denominator,1)[:,None]
                total/=len(TASKS)
                crossed[group,cursor+np.flatnonzero(valid)]=total[valid]
            cursor+=n
        return primary,crossed

    def summarize(self,effects):
        """Return a dict of five population summaries plus design metadata.

        For [N,3], each population value is a single statistic dict. For
        [N,3,K], each is a list of K dicts in input order. Positive values retain
        the caller's definition of benefit. Intervals are marginal percentile
        intervals; simultaneous effects receive no multiplicity adjustment.
        by_task and omit_task contain fixed-group, equal-task point estimates.
        """
        x=self._effects(effects)
        scalar=np.ndim(effects)==2
        k=x.shape[-1]
        primary,crossed=self._samples(x)
        group_mean=np.stack([x[idx].mean((0,1)) for idx in self.members])
        task_mean=np.full((5,len(TASKS),k),np.nan)
        for g,idx in enumerate(self.members):
            for t in range(len(TASKS)):
                selected=self.task[idx]==t
                if selected.any():task_mean[g,t]=x[idx][selected].mean(0)
        result={"design":dict(arms=len(x),targets_per_arm=3,effects=k,draws=self.draws,seed=self.seed,
                             group_counts={str(g):len(idx) for g,idx in enumerate(self.members)},
                             group_layout_counts=self.counts.tolist(),
                             balanced_layouts_within_group=bool(np.all(self.counts==self.counts[:,:1])),
                             interval="Marginal paired percentile bootstrap with fixed supplied effects.",
                             conditional_on="Fixed tasks, practice scene pool, trained models and supplied paired contrasts.",
                             sensitivity="Independent target-layout multiplicities within task; fixed group and task weights.",
                             ordinary="Repeated ordinary-arm measurements; physical parameters are identical.",
                             comparator="Expected matched-random frequencies remain fixed unless the caller rebuilds contrasts.")}
        for name,groups in SECTIONS.items():
            ix=list(groups)
            p=primary[ix].mean(0)
            c=crossed[ix].mean(0)
            valid=np.isfinite(c).all(1)
            valid_n=int(valid.sum())
            ci=np.quantile(p,[.025,.975],axis=0)
            cross_ci=np.quantile(c[valid],[.025,.975],axis=0) if valid_n>=2 else None
            mean=group_mean[ix].mean(0)
            by_task=task_mean[ix].mean(0)
            cross_mean=by_task.mean(0)
            leave=np.stack([np.delete(by_task,t,axis=0).mean(0) for t in range(len(TASKS))])
            rows=[]
            for j in range(k):
                row=dict(mean=float(mean[j]),ci95=ci[:,j].tolist(),
                         bootstrap_se=float(p[:,j].std(ddof=1)),
                         crossed_mean=float(cross_mean[j]) if np.isfinite(cross_mean[j]) else None,
                         crossed_ci95=None if cross_ci is None else cross_ci[:,j].tolist(),
                         crossed_valid=valid_n,crossed_invalid=self.draws-valid_n,
                         arms=sum(len(self.members[g]) for g in groups),
                         observations=3*sum(len(self.members[g]) for g in groups),
                         groups=list(groups),group_weights=[1./len(groups)]*len(groups),
                         by_group={str(g):float(group_mean[g,j]) for g in groups},
                         by_task={task:float(by_task[t,j]) if np.isfinite(by_task[t,j]) else None
                                  for t,task in enumerate(TASKS)},
                         omit_task={task:float(leave[t,j]) if np.isfinite(leave[t,j]) else None
                                    for t,task in enumerate(TASKS)})
                rows.append(row)
            result[name]=rows[0] if scalar else rows
        return result


def summarize(effects,goals,groups,*,draws=DRAWS,seed=SEED,batch=128):
    """Summarize fixed paired contrasts using stratified arms and crossed layouts."""
    return Paired(goals,groups,draws=draws,seed=seed,batch=batch).summarize(effects)
