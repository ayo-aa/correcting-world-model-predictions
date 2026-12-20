"""Paired inference for bounded memory trials on a fixed set of target tasks.

Each row of goal identifies one independent pair of practice histories.
All columns of that row, including both directions of a comparison, have
the same resampling multiplicity. The primary interval holds layouts fixed.
A sensitivity interval independently resamples the twelve target layouts
within each task. Shared targets get identical multiplicity in every row.

The sensitivity estimate normalizes the crossed weights within each task
and gives each represented task equal weight. The registered design balances
every column. On an unbalanced subset the sensitivity point estimate can
differ from the primary mean. Empty intersections have no defined ratio.
Only complete replicates contribute to that interval. Reports include their
count and return null for an interval with fewer than two complete draws.
"""
from __future__ import annotations

import numpy as np
from response_design import GROUPS

TASKS = GROUPS["bowl"] + GROUPS["stack"]
LAYOUTS = 12
SEED = 910621
REPS = 20000


def require(ok,message):
    if not ok:
        raise ValueError(message)


def _positive(value):
    return isinstance(value,(int,np.integer)) and not isinstance(value,bool) and value > 0


def _counts(rng, replicates, groups, size, batch):
    """Compact draws preserve a common randomization across all analyses."""
    counts = np.empty((replicates,groups,size),dtype=np.uint16 if size <= 65535 else np.int64)
    p = np.full(size,1./size)
    for start in range(0,replicates,batch):
        target = counts[start:start+batch]
        target[:] = rng.multinomial(size,p,size=target.shape[:2])
    return counts.reshape(replicates,groups*size)


class Paired:
    """Use one instance per experiment. Reuse it across outcomes and subsets."""

    def __init__(self, goal, replicates=REPS, seed=SEED, batch=128):
        goals = np.asarray(goal)
        require(goals.ndim == 2 and goals.size and goals.dtype.kind in "iu" and goals.min() >= 0
                and goals.max() < LAYOUTS*len(TASKS), "Expected an integer matrix of layout IDs from 0 to 107.")
        require(_positive(replicates) and replicates >= 2 and _positive(batch),
                "Use at least two replicates and a positive batch size.")
        require(isinstance(seed,(int,np.integer)) and not isinstance(seed,bool) and seed >= 0,
                "Use a nonnegative integer seed.")
        self.goal = goals.astype(np.int64,copy=True)
        self.goal.setflags(write=False)
        self.blocks, self.queries = self.goal.shape
        self.replicates, self.seed, self.batch = int(replicates),int(seed),int(batch)
        self._history = self._layout = None

    def _draws(self):
        if self._history is None:
            # Separate generators keep both sequences invariant to batching.
            a,b = np.random.SeedSequence(self.seed).spawn(2)
            self._history = _counts(np.random.default_rng(a),self.replicates,1,self.blocks,self.batch)
            self._layout = _counts(np.random.default_rng(b),self.replicates,len(TASKS),LAYOUTS,self.batch)
        return self._history,self._layout

    def _columns(self, columns):
        axis = np.arange(self.queries)
        if columns is None:
            return axis
        if isinstance(columns,slice):
            ids = axis[columns]
        else:
            c = np.atleast_1d(columns)
            require(c.ndim == 1 and c.dtype.kind in "biu", "Use column indices or one boolean mask.")
            if c.dtype.kind == "b":
                require(c.shape == axis.shape, "Use one flag per query column.")
                ids = axis[c]
            else:
                ids = c
        require(ids.size and len(np.unique(ids)) == len(ids) and ids.min() >= 0 and ids.max() < self.queries,
                "Use unique valid query indices and a nonempty selection.")
        return ids.astype(np.int64,copy=False)

    def balance(self, columns=None):
        """Report task and layout representation for the selected query conditions."""
        ix = self._columns(columns)
        goal = self.goal[:,ix]
        counts = np.bincount(goal.ravel(),minlength=len(TASKS)*LAYOUTS).reshape(len(TASKS),LAYOUTS)
        totals = counts.sum(1)
        return dict(blocks=self.blocks,n=goal.size,columns=ix.tolist(),
                    represented_tasks=int(np.count_nonzero(totals)),layouts=int(np.count_nonzero(counts)),
                    balanced_tasks=bool(np.all(totals==totals[0])),
                    balanced_layouts=bool(np.all(counts==counts[0,0])),
                    task_counts={t:int(v) for t,v in zip(TASKS,totals,strict=True)},
                    layout_counts=counts.ravel().tolist(),
                    distinct_history_layout_pairs=sum(len(np.unique(r)) for r in goal))

    def _data(self, delta, columns):
        ix = self._columns(columns)
        d = np.asarray(delta)
        require(d.ndim in (2,3) and d.shape[0] == self.blocks and d.dtype.kind in "fiub" and d.size,
                "Use a matrix [blocks,queries] or stack [blocks,queries,effects].")
        if d.shape[1] == self.queries:
            d = d[:,ix]
        require(d.shape[1] == len(ix) and np.isfinite(d).all(),
                "Supply one finite observation per assigned query and effect.")
        return self.goal[:,ix],d.astype(float,copy=False).reshape(self.blocks,len(ix),-1)

    def _bootstrap(self, goal, x):
        """Aggregate repeated history-layout cells before constructing batch weights."""
        history,layout = self._draws()
        effects = x.shape[-1]
        primary = np.empty((self.replicates,effects))
        crossed = np.full_like(primary,np.nan)
        block_totals = x.sum(axis=1)
        # Sort by layout then history. A and B directions on the same layout
        # remain separate in rescues and losses, and share one bootstrap weight.
        code = (goal*self.blocks + np.arange(self.blocks)[:,None]).ravel()
        order = np.argsort(code,kind="stable")
        unique,first,counts = np.unique(code[order],return_index=True,return_counts=True)
        values = np.add.reduceat(x.reshape(-1,effects)[order],first,axis=0)
        lid,bid = np.divmod(unique,self.blocks)
        _,starts,task_sizes = np.unique(lid//LAYOUTS,return_index=True,return_counts=True)
        for i in range(0,self.replicates,self.batch):
            stop = min(i+self.batch,self.replicates)
            h = history[i:stop].astype(float)
            primary[i:stop] = (h@block_totals)/goal.size
            w = h[:,bid]*layout[i:stop,lid]
            totals = np.add.reduceat(w*counts,starts,axis=1)
            valid = (totals > 0).all(1)
            # Every task must have a defined mean for this draw. Skipping only
            # the absent task would change the target population.
            if not valid.all():
                w,totals = w[valid],totals[valid]
            if len(w):
                # Sum signed counts before dividing. Exactly tied binary
                # outcomes then cancel even across large shared clusters.
                estimate = np.zeros((len(w),effects))
                for j,(begin,size) in enumerate(zip(starts,task_sizes,strict=True)):
                    ix = slice(begin,begin+size)
                    estimate += (w[:,ix]@values[ix])/totals[:,j,None]
                crossed[i+np.flatnonzero(valid)] = estimate/len(starts)
        return primary,crossed

    def summarize(self, delta, columns=None, *, binary=False):
        """Summarize a matrix or a stack of paired differences.

        Pass all Q columns or just those selected by columns, in selected order.
        A full-width input always uses the original column order. Shape [B,Q]
        returns a dict. Shape [B,Q,D] returns a list of D dicts. Use binary=True
        for signed differences of success indicators or supply D boolean flags.
        Effects and intervals use the input units. For binary indicators a gain
        of .01 means one percentage point. Missing assigned outcomes fail.
        """
        goal,x = self._data(delta,columns)
        d = x.shape[-1]
        flags = np.asarray(binary)
        require(flags.dtype.kind == "b" and flags.shape in ((),(d,)), "Use a boolean or one flag per effect.")
        flags = np.broadcast_to(flags,(d,))
        require(np.isin(x[:,:,flags],[-1.,0.,1.]).all(), "Binary differences must be -1, 0 or 1.")
        p,c = self._bootstrap(goal,x)
        valid = np.isfinite(c).all(1)
        valid_n = int(valid.sum())
        ci = np.quantile(p,[.025,.975],axis=0)
        crossed = np.quantile(c[valid],[.025,.975],axis=0) if valid_n >= 2 else None
        task = goal//LAYOUTS
        means,omitted,n = {},{},{}
        for i in np.unique(task):
            name,mask = TASKS[i],task==i
            means[name] = x[mask].mean(0)
            omitted[name] = x[~mask].mean(0) if (~mask).any() else None
            n[name] = int(mask.sum())
        equal = np.mean(list(means.values()),axis=0)
        raw = x.mean((0,1))
        results = []
        for j in range(d):
            entry = dict(n=goal.size,blocks=self.blocks,mean=float(raw[j]),ci95=ci[:,j].tolist(),
                         crossed_mean=float(equal[j]),crossed_valid=valid_n,
                         crossed_ci95=None if crossed is None else crossed[:,j].tolist(),
                         replicates=self.replicates,seed=self.seed,task_counts=n.copy(),
                         by_task={t:float(v[j]) for t,v in means.items()},
                         omit_task={t:None if v is None else float(v[j]) for t,v in omitted.items()})
            if flags[j]:
                wins,losses = int(np.count_nonzero(x[:,:,j]>0)),int(np.count_nonzero(x[:,:,j]<0))
                entry.update(wins=wins,losses=losses,ties=goal.size-wins-losses)
            results.append(entry)
        return results[0] if np.ndim(delta)==2 else results
