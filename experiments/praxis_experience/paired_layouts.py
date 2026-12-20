"""Paired estimates that respect reuse across environments, actions and practice."""
from __future__ import annotations

import numpy as np


def stratified(groups, repetitions, rng):
    groups = np.asarray(groups)
    assert groups.ndim == 1 and len(groups) and repetitions > 0
    counts = np.zeros((repetitions, len(groups)), np.uint16)
    levels = np.unique(groups)
    weights = np.zeros(len(groups))
    for g in levels:
        ix = np.flatnonzero(groups == g)
        weights[ix] = 1. / (len(ix) * len(levels))
        counts[:, ix] = rng.multinomial(len(ix), np.full(len(ix),1. / len(ix)), repetitions)
    return weights, weights * counts


class Paired:
    """Each cell is already averaged over matched conditions and noise."""
    def __init__(self, sources, tasks, repetitions=20000, seed=622765):
        self.sources, self.tasks = np.asarray(sources), np.asarray(tasks)
        rng = np.random.default_rng(seed)
        self.source, self.sboot = stratified(self.sources, repetitions, rng)
        self.target, self.tboot = stratified(self.tasks, repetitions, rng)

    def mean(self, a):
        return float(self.source @ a @ self.target)

    def interval(self, a):
        a = np.asarray(a)
        assert a.shape == (len(self.source), len(self.target)) and np.isfinite(a).all()
        draws = np.einsum("ij,ij->i", self.sboot @ a, self.tboot)
        return np.quantile(draws, [.025, .975]).tolist()

    def report(self, a):
        weighted = self.source @ a
        delta = {str(name):float(weighted[self.tasks == name].mean()) for name in np.unique(self.tasks)}
        v = np.asarray(list(delta.values()))
        return dict(mean=self.mean(a), interval=self.interval(a), by_task=delta,
                    without_one_task=((v.sum()-v)/(len(v)-1)).tolist() if len(v) > 1 else [])
