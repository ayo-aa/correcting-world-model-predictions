"""Evaluate frozen first-window choices against paired recorded continuations.

A practice layout contributes one distribution over estimates for each true
delay. Rules sharing an observation use the same estimate in each comparison.
When two noisy estimates have unknown joint frequencies, their marginal
success probabilities still identify a paired mean and bounds on gains.
"""
from __future__ import annotations

import numpy as np

from paired_layouts import Paired


PRIMARY = "exact_direct_first"
SURFACES = ("base", "low", "high")
# A pair holds the actual delay and the index of the pad surface.
GROUPS = dict(all=[(d, s) for s in range(3) for d in range(5)],
              held=[(4, 1), (2, 2)], reverse=[(2, 1), (4, 2)],
              cross=[(2, 1), (4, 1), (2, 2), (4, 2)],
              ordinary=[(d, 0) for d in range(5)], interpolate=[(1, 0), (3, 0)])
PRIORS = (PRIMARY, "exact_recurrent_first", "exact_readout_first",
          "exact_direct_informative", "exact_recurrent_informative", "exact_readout_informative",
          "exact_direct_learned", "exact_recurrent_learned", "exact_readout_learned",
          "exact_direct_pregrasp", "exact_sparse_first", "exact_cleared_first",
          "noise_direct_first", "noise_recurrent_first", "noise_readout_first")


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _labels(y):
    y = np.asarray(y)
    _check(y.ndim == 4 and y.shape[1:] == (5, 5, 3) and len(y)
           and np.all((y == 0) | (y == 1)), "Expected binary layout by delay by offset by surface outcomes.")
    return y.astype(float)


def _cells(y, cells):
    return np.stack([y[:, d, :, s] for d, s in cells], 1)


def _lookup(values, delays, fallback):
    """Select a constant offset for each represented delay with smallest-index tie breaking."""
    result = fallback.copy()
    for d in np.unique(delays):
        result[d] = values[:, delays == d].sum((0, 1)).argmax()
    return result


def _validation(y, cells):
    lookup = y.sum((0, 3)).argmax(1)
    values = _cells(y, cells)
    held = GROUPS["held"]
    return dict(fixed=int(y.sum((0, 1, 3)).argmax()), lookup=lookup.tolist(),
                group_fixed=int(values.sum((0, 1)).argmax()),
                group_lookup=_lookup(values, np.asarray(cells)[:, 0], lookup).tolist(),
                held_lookup=_lookup(_cells(y, held), np.asarray(held)[:, 0], lookup).tolist())


def _bounds(y, delays):
    """Measure retrospective ceilings at increasing levels of condition information."""
    fixed = y.sum((0, 1)).astype(int)
    rates = [y[:, delays == d].sum(1) for d in np.unique(delays)]
    best = y.max(2)
    return dict(cases=int(best.size), fixed=fixed.tolist(), best_fixed=int(fixed.argmax()),
                best_delay_fixed=int(sum(row.sum(0).max() for row in rates)),
                common=int(y.sum(1).max(1).sum()), layout_delay=int(sum(row.max(1).sum() for row in rates)),
                layout_delay_surface=int(best.sum()), mixed=int((best != y.min(2)).sum()),
                native_rescuable=int((best > y[:, :, 0]).sum()), by_cell=y.sum(0).astype(int).tolist())


def _rules(scores, validation, best_fixed):
    """All model decisions precede averaging over possible practice observations."""
    n = len(scores["predictive"])
    shape = (n, 5)
    choices = {key: value.argmax(2) for key, value in scores.items()}
    controls = dict(sync=np.arange(5), native=0, validation=validation["fixed"],
                    validation_lookup=validation["lookup"], validation_group=validation["group_fixed"],
                    validation_group_lookup=validation["group_lookup"],
                    validation_held_lookup=validation["held_lookup"], best_fixed=best_fixed)
    controls.update({f"fixed_{i}": i for i in range(5)})
    for key in ("predictive", "direct"):
        controls["erased" if key == "predictive" else "direct_erased"] = scores[key].mean(1).argmax(1)[:, None]
    _check(not set(choices).intersection((*controls, "perfect", "direct_sync", "direct_first", "independent", "derangement",
                                         "exchanged")), "A model name overlaps a control.")
    choices.update({k: np.broadcast_to(v, shape) for k, v in controls.items()})
    return choices


def _expected(p, outcomes):
    """Average over measured delay within the source, target and condition."""
    return np.einsum("sce,nce->snc", p, outcomes)


def _marginals(matched, alternatives):
    """Bound joint events separately for each source, target, setting and random assignment."""
    total = np.zeros_like(matched)
    lower = np.zeros_like(matched)
    upper = np.zeros_like(matched)
    count = 0
    for other, shared in alternatives:
        count += 1
        total += other
        lower += np.maximum(0., matched - other)
        # Reusing the same stored measurement and rule gives identical outcomes.
        upper += np.where(shared, 0., np.minimum(matched, 1. - other))
    return total / count, lower / count, upper / count


class _Group:
    def __init__(self, y, delays, rules, stat):
        self.delays, self.rules, self.stat = delays, rules, stat
        self.tasks = {str(k): np.flatnonzero(stat.tasks == k) for k in np.unique(stat.tasks)}
        self.outcomes = {k: y[np.arange(len(y))[:, None, None], np.arange(len(delays))[None, :, None],
                              choices[:, None, :]] for k, choices in rules.items()}
        self.cache = {}

    def _count(self, x):
        value = float(self.stat.source @ x.sum((1, 2)))
        return float(round(value)) if abs(value - round(value)) < 1.e-10 else value

    def _effect(self, difference):
        # Every bootstrap unit keeps all its settings. Noise draws have
        # already been integrated within their original practice layout.
        delta = difference.mean(2)
        key = delta.tobytes()
        if key not in self.cache:
            self.cache[key] = self.stat.report(delta)
        return self.cache[key]

    def evaluate(self, probabilities, direct_first, perfect=False):
        p = probabilities[:, self.delays]
        outcome = self.outcomes["predictive"]
        matched = _expected(p, outcome)
        counts, by_task, by_cell, comparisons = {}, {}, {}, {}

        def record(name, result, lower=None, upper=None, changed=None):
            counts[name] = self._count(result)
            average = np.einsum("s,snc->nc", self.stat.source, result)
            by_task[name] = {k: float(average[idx].sum()) for k, idx in self.tasks.items()}
            by_cell[name] = average.sum(0).tolist()
            if lower is None:
                return
            difference = matched - result
            lo, hi = self._count(lower), self._count(upper)
            net = self._count(difference)
            identified = hi - lo < 1.e-9
            _check(-1.e-8 <= hi - lo and lo >= -1.e-8 and lo - net >= -1.e-8,
                   "The paired event bounds disagree with the marginal counts.")
            win_bounds = [max(0., v) for v in (lo, hi)]
            harm_bounds = [max(0., v - net) for v in (lo, hi)]
            comparisons[name] = dict(**self._effect(difference), net=net,
                                     gains=win_bounds[0] if identified else None,
                                     harms=harm_bounds[0] if identified else None,
                                     gain_bounds=win_bounds, harm_bounds=harm_bounds,
                                     changed=changed)

        record("predictive", matched)
        for name, observed in self.outcomes.items():
            if name == "predictive":
                continue
            # Both rules take the same estimated delay, including on noisy trials.
            other = _expected(p, observed)
            wins = _expected(p, outcome * (1. - observed))
            changed = self.rules["predictive"] != self.rules[name]
            changes = self._count(_expected(p, np.broadcast_to(changed[:, None, :], outcome.shape)))
            record(name, other, wins, wins, changes)
        if not perfect:
            truth = self.outcomes["predictive"][:, np.arange(len(self.delays)), self.delays]
            wins = matched * (1. - truth)
            actions = self.rules["predictive"]
            changed = actions[:, None, :] != actions[:, self.delays, None]
            record("perfect", np.broadcast_to(truth, matched.shape), wins, wins,
                   self._count(_expected(p, changed)))
            if direct_first is probabilities:
                for obj in (counts, by_task, by_cell, comparisons):
                    obj["direct_sync"] = obj["sync"]
            else:
                previous = _expected(direct_first[:, self.delays], outcome)
                record("direct_first", *_marginals(matched, [(previous, False)]))
                sync = _expected(direct_first[:, self.delays], self.outcomes["sync"])
                record("direct_sync", *_marginals(matched, [(sync, False)]))
            for name, assignments in (
                    ("derangement", [(self.delays + j) % 5 for j in range(1, 5)]),
                    ("independent", [(self.delays + j) % 5 for j in range(5)]),
                    ("exchanged", [4 - self.delays])):
                alternatives = ((_expected(probabilities[:, d], outcome), d == self.delays) for d in assignments)
                record(name, *_marginals(matched, alternatives))
        return dict(matched=counts["predictive"], counts=counts, counts_by_task=by_task,
                    counts_by_cell=by_cell, comparisons=comparisons)


def summarize(y, validation_y, scores, sources, policies, tasks, repetitions=20000):
    """Score fixed predictions with practice and target layouts resampled independently by task."""
    y, validation_y = _labels(y), _labels(validation_y)
    source, tasks = np.asarray(sources), np.asarray(tasks, dtype=str)
    _check(len(validation_y) == 16, "Supply the sixteen tray layouts for validation.")
    _check(source.ndim == 1 and len(source) and np.issubdtype(source.dtype, np.integer)
           and len(np.unique(source)) == len(source), "Supply unique practice layout IDs.")
    _check(tasks.shape == (len(y),) and isinstance(repetitions, (int, np.integer)) and repetitions > 0,
           "Supply one task per target and a positive resample count.")
    _check({"direct", "predictive"} <= scores.keys() and PRIMARY in policies, "Missing primary rules.")
    scores = {name: np.asarray(x, dtype=float) for name, x in scores.items()}
    _check(all(x.shape == (len(y), 5, 5) and np.isfinite(x).all() for x in scores.values()),
           "Expected finite scores for each layout, estimated delay and initial offset.")
    priors = {}
    for name in PRIORS:
        if name in policies:
            p = np.asarray(policies[name], dtype=float)
            _check(p.shape == (len(source), 5, 5) and (p >= 0).all() and np.allclose(p.sum(2), 1., rtol=1.e-6),
                   f"Invalid layout-conditional delay probabilities for {name}.")
            priors[name] = p / p.sum(2, keepdims=True)
    stat = Paired(source // 100, tasks, repetitions=int(repetitions))
    identity = np.broadcast_to(np.eye(5), (len(source), 5, 5))
    result = dict(primary=PRIMARY, layouts=len(y), validation_layouts=len(validation_y),
                  source_layouts=len(source), repetitions=int(repetitions), seed=622765,
                  task_order=sorted(map(str, np.unique(tasks))), surfaces=list(SURFACES),
                  notes=["Counts average over practice layouts and sum over targets and settings.",
                         "Paired differences use predictive success minus control success as a fraction.",
                         "Intervals resample practice and target layouts independently within task.",
                         "Unknown joint noise frequencies give bounds on gains and harms.",
                         "A repeated delay in an independent draw reuses its recorded estimate.",
                         "Sync uses the current estimator. Direct sync always uses the first direct observation.",
                         "Each group lookup uses tray outcomes for its represented delays and surfaces.",
                         "Other estimated delays use the all-surface tray lookup.",
                         "Best fixed and the other ceilings use target outcomes retrospectively."])
    for name, cells in GROUPS.items():
        delays = np.asarray(cells)[:, 0]
        observed = _cells(y, cells)
        validation = _validation(validation_y, cells)
        bounds = _bounds(observed, delays)
        group = _Group(observed, delays, _rules(scores, validation, bounds["best_fixed"]), stat)
        truth = group.evaluate(identity, identity, perfect=True)
        estimated = {k: group.evaluate(p, priors[PRIMARY]) for k, p in priors.items()}
        result[name] = dict(cells=[[SURFACES[s], d] for d, s in cells], validation=validation,
                            bounds=bounds, truth=truth, estimated=estimated)
    primary = result["all"]["estimated"][PRIMARY]["comparisons"]
    result["criteria"] = dict(physical_observation=all(primary[k]["interval"][0] > 0.
                                                      for k in ("erased", "direct_sync")),
                              predictive_supervision=primary["direct"]["interval"][0] > 0.)
    return result
