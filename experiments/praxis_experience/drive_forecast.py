"""Score transfer from independent opening movements to new target commands.

All fitting and model selection stay upstream. Inputs use the hypothesis order in
drive_control and the movement order in opening_probe. A decision distribution
describes repeated discrete actions. We average losses over those actions. Only
the robust candidate predicts a mean trajectory before evaluation.
"""
from __future__ import annotations

import numpy as np

from drive_control import HYPOTHESES
from opening_probe import LABELS
from paired_layouts import stratified

METRICS = ("pinch_mm", "width_mm", "joint_mm")
WIDTH_MM = 85.  # MuJoCo's DROID closure sensor clips 1 - width / 0.085.
SOURCES = 12
N = len(HYPOTHESES)
ASSIGNMENTS = 8
SHAPE = (SOURCES, SOURCES, N, ASSIGNMENTS, N+1)


def opening_targets(hand):
    """Convert opening_probe post-action hand measurements to XYZ and closure."""
    h = np.asarray(hand)
    if h.ndim == 6 and h.shape[1:] == (3, 4, 5, 12, 11):
        h = h.reshape(len(h), N, 5, 12, 11)
    if h.ndim != 5 or h.shape[1:] != (N, 5, 12, 11):
        raise ValueError("Expected an opening-probe batch with 11 hand fields.")
    return np.take(h, [4, 5, 6, 3], axis=-1)


def recombination():
    """Mark assignments where each source supplies a distinct nondefault factor."""
    active = np.array([(int(d != 0) | (int(c != 1) << 1) | (int(o != 1) << 2))
                       for d, (c, o) in HYPOTHESES])[:, None]
    second = np.arange(ASSIGNMENTS)[None, :]
    return ((active & second) != 0) & ((active & (7 ^ second)) != 0)


def _movements(practiced):
    seen = tuple(sorted(set(practiced)))
    if not seen or any(k not in range(len(LABELS)) for k in seen):
        raise ValueError("Specify the practiced probe indices.")
    rest = tuple(i for i in range(len(LABELS)) if i not in seen)
    groups = dict(other=tuple(i for i in rest if i != 0), original=(0,), all=tuple(range(5)),
                  unpracticed=rest, practiced=seen)
    # The stationary arm reuses the complete close/open waveform.
    if seen == (1,):
        groups.update(new_waveforms=(2, 3), stationary=(4,))
    return {name: ix for name, ix in groups.items() if ix}


def _trajectory_loss(observed, predicted):
    """Layout by truth by candidate by movement by metric, averaged over ticks."""
    p = np.asarray(predicted, dtype=float)
    if p.shape != observed.shape or not np.isfinite(p).all():
        raise ValueError("Each predictor must provide a finite trajectory for each hypothesis.")
    p = np.concatenate((p, p.mean(axis=1, keepdims=True)), axis=1)
    delta = p[:, None] - observed[:, :, None]
    pinch = 1000. * np.linalg.norm(delta[..., :3], axis=-1)
    width = WIDTH_MM * np.abs(delta[..., 3])
    return np.stack((pinch.mean(-1), width.mean(-1), np.hypot(pinch, width).mean(-1)), axis=-1)


def _probabilities(value, weights):
    """Collapse the balanced assignment axis before any layout sampling."""
    p = np.asarray(value, dtype=float)
    if (p.shape != SHAPE or not np.isfinite(p).all() or (p < 0.).any()
            or not np.allclose(p.sum(-1), 1., rtol=0., atol=2e-6)):
        raise ValueError(f"Expected probability rows of shape {SHAPE} with unit mass.")
    p = p / p.sum(-1, keepdims=True)
    return np.einsum("ijcak,sca->sijck", p, weights)


def _risks(loss, p):
    """Expected loss for each pair of independently resampled source layouts."""
    # The two GEMMs retain target, assignment subset, movement and metric axes.
    flat = loss.transpose(1, 2, 0, 3, 4).reshape(N*(N+1), -1)
    y = p.reshape(-1, N*(N+1)) @ flat
    return y.reshape(2, SOURCES*SOURCES, len(loss), len(LABELS), len(METRICS)).transpose(1, 2, 0, 3, 4)


def _controls(loss, weights):
    truth = np.arange(N)
    base = np.stack((loss[:, :, 0], loss[:, :, -1], loss[:, truth, truth]), axis=2)
    return np.einsum("tcgak,sc->tgsak", base, weights.sum(-1))


def _sample(tasks, draws, seed):
    """The initial row contains the exact empirical average for each axis."""
    rng = np.random.default_rng(seed)
    def axis(groups):
        mean, samples = stratified(groups, draws, rng)
        return np.vstack((mean, samples))
    lift = axis(np.zeros(SOURCES))
    tray = axis(np.zeros(SOURCES))
    target = axis(tasks)
    return (lift[:, :, None]*tray[:, None, :]).reshape(draws+1, -1), target


def _bootstrap(risks, controls, tasks, draws, seed):
    """Reuse the same independent three-axis draws in every paired comparison."""
    source, target = _sample(tasks, draws, seed)
    # Keep constant policies and predictor controls out of the large product.
    fixed = np.concatenate(controls, axis=1)
    head = (target @ fixed.reshape(len(tasks), -1)).reshape(len(target), *fixed.shape[1:])
    out = np.empty((len(target), len(risks), *fixed.shape[2:]))
    active = []
    for j, z in enumerate(risks):
        if np.all(z == z[:1]):
            out[:, j] = (target @ z[0].reshape(len(tasks), -1)).reshape(len(target), *z.shape[2:])
        else:
            active.append(j)
    if active:
        table = np.stack([risks[j] for j in active], axis=2).reshape(len(source[0])*len(tasks), -1)
        for i in range(0, len(target), 256):
            sl = slice(i, i+256)
            w = source[sl, :, None]*target[sl, None, :]
            batch = w.reshape(len(w), -1) @ table
            out[sl, active] = batch.reshape(len(w), len(active), *fixed.shape[2:])
    return out, head


def _estimate(x):
    q = np.quantile(x[1:], (.025, .975), axis=0)
    return {metric: dict(mean=float(x[0, k]), interval=q[:, k].tolist())
            for k, metric in enumerate(METRICS)}


def evaluate(observed, predicted, decisions, *, predictor_for=None, primary=None,
             target_tasks=None, practiced=(1,), draws=20000, seed=622765):
    """Return JSON-compatible errors and paired 95% layout bootstrap intervals.

    observed and each forecast have shape [layout, 12, 5, 12, 4]. Each decision
    has shape [12, 12, 12, 8, 13] in lift, tray, truth, assignment, choice order.
    A bit set in assignment 1, 2 or 4 sends arm, closing or opening to tray.
    The default target cohort comprises the 16 selection layouts. For another
    panel, supply one task label per target to give equal weight to each task.

    Access scores[subset][movement]["methods"][name]["error"]["pinch_mm"].
    Positive gains lower error. Positive excess over the true-condition forecast
    measures residual inference cost. Predictor error can make excess negative.
    The common_predictor comparison holds the primary method's predictor fixed.
    """
    y = np.asarray(observed, dtype=float)
    if y.ndim != 5 or y.shape[1:] != (N, 5, 12, 4) or not len(y) or not np.isfinite(y).all():
        raise ValueError("Expected finite post-action measurements [layout,12,5,12,4].")
    if (y[..., 3] < 0.).any() or (y[..., 3] > 1.).any():
        raise ValueError("Measured closure must be a fraction in [0,1].")
    if target_tasks is None:
        if len(y) != 16:
            raise ValueError("Provide target_tasks for a separate target panel.")
        target_tasks = ["cube_in_tray"]*16
    tasks = np.asarray(target_tasks, dtype=str)
    if tasks.shape != (len(y),) or (tasks == "").any():
        raise ValueError("Each target needs a task label.")
    if not decisions or not predicted or not isinstance(draws, int) or draws < 2:
        raise ValueError("Supply forecasts, probability tables and at least two resamples.")
    names = list(decisions)
    if primary is None:
        primary = "gru" if "gru" in decisions else names[0]
    overrides = dict(predictor_for or {})
    if primary not in decisions or not overrides.keys() <= decisions.keys():
        raise ValueError("Choose a declared primary method and valid predictor mappings.")
    mapping = {name: overrides.get(name, name if name in ("physical", "linear") else "gru")
               for name in names}
    models = list(dict.fromkeys(mapping.values()))
    if not set(models) <= predicted.keys():
        raise ValueError("Missing forecast array for a selected predictor.")
    common = mapping[primary]
    groups = _movements(practiced)
    subsets = {"all": np.ones((N, ASSIGNMENTS), bool), "recombined": recombination()}
    weights = np.stack([m / m.sum() for m in subsets.values()])
    losses = {model: _trajectory_loss(y, predicted[model]) for model in models}
    controls = [_controls(losses[model], weights) for model in models]
    tables, ids = [], {}
    for name in names:
        p = _probabilities(decisions[name], weights)
        for model in dict.fromkeys((mapping[name], common)):
            ids[name, model] = len(tables)
            tables.append(_risks(losses[model], p))
    samples, references = _bootstrap(tables, controls, tasks, draws, seed)
    scores = {}
    for s, subset in enumerate(subsets):
        scores[subset] = {}
        for group, indices in groups.items():
            z = np.take(samples[:, :, s], indices, axis=2).mean(axis=2)
            ref = np.take(references[:, :, s], indices, axis=2).mean(axis=2)
            a = z[:, ids[primary, common]]
            methods, comparisons, baseline = {}, {}, {}
            for i, model in enumerate(models):
                baseline[model] = {k: _estimate(ref[:, 3*i+j])
                                   for j, k in enumerate(("nominal", "robust", "oracle"))}
            for name, model in mapping.items():
                offset = 3*models.index(model)
                b = z[:, ids[name, model]]
                methods[name] = dict(error=_estimate(b), gain_over_nominal=_estimate(ref[:, offset]-b),
                                     gain_over_robust=_estimate(ref[:, offset+1]-b),
                                     excess_over_oracle=_estimate(b-ref[:, offset+2]))
                if name != primary:
                    comparisons[name] = dict(primary_gain=_estimate(b-a),
                                              common_predictor_gain=_estimate(z[:, ids[name, common]]-a))
            scores[subset][group] = dict(methods=methods, controls=baseline, paired=comparisons)
    return dict(scores=scores, primary=primary, predictor_for=mapping, common_predictor=common,
                movements={k: [LABELS[i] for i in v] for k, v in groups.items()},
                cells={k: int(mask.sum()) for k, mask in subsets.items()},
                assignments_to_tray=dict(arm=1, closing=2, opening=4),
                target_tasks={str(k): int((tasks == k).sum()) for k in np.unique(tasks)},
                lift_layouts=SOURCES, tray_layouts=SOURCES, draws=draws, seed=seed, width_mm=WIDTH_MM,
                candidate_order=[[d, c, o] for d, (c, o) in HYPOTHESES] + ["uniform_mean"])
