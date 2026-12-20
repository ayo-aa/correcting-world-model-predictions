"""Learn a local action response from observations of an unfinished movement.

For each commanded motion write the measured object displacement y as
a bounded multiple of the planned fingertip displacement u plus an offset.
Estimate the multiplier and offset from the observation history and the
proposed controls. This lets an estimator trained on one realized action
at each decision evaluate a different candidate at a new decision.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from continuation_data import INPUTS, project
from partial_execution import GRID, H

FEATURES = ("hand", "now", "recent", "history", "future", "raw", "error")
SEEDS = (61981, 19001, 44839)
TREES = 96
WEIGHT = 40.
REGULARIZER = 9.
TIMES = (0, 2, 5, 8, 11)
RANDOM_DRAWS = 5
K = len(GRID)


def flat(x):
    return np.asarray(x).reshape(len(x), -1)


def join(*xs):
    return np.column_stack([flat(x) for x in xs])


def channels(z):
    """Encode the visible flag, centroid, log area and geometric quality."""
    return np.concatenate((z[..., :3], np.log1p(z[..., 3:4]), z[..., 4:6], z[..., 7:]), axis=-1)


def diff(x, y):
    """Return displacement only for tracks visible in both frames."""
    both = x[..., :1]*y[..., :1]
    return np.concatenate([both, both*(y[..., 1:4]-x[..., 1:4])], axis=-1)


def blocks(p):
    if set(p) != set(INPUTS):
        raise ValueError("Supply only permitted observations and the original proposal")
    tip = p["pinch"]
    hand = p["hand"]
    r = p["request"][:, 0]
    g = p["finger"][:, 0]
    observed = np.concatenate([p["past"], p["now"][:, None]], axis=1)
    images = channels(observed)
    dream = channels(p["dream"])
    uv = project(tip[:, [0, 3, 9]])
    pos = images[:, :, 0, 1:3]
    gap = (pos-uv)*images[:, :, 0, :1]
    radial = np.linalg.norm(gap, axis=-1)
    # Current information. All candidate-independent features use the initial
    # proposed trajectory known at the start of execution.
    state = join(tip[:, -1], hand[:, -1, 3:8], r[:, TIMES], g[:, TIMES],
                 g.mean(1), g.min(1), g.max(1), np.linalg.norm(r[:, -1], axis=-1))
    now = join(images[:, -1], gap[:, -1], radial[:, -1])
    # History ends at tick nine. Commands 0..8 are the only executed rows.
    old = [0, 3, 6, 8]
    shift = (tip[:, -1, None]-tip[:, old])*1000.
    sent = p["cmd"][:, :9, 12]
    reading = hand[:, 1:, 7]
    recent = join(shift, hand[:, old, 7], p["motion"][:, [2, 5, 8]],
                  sent[:, [0, 2, 5, 8]], (sent-reading)[:, [2, 5, 8]],
                  reading.max(1)-reading.min(1))
    history = join(images[:, :2], gap[:, :2], radial[:, :2],
                   diff(images[:, :2], images[:, 2:3]), gap[:, -1:]-gap[:, :2])
    # Predicted motion in the original, unmodified video over ticks 9..15.
    future = flat(diff(dream[:, 1], dream[:, 2]))
    # When history is available these encodings are exactly invertible.
    raw = flat(dream[:, :2])
    error = flat(images[:, 1:]-dream[:, :2])
    return dict(hand=state, now=now, recent=recent, history=history, future=future, raw=raw, error=error)


def encode(z, view, replacement=None):
    if view not in FEATURES:
        raise ValueError("Unknown view")
    keys = list(FEATURES[:FEATURES.index(view)+1])
    if view == "error":
        keys.remove("raw")
    if replacement is not None and view != "error":
        raise ValueError("Can only change the error in this diagnostic")
    pieces = [replacement if k == "error" and replacement is not None else z[k] for k in keys]
    a = join(*pieces)
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite information")
    return a


def changes(p, rows, actions):
    """Encode what the controller will actually request after the decision."""
    if not (rows.ndim == actions.ndim == 1 and len(rows) == len(actions)):
        raise ValueError("Need one action per row")
    if (actions < 0).any() or (actions >= K).any():
        raise ValueError("Unknown action")
    r = p["request"][rows, actions]
    g = p["finger"][rows, actions]
    delta = np.diff(r, axis=1, prepend=np.zeros_like(r[:, :1]))
    gated = (delta*g[..., None]).sum(1)
    near = (delta*(g[..., None] >= .5)).sum(1)
    return join(r[:, TIMES], g[:, TIMES], g.min(1), g.max(1), g.mean(1), gated, near,
                g[:, 0]-p["hand"][rows, -1, 7], g[:, -1]-p["hand"][rows, -1, 7],
                np.linalg.norm(r[:, -1], axis=-1))


def response(y, u):
    """Separate motion parallel to the commanded displacement from the remainder."""
    if y.shape != u.shape or y.shape[-1] != 3:
        raise ValueError("Require matching XYZ arrays")
    gain = ((y*u).sum(-1, keepdims=True)/((u*u).sum(-1, keepdims=True)+REGULARIZER)).clip(0., 1.)
    return np.concatenate([WEIGHT*gain, y-gain*u], axis=-1)


def decode(z, u):
    return z[..., :1]/WEIGHT*u+z[..., 1:]


def rows_for(n, design, seed):
    """Choose the training exposures before observing any continuation."""
    rows = np.arange(n)
    if design == "native":
        return rows, np.zeros(n, int)
    if design == "one":
        rng = np.random.default_rng(seed)
        return rows, rng.integers(1, K, size=n)
    if design == "full":
        return np.repeat(rows, K), np.tile(np.arange(K), n)
    raise ValueError("Unknown training policy")


def forest(seed, ntrees=TREES):
    return ExtraTreesRegressor(n_estimators=ntrees, max_features=.55, min_samples_leaf=3,
                               n_jobs=1, random_state=seed)


def fit_pooled(p, x, truth, weights, design, seed, transformed=True, ntrees=TREES):
    """The native version accepts a single outcome per training decision."""
    rows, actions = rows_for(len(x), design, seed)
    features = join(x[rows], changes(p, rows, actions))
    y = truth if design == "native" else truth[rows, actions]
    if y.shape != (len(rows), 3):
        raise ValueError("Check label access")
    u = p["request"][rows, actions, -1]
    z = response(y, u) if transformed else y
    return forest(seed, ntrees).fit(features, z, sample_weight=weights[rows])


def predict_pooled(net, p, x, all_actions, transformed=True):
    design = "full" if all_actions else "native"
    rows, actions = rows_for(len(x), design, SEEDS[0])
    z = net.predict(join(x[rows], changes(p, rows, actions)))
    u = p["request"][rows, actions, -1]
    y = decode(z, u) if transformed else z
    return y.reshape(len(x), -1, 3)


def fit_panel(p, x, truth, weights, seed, transformed=True, ntrees=TREES):
    """Learn from the complete set of matched interventions per state."""
    if truth.shape != (len(x), K, 3):
        raise ValueError("The full panel requires all continuations")
    z = response(truth, p["request"][:, :, -1]) if transformed else truth
    return forest(seed, ntrees).fit(x, flat(z), sample_weight=weights)


def predict_panel(net, p, x, transformed=True):
    z = net.predict(x).reshape(len(x), K, -1)
    return decode(z, p["request"][:, :, -1]) if transformed else z


def rules(p):
    r, g = p["request"], p["finger"]
    assert r.shape[1:] == (K, H, 3)
    delta = np.diff(r, axis=2, prepend=np.zeros_like(r[:, :, :1]))
    return dict(still=np.zeros_like(r[:, :, -1]), follow=r[:, :, -1],
                gated=(delta*(g[..., None] >= .5)).sum(2), smooth=(delta*g[..., None]).sum(2))
