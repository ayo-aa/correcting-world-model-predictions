"""One measured interaction per supplied starting state. Use the same rows for exact controls.

A learner selects a continuation without access to the camera reading at its
end. A rejected track removes that training observation. No retry is allowed.
A matched control uses exact displacement on the same retained interactions.
"""
from __future__ import annotations

import numpy as np

from continuation_learning import TREES
import motion_learner as learner
import motion_hypotheses as mix
import motion_evaluation as evaluation


def observations(train, camera, actions):
    n = len(actions)
    if (set(train["split"]) != {"train"} or n != len(train["scene"]) or
            actions.shape != (n,) or not np.issubdtype(actions.dtype, np.integer)):
        raise ValueError("Require one proposed action for each training decision")
    if np.any(actions < 0) or np.any(actions >= train["request"].shape[1]):
        raise ValueError("Unavailable action")
    ok = camera["ok"][np.arange(n), actions]
    if ok.dtype != bool or not ok.any():
        raise ValueError("No reliable measurements")
    rows = np.flatnonzero(ok)
    act = actions[ok]
    signal = camera["motion"][rows, act].copy()
    if not np.isfinite(signal).all():
        raise ValueError("A recorded camera measurement is missing")
    return rows, act, signal


def predictions(train, camera, actions, menu, tests, seed, variants, trees=TREES):
    """Supply one observation at selected rows to every learner, including the exact control."""
    rows, act, labels = observations(train, camera, actions)
    selected = menu.take(rows, act)
    w = learner.weights(train["task"], train["scene"], rows)
    for name, kind, view, truth in variants:
        y = train["displacement"][rows, act] if truth else labels
        if kind == "mix":
            net = mix.fit(selected, y, w, seed, view, trees=trees)
            outputs = {k: mix.expected(t.endpoints, mix.estimates(net, t, view)) for k, t in tests.items()}
        else:
            net = learner.fit(selected.features, y, w, seed, kind, view, trees)
            outputs = {k: learner.infer(net, t.features, kind, view) for k, t in tests.items()}
        yield name, rows, outputs


def candidates(p):
    return mix.prepare(evaluation.visible(p, "spatial"))


def partial(q, start=2100, size=16, task="peg_in_hole_6mm"):
    s = (q["task"] == task) & (q["split"] == "train") & (q["scene"] >= start) & (q["scene"] < start+size)
    if set(q["scene"][s]) != set(range(start, start+size)):
        raise ValueError("The selected training subset is incomplete")
    return s
