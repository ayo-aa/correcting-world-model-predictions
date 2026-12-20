"""Learn when a small set of physical predictions fits a measured movement.

A hypothesis supplies a possible endpoint, conditional on the action and
current measurements. Learning assigns weight to each endpoint. The preferred
rule wins ties. A separate ablation allows equal support for indistinguishable
endpoints. The mixture and its mean imply different choices under distance loss.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.special import softmax

from continuation_learning import forest, TIMES, TREES
import motion_baseline as physics
import motion_learner as model
from response_memory import distances_to_goal

OPTIONS = ("fall", "contact", "still", "follow", "gate")
MEASUREMENT_MM = 5.


@dataclass
class Menu:
    endpoints: np.ndarray
    features: model.Features
    relative: np.ndarray

    def select(self, view):
        if view == "relative":
            return self.relative
        return self.features.select(view)

    def take(self, rows, act):
        return Menu(self.endpoints[rows, act], self.features.take(rows, act), self.relative[rows, act])


def prepare(p):
    x = physics.evidence(p)
    modes = physics.rule(p)
    r, g = p["request"], p["finger"]
    modes["follow"] = r[:, :, -1]
    endpoints = np.stack([modes[k] for k in OPTIONS], axis=-2)
    inputs = model.encode(p)
    n, count = g.shape[:2]
    dr = x["relative"]
    dist = np.linalg.norm(r-dr[:, None, None], axis=-1)
    gap = np.linalg.norm(dr, axis=-1)
    state = np.column_stack([x["valid"], dr, gap, x["xyz"][:, 2], x["hand"][:, 2], x["gap"], p["hand"][:, 7]])
    extents = np.linalg.norm(endpoints-endpoints[..., :1, :], axis=-1)
    relative = np.concatenate([
        np.broadcast_to(state[:, None], (n, count, state.shape[1])),
        r[:, :, TIMES].reshape(n, count, -1), dist[:, :, TIMES], dist.min(-1, keepdims=True),
        g[:, :, TIMES], g.mean(-1, keepdims=True), g.min(-1, keepdims=True), g.max(-1, keepdims=True),
        g[:, :, [0, -1]]-p["hand"][:, None, 7:8], extents], axis=-1)
    if not np.isfinite(relative).all():
        raise ValueError("Invalid geometry")
    return Menu(endpoints, inputs, relative)


def evidence(options, y, strategy="anchored", scale=MEASUREMENT_MM):
    """Use one observed outcome. A small or ambiguous gain retains the physical rule."""
    if y.shape != options.shape[:-2]+(3,) or scale <= 0 or not np.isfinite(y).all():
        raise ValueError("Check selected measurements")
    error = np.linalg.norm(options-y[..., None, :], axis=-1)
    if strategy == "anchored":
        # Give full mass to the anchor if the nearest alternative saves at most 5 mm.
        best = np.argmin(error, axis=-1)
        use = error[..., 0]-error.min(-1) > scale
        return np.eye(len(OPTIONS))[np.where(use, best, 0)]
    if strategy == "near":
        return softmax(-.5*(error/scale)**2, axis=-1)
    raise ValueError("Unknown hypothesis rule")


def fit(x, y, w, seed, view="relative", strategy="anchored", trees=TREES):
    if x.endpoints.ndim != 3 or np.any(w <= 0.) or len(y) != len(w):
        raise ValueError("Expected one selected observation for each training label")
    labels = evidence(x.endpoints, y, strategy)
    return forest(seed, trees).fit(x.select(view), labels, sample_weight=w)


def estimates(net, query, view="relative"):
    x = query.select(view)
    n, k, d = x.shape
    w = net.predict(x.reshape(n*k, d)).reshape(n, k, len(OPTIONS))
    if not np.isfinite(w).all() or (w < -1.e-10).any() or not np.allclose(w.sum(2), 1.):
        raise ValueError("Invalid weight")
    return w


def expected(endpoints, w):
    if endpoints.shape[:-1] != w.shape:
        raise ValueError("Provide a weight for every hypothesis and action")
    return np.einsum("baki,bak->bai", endpoints, w)


def price(endpoints, w, goal):
    loss = distances_to_goal(endpoints.swapaxes(1, 2), goal)
    return np.einsum("bkga,bak->bga", loss, w)
