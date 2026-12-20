"""Learn object motion or an action-specific correction to a grasp model.

The estimator consumes a current hand measurement, two camera tracks and a
proposed command. Optional forecast features come from the unchanged Praxis
plan, common to all choices. Training labels come from a marked source.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from continuation_learning import (channels, decode, diff, forest, join, response, TIMES, TREES)
from motion_baseline import evidence, rule
from recorded_motion import OBSERVED
from response_score import stable_mix

TARGETS = ("point", "gain", "residual")
VIEWS = ("hand", "images", "geometry", "video")


@dataclass
class Features:
    inputs: dict
    commanded: np.ndarray
    prior: np.ndarray

    def select(self, key):
        if key not in VIEWS:
            raise ValueError("Unrecognized camera features")
        x = np.concatenate([self.inputs[k] for k in VIEWS[:VIEWS.index(key)+1]], axis=-1)
        if not np.isfinite(x).all():
            raise ValueError("Invalid input")
        return x

    def take(self, ids, actions):
        return Features({k: x[ids, actions] for k, x in self.inputs.items()},
                        self.commanded[ids, actions], self.prior[ids, actions])

    def flatten(self):
        def flat(z):
            return z.reshape(-1, z.shape[-1])
        return Features({k: flat(x) for k, x in self.inputs.items()}, flat(self.commanded), flat(self.prior))


def encode(p):
    z = evidence(p)
    u, g = p["request"], p["finger"]
    n, count = u.shape[:2]
    def expand(*arrays):
        x = join(*arrays)
        return np.broadcast_to(x[:, None], (n, count, x.shape[-1]))
    def row(*arrays):
        return np.concatenate([a.reshape(n, count, -1) for a in arrays], axis=2)
    baseline = rule(p)
    state = p["hand"]
    distance = np.linalg.norm(u-z["relative"][:, None, None], axis=-1)
    now = channels(p["now"])
    forecast = channels(p["forecast"])
    arm = row(u[:, :, TIMES], g[:, :, TIMES], g.mean(-1), g.max(-1), g.min(-1),
              g[:, :, -1]-state[:, None, 7], g[:, :, 0]-state[:, None, 7],
              baseline["gate"], np.linalg.norm(u[:, :, -1], axis=-1))
    hand = row(expand(z["hand"], state[:, 3:]), arm)
    images = expand(now)
    geometry = row(expand(z["valid"], z["relative"], np.linalg.norm(z["relative"], axis=-1),
                          z["xyz"], z["gap"], z["angle"]),
                   distance[:, :, TIMES], distance.min(-1), np.argmin(distance, axis=-1))
    video = expand(forecast[:, 0]-now, diff(forecast[:, 0], forecast[:, 1]),
                   diff(now, forecast[:, 1]))
    return Features(dict(hand=hand, images=images, geometry=geometry, video=video),
                    u[:, :, -1], baseline["fall"])


def target(x, y, kind):
    if y.shape != x.commanded.shape:
        raise ValueError("Each training row needs exactly one measured 3D displacement")
    if kind == "gain":
        return response(y, x.commanded)
    if kind == "residual":
        return y-x.prior
    if kind == "point":
        return y
    raise ValueError("Unknown training target")


def restore(x, pred, kind):
    if kind == "gain":
        return decode(pred, x.commanded)
    if kind == "residual":
        return pred+x.prior
    if kind == "point":
        return pred
    raise ValueError("Unknown training target")


def weights(task, scene, ids):
    return stable_mix(task[ids], scene[ids], len(ids))*len(ids)


def fit(train, y, w, seed, kind="residual", view="geometry", trees=TREES):
    if kind == "residual" and view not in ("geometry", "video"):
        raise ValueError("The physical prior uses two calibrated cameras")
    if not np.isfinite(y).all() or not np.all(w > 0.):
        raise ValueError("Check training labels")
    return forest(seed, trees).fit(train.select(view), target(train, y, kind), sample_weight=w)


def infer(net, test, kind="residual", view="geometry"):
    flat = test.flatten()
    prediction = net.predict(flat.select(view))
    return restore(flat, prediction, kind).reshape(test.commanded.shape)


def run(train, test, y, w, seed, kind="residual", view="geometry", trees=TREES):
    return infer(fit(train, y, w, seed, kind, view, trees), test, kind, view)
