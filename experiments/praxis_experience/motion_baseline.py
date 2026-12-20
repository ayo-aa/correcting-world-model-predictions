"""An untrained grasp and release approximation from two observed camera views.

The fingertip path supplies the commanded changes. A close object between
partially closed fingers can follow the hand. A released object can fall to
an approximate resting height. The model omits friction, support objects,
horizontal inertia and compliance. The fixed rules use no task names.
"""
from __future__ import annotations

import numpy as np

from recorded_motion import OBSERVED
from sensor_geometry import fingers, position

RADIUS = 35.
LEVEL = 25.
HZ = 15.


def validate(x):
    if set(x) != set(OBSERVED):
        raise ValueError("Pass only current measurements and the proposal")
    n = len(x["hand"])
    assert x["hand"].shape == (n, 8) and x["now"].shape == (n, 2, 8)
    assert x["request"].ndim == 4 and x["request"].shape[2:] == (12, 3)
    assert x["finger"].shape == x["request"].shape[:-1] and len(x["finger"]) == n
    assert x["forecast"].shape == (n, 2, 2, 8)
    if not all(np.isfinite(z).all() for z in x.values()):
        raise ValueError("Missing observation")


def evidence(x):
    validate(x)
    z = position(x["hand"], x["now"])
    hand = 1000.*fingers(x["hand"])
    distance = z["valid"][:, None]*(1000.*z["point"]-hand)
    return dict(valid=z["valid"], xyz=z["point"]*1000., hand=hand, relative=distance,
                gap=np.clip(z["gap"]*1000., 0., 50.), angle=z["sin2"])


def rule(x, radius=RADIUS, surface=LEVEL):
    """Simulate three simple forecasts on every proposed path, in millimeters."""
    current = evidence(x)
    grasp = x["hand"][:, 7]
    valid = current["valid"][:, None]
    dr = current["relative"][:, None, :]
    nearby = (np.linalg.norm(dr, axis=-1) <= radius)
    pinched = nearby & (grasp[:, None] > .1) & (grasp[:, None] < .90)
    u, g = x["request"], x["finger"]
    last = np.zeros_like(u[:, :, 0])
    out = np.zeros_like(last)
    held = np.broadcast_to(pinched, last.shape[:2]).copy()
    released = np.zeros_like(held, int)
    for i in range(u.shape[2]):
        target = u[:, :, i]
        delta = target-last
        distance = np.linalg.norm(last-(dr+out), axis=-1)
        command = g[:, :, i]
        take = (distance <= radius) & (command >= .5)
        drop = held & (command < .20)
        released = np.where(drop, 1, np.where(released > 0, released+1, 0))
        held = (held & ~drop) | take
        released = np.where(held, 0, released)
        out += held[..., None]*delta
        last = target
    flight = .5*9810.*(released/HZ)**2
    height = current["xyz"][:, None, 2]+out[..., 2]
    down = np.minimum(flight, np.maximum(height-surface, 0.))
    falling = out.copy()
    falling[..., 2] -= down
    diff = np.diff(u, axis=2, prepend=np.zeros_like(u[:, :, :1]))
    gate = (diff*(g[..., None] >= .5)).sum(2)
    return dict(gate=gate, contact=np.where(valid[..., None], out, gate),
                fall=np.where(valid[..., None], falling, gate), still=np.zeros_like(gate))
