"""Recover an object position from camera tracks and a measured hand pose.

Camera and robot parameters come from the fixed Praxis simulation settings.
No reported object coordinates or contact labels are used. A rejected image pair
is flagged explicitly and never counted as a measured stationary object.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from response_data import PINCH

EXTERIOR = np.array([.15, .68, .48])
FOCUS = np.array([.58, 0., .16])
MOUNT = np.array([-.08, .03, .03])
CENTER = np.array([207.5, 111.5])
FOCAL_LENGTH = 117./np.tan(np.deg2rad([35., 31.]))
TILT = np.deg2rad(20.)
BASE = Rotation.from_euler("z", 45., degrees=True).as_matrix()
CONTACT_LIMIT = .09


def normalized(x):
    return x/np.linalg.norm(x, axis=-1, keepdims=True)


def orientation(forward, right):
    """World orientation of camera axes. Its third column points backward."""
    f = normalized(np.asarray(forward))
    r = normalized(np.asarray(right))
    return np.stack([r, np.cross(r, f), -f], axis=-1)


FIXED = orientation(FOCUS-EXTERIOR, np.cross([0., 0., 1.], EXTERIOR-FOCUS))
WRIST = orientation([np.sin(TILT), 0., np.cos(TILT)], [0., -1., 0.])


def frame(hand):
    if hand.shape[-1] != 8 or not np.isfinite(hand).all():
        raise ValueError("Supply the measured pose and grip")
    q = hand[..., 3:7].reshape(-1, 4)
    r = Rotation.from_quat(q, scalar_first=True).as_matrix().reshape(*hand.shape[:-1], 3, 3)
    flange = np.einsum("...ij,jk->...ik", r, BASE)
    return hand[..., :3], flange


def cameras(hand):
    origin, flange = frame(hand)
    wrist = origin+np.einsum("...ij,j->...i", flange, MOUNT)
    r = np.einsum("...ij,jk->...ik", flange, WRIST)
    return (np.stack([np.broadcast_to(EXTERIOR, wrist.shape), wrist], axis=-2),
            np.stack([np.broadcast_to(FIXED, r.shape), r], axis=-3))


def fingers(hand):
    p, rot = frame(hand)
    return p+PINCH*rot[..., 2]


def pixels(hand, points):
    origins, frames = cameras(hand)
    delta = points[..., None, :]-origins
    local = np.einsum("...ij,...i->...j", frames, delta)
    if np.any(local[..., 2] >= 0.):
        raise ValueError("A point lies behind a camera")
    return CENTER-local[..., :2]*[1., -1.]*FOCAL_LENGTH[:, None]/local[..., 2:]


def sightlines(hand, tracks):
    if tracks.shape[:-2] != hand.shape[:-1] or tracks.shape[-2:] != (2, 8):
        raise ValueError("Supply paired exterior and wrist observations")
    if not np.isfinite(tracks).all():
        raise ValueError("Use the visibility flag for missing colors")
    origins, axes = cameras(hand)
    xy = (tracks[..., 1:3]-CENTER)*[1., -1.]/FOCAL_LENGTH[:, None]
    local = normalized(np.concatenate((xy, -np.ones_like(xy[..., :1])), axis=-1))
    return origins, np.einsum("...ij,...j->...i", axes, local)


def position(hand, tracks):
    """Return closest-ray midpoint, quality indicators and a validity mask.

    Working distances are meters. The midpoint is meaningful only when
    both rays point toward the scene and their nearest points are close.
    """
    origins, d = sightlines(hand, tracks)
    base = origins[..., 1, :]-origins[..., 0, :]
    a, b = d[..., 0, :], d[..., 1, :]
    sim = (a*b).sum(-1)
    cross = np.clip(1.-sim**2, 0., 1.)
    along = ((a*base).sum(-1)-sim*(b*base).sum(-1))/np.maximum(cross, 1.e-9)
    other = sim*along-(b*base).sum(-1)
    front = origins[..., 0, :]+a*along[..., None]
    wrist = origins[..., 1, :]+b*other[..., None]
    mid = .5*(front+wrist)
    gap = np.linalg.norm(front-wrist, axis=-1)
    span = np.linalg.norm(mid-fingers(hand), axis=-1)
    seen = np.all(tracks[..., 0] > 0., axis=-1)
    ok = seen & (cross > .010) & (other > .02) & (other < 1.) & (along > .1) & (along < 2.)
    ok &= (gap < .04) & (mid[..., 2] > -.04) & (mid[..., 2] < .75)
    point = np.where(ok[..., None], mid, 0.)
    return dict(point=point, valid=ok, gap=gap, seen=seen, distance=span, sin2=cross,
                depth=along, range=other)


def tracked_motion(hand, tracks):
    """Compute endpoint displacement from two paired frames, measured in mm."""
    if hand.shape[-2:] != (2, 8):
        raise ValueError("Provide the two endpoint hand states")
    z = position(hand, tracks)
    x = z["point"]
    valid = z["valid"].all(-1)
    delta = (x[..., 1, :]-x[..., 0, :])*1000.
    return np.where(valid[..., None], delta, 0.), valid
