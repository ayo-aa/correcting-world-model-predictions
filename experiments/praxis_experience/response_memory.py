"""Predict how changing an action affects object motion after a short experiment.

One memory is a set of responses to alternative commands from a common state.
Grip readings update the weights of these memories. A follow-up action is
useful to the extent that its likely readings separate response predictions
on 24 *other* movements. A goal is supplied only after the weights are fixed.

Source episodes include simulator measurements of object displacement. Target
inputs are restricted to the proposal, the observed hand, the two camera views,
the forecast if enabled, and the returned probe readings. A separate ideal
marker comparison gets simulated object displacement on the same probes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

from response_data import AXIS, DIRECTIONS, GRIP, H, Q, TEST_ONLY, TRIALS, hand_position

N_NEAR = 24
VIEWS = ("proprio", "images", "forecast")
SENSE = ("grip", "marker")
POLICIES = ("active", "uncertain", "repeat", "fixed", "random")
SCALE = np.array([.12, .12])
WIDTH_MM = 12.
TEACHING = ("palm", "now", "dream", "request", "grip")
GLOBAL = ("palm", "now", "dream", "request", "grip", "task", "scene", "call", "cell")
COLS = np.array([2, 5, 8, 11])


def inputs(p):
    return {k: p[k] for k in TEACHING}


def features(p):
    """Build keys from information present before the first trial."""
    r, g, start = p["request"], p["grip"], p["palm"]
    n = len(r)
    assert r.shape == (n, len(TRIALS), H, 3)
    x = np.stack([hand_position(a) for a in start])
    pts = r[:, 0, COLS].clip(-150., 150.)
    # A rotation only changes the key through its effect on the pinch path.
    base = np.column_stack([(x[:, :2]-[.5, 0.])/.22, x[:, 2]/.045,
                            start[:, -1]/.19, g[:, 0, COLS]/.45,
                            pts.reshape(n, -1)/65.])
    image = p["now"].astype(float)
    future = p["dream"].astype(float)-image[:, None]
    # Thumbnail values are means of non-overlapping 16 by 16 pixel blocks.
    return dict(proprio=base, images=image.reshape(n, -1), forecast=future.reshape(n, -1))


def distances(a, b):
    # Physical scales are fixed. Match each view's contribution to an
    # expected squared RGB difference of 22 intensity levels for the
    # cameras or 15 intensity levels for changes in the videos.
    x, y = features(a), features(b)
    base = cdist(x["proprio"], y["proprio"], "sqeuclidean")
    def visual(k, width):
        return cdist(x[k], y[k], "sqeuclidean")/(x[k].shape[1]*width**2)
    images = base+visual("images", 22.)
    return dict(proprio=base, images=images, forecast=images+visual("forecast", 15.))


def retrieve(distance, group, k=N_NEAR):
    """Retrieve one decision per source episode."""
    if not np.isfinite(distance).all():
        raise ValueError("Nonfinite distances")
    groups = [np.flatnonzero(group == j) for j in np.unique(group)]
    if k > len(groups):
        raise ValueError("Not enough distinct episodes")
    best = np.column_stack([ids[distance[:, ids].argmin(1)] for ids in groups])
    gap = np.take_along_axis(distance, best, axis=1)
    order = gap.argsort(axis=1, kind="stable")[:, :k]
    score = np.take_along_axis(gap, order, axis=1)
    idx = np.take_along_axis(best, order, axis=1)
    # Choose an effective bandwidth independently at each query using the
    # spread of closest episodes. Keep a floor for nearly identical reaches.
    gap = score-score[:, :1]
    width = np.maximum(1., np.median(gap, axis=1, keepdims=True))
    weight = np.exp(-gap/width)
    return idx, weight/weight.sum(axis=1, keepdims=True)


def aimed(p):
    """Simple kinematic models. Each responds only to its own command sequence."""
    r, g = p["request"], p["grip"]
    # Contact persists as long as the requested closure exceeds one half.
    # Zero initial movement, then the sum of increments during closing.
    step = np.diff(r, axis=2, prepend=np.zeros_like(r[:, :, :1]))
    closed = (step*(g[..., None] >= .5)).sum(2)
    return dict(stationary=np.zeros_like(closed), hand=r[:, :, -1], gated=closed,
                smooth=(step*g[..., None]).sum(2))


def align(old_y, old_r, new_r):
    """Transport displacement along the new command while retaining residuals.

    Fit a bounded proportional component to each previous outcome. An object
    that stayed still has zero scale. The orthogonal residual allows falling
    or sliding without a corresponding gripper movement.
    """
    scale = (old_y*old_r).sum(-1, keepdims=True)/((old_r**2).sum(-1, keepdims=True)+9.)
    return old_y+np.clip(scale, 0., 1.)*(new_r-old_r)


def normalize(w):
    if not np.isfinite(w).all() or np.any(w < 0.) or np.any(w.sum(-1) <= 0.):
        raise ValueError("Invalid assignment")
    return w/w.sum(-1, keepdims=True)


def evidence(x, y):
    """Use a heavy-tailed sensor model to bound the effect of unusual readings."""
    return (1.+np.square(x-y).sum(axis=-1)/4.)**(-.5*(4.+x.shape[-1]))


@dataclass(frozen=True)
class Memory:
    weight: np.ndarray       # B, K
    sensory: np.ndarray      # B, K, Q, S
    forecast: np.ndarray     # B, K, 24, 3
    indices: np.ndarray      # B, K


def committee(source, request, distance, sensor="grip", k=N_NEAR):
    if sensor not in SENSE:
        raise ValueError("Invalid sensor")
    group = np.char.add(np.char.add(source["task"].astype(str), "_"), source["scene"].astype(str))
    idx, w = retrieve(distance, group, k=k)
    y = source["displacement"][idx, :, -1]
    r = source["request"][idx, :, -1]
    new = request["request"][:, None, :, -1]
    predicted = align(y, r, new)
    # Use only two closure readings per experiment. In particular the policy
    # cannot see the true object displacement or contact at query time.
    obs = source["sensor"][idx, :Q]/SCALE
    if sensor == "marker":
        obs = np.concatenate([obs, predicted[:, :, :Q]/WIDTH_MM], axis=-1)
    return Memory(w, obs, predicted[:, :, Q:], idx)


def reading(p, moves, sensor):
    """Read a single designated probe per query. Test actions are inaccessible."""
    a = np.asarray(moves, int)
    if a.shape != (len(p["sensor"]),) or np.any((a < 0) | (a >= Q)):
        raise ValueError("Only probe outcomes are observable")
    where = (np.arange(len(a)), a)
    s = p["sensor"][where]/SCALE
    if sensor == "grip":
        return s
    if sensor == "marker":
        return np.column_stack([s, p["displacement"][where][:, -1]/WIDTH_MM])
    raise ValueError("Invalid sensor")


def update(mem, prior, moves, result):
    if np.any(moves < 0) or np.any(moves >= Q):
        raise ValueError("Only probe outcomes are observable")
    pred = mem.sensory[np.arange(len(moves)), :, moves]
    return normalize(prior*evidence(pred, result[:, None]))

def acquisition(mem, current):
    """Approximate expected reduction in error on all held-out movements.

    Each memory supplies a possible probe result. Reweight the committee by
    that result. The expected squared change in the mean forecast measures
    how much this probe can teach about the other actions. The uncertainty
    baseline only measures the spread of the probe readings themselves.
    """
    b, k = current.shape
    y = mem.forecast.reshape(b, k, -1)
    mean = (current[:, :, None]*y).sum(1)
    values = []
    noise = []
    for j in range(1, Q):
        z = mem.sensory[:, :, j]
        w = normalize(current[:, None, :]*evidence(z[:, :, None], z[:, None, :]))
        change = (np.einsum("bik,bkd->bid", w, y)-mean[:, None])**2
        values.append((current*change.sum(-1)).sum(1)/mem.forecast.shape[2])
        center = (current[:, :, None]*z).sum(1)
        noise.append((current[:, :, None]*np.square(z-center[:, None])).sum((1, 2)))
    return np.column_stack(values), np.column_stack(noise)


def duplicate(p, moves):
    """Two probes with exactly the same commands supply identical evidence."""
    ix = (np.arange(len(moves)), moves)
    same_g = np.all(p["grip"][ix] == p["grip"][:, 0], axis=1)
    same_p = np.all(p["request"][ix] == p["request"][:, 0], axis=(1, 2))
    return same_g & same_p


def available(p):
    return np.column_stack([~duplicate(p, np.full(len(p["grip"]), j)) for j in range(1, Q)])


def select(mem, prior, p):
    value, spread = acquisition(mem, prior)
    ok = available(p)
    assert ok.any(1).all()
    take = lambda v: 1+np.where(ok, v, -np.inf).argmax(1)
    return dict(active=take(value), uncertain=take(spread)), value, spread


def infer(source, query, distance, sensor, k=N_NEAR):
    """Produce prior, single-trial and two-trial distributions.

    Store the alternatives for paired controls. Each two-trial prediction
    reads only the original and one further result. The policy chooses its
    index before we open any result of a follow-up experiment.
    """
    p = inputs(query)
    mem = committee(source, p, distance, sensor, k)
    first = np.zeros(len(distance), int)
    one = update(mem, mem.weight, first, reading(query, first, sensor))
    strategy, utility, spread = select(mem, one, p)
    all_w = [one]
    for j in range(1, Q):
        m = np.full(len(distance), j)
        new = update(mem, one, m, reading(query, m, sensor))
        all_w.append(np.where(duplicate(p, m)[:, None], one, new))
    w = np.stack(all_w, axis=1)
    return mem, w, strategy, utility, spread


def means(mem, w):
    return np.einsum("b...k,bkad->b...ad", w, mem.forecast)


def objectives(p):
    """A standing goal and six carrying goals receive half the weight each."""
    a = p["request"][:, 0, -1]
    return np.concatenate([np.zeros_like(a)[:, None], a[:, None]+12.*DIRECTIONS[None]], axis=1)


def distances_to_goal(x, goal):
    """Input B x K x A x 3. Output B x K x G x A."""
    return np.linalg.norm(x[:, :, None]-goal[:, None, :, None], axis=-1)


def expected_errors(mem, w, goal):
    return np.einsum("b...k,bkga->b...ga", w, distances_to_goal(mem.forecast, goal))


def selected(weights, choice):
    return weights[np.arange(len(weights)), choice]
