"""Estimate whether an earlier visible displacement error persists after moving.

The current proposal has an estimated object displacement from calibrated
hand geometry. Previous feedback can add a shift or modify how much of the
new hand movement the object is expected to follow. Fit on consecutive
training decisions with predictions made on held-out groups of layouts.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from practice_effect import screen_paths, norm, gaussian
from reuse_error import fit_anchor, reading, FOLDS
import reliability_contents as calibrated

# Measured in the earlier paired replay study, frozen before the temporal test.
RESET_GAIN = 0.8768363511671516
RIDGE = 100.
SCALE = 1.
READINGS = ("residual", "motion", "forecast", "visual", "joint")
METHODS = ("prior", "copy", "fixed", "fitted", "permuted", *READINGS)
FIELDS = ("forecast", "arm", "near", "grip", "visual", "visible")


def pairs(data):
    """Connect adjacent proposals from exactly the same episode."""
    keys = list(zip(data["task"], data["scene"], data["call"], strict=True))
    index = {row:i for i, row in enumerate(keys)}
    if len(index) != len(keys):
        raise ValueError("Duplicate previous action")
    p = [(index[(a, b, c-1)], i) for i, (a, b, c) in enumerate(keys) if (a, b, c-1) in index]
    if not p:
        raise ValueError("No consecutive actions")
    return np.asarray(p, int).T


def visible_inputs(x, start, video):
    """No object coordinates, future observations, task names or outcomes."""
    n = len(start)
    features = calibrated.inputs(x, start, video)["geometry"]
    u, v, g, _ = screen_paths(x["palm"], x["commands"][:, None, :15])
    width = np.clip(2.*norm(start[..., 4:6]), 4., 21.)
    near = gaussian(norm(start[..., 1:3]-u[:, None]), width+3.)*(start[..., 0]>0.)
    visual, _ = reading(start, video[:, -1])
    a = np.broadcast_to((v[:, 0, -1]-u)[:, None], (n, 3, 2))
    return features, dict(arm=a, near=near, grip=np.broadcast_to(g[:, None], (n, 3)),
                          visual=visual, visible=start[..., 0]>0.)


def previous(x, measured, ok, index):
    if set(x) != set(FIELDS) or measured.shape != x["forecast"].shape or measured.shape[:2] != ok.shape:
        raise ValueError("Expected a measured first displacement")
    return {k:v[index] for k, v in x.items()} | dict(measured=measured[index], tracked=ok[index])


def current(x, index):
    if set(x) != set(FIELDS):
        raise ValueError("Current outcome must remain hidden")
    return {k:v[index] for k, v in x.items()}


def vectors(history, query):
    """Compare world-fixed displacement and following the upcoming hand path."""
    if set(history) != set(FIELDS) | {"measured","tracked"} or set(query) != set(FIELDS):
        raise ValueError("Expected one past response and a fresh proposal")
    seen = history["tracked"] & query["visible"]
    movement = history["measured"]
    prior = history["forecast"]
    innovation = (movement-prior)*seen[..., None]
    former = history["arm"]
    upcoming = query["arm"]
    engagement = history["near"]*query["near"]
    closure = history["grip"]*query["grip"]
    same = np.ones_like(closure)
    factors = np.stack([same, engagement, engagement*closure], axis=-1)

    def design(d, mask):
        # Regularize motion along very short prior commands.
        amount = (d*former).sum(-1)/((former*former).sum(-1)+SCALE**2)
        rotated = np.clip(amount, -2., 2.)[..., None]*upcoming
        x = np.stack((d, rotated), axis=-1)*mask[..., None, None]
        cells = x[..., None]*factors[..., None, None, :]
        return cells.reshape(*x.shape[:-1], 6)

    designs = dict(residual=design(innovation, seen), motion=design(movement, seen),
                   forecast=design(prior, history["visible"] & query["visible"]),
                   visual=design(movement-history["visual"], seen))
    designs["joint"] = np.concatenate((designs["motion"], design(prior, seen)), axis=-1)
    if not all(np.isfinite(x).all() for x in designs.values()):
        raise ValueError("Non-finite memory")
    return innovation, seen, designs


def fit_rule(x, y, valid, weights):
    features = x[valid]
    target = y[valid]
    if not len(features):
        raise ValueError("Missing usable histories")
    w = np.broadcast_to(weights[:, None], valid.shape)[valid]
    w = w/w.mean()
    p = x.shape[-1]
    def solve(a):
        A = np.einsum("nij,nik,n->jk", features, features, a)
        b = np.einsum("nij,ni,n->j", features, target, a)
        return np.linalg.solve(A+RIDGE*np.eye(p), b)
    est = solve(w)
    residual = norm(target-np.einsum("nij,j->ni", features, est))
    return solve(w*np.minimum(1., 3./np.maximum(residual, 1.e-8)))


@dataclass
class Model:
    predictor: object
    scalar: float
    beta: dict

    def encode(self, x, start, video):
        f, q = visible_inputs(x, start, video)
        p = self.predictor.predict(f.reshape(len(f)*3, -1)).reshape(len(f), 3, 2)
        return dict(q, forecast=p*q["visible"][..., None])

    def predict(self, history, query, donor):
        residual, _, design = vectors(history, query)
        wrong = vectors(donor, query)[2]["residual"]
        p = query["forecast"]
        def apply(z, b):
            return p+np.einsum("ncij,j->nci", z, b)
        out = dict(prior=p, copy=p+residual, fixed=p+RESET_GAIN*residual,
                   fitted=p+self.scalar*residual, permuted=apply(wrong, self.beta["residual"]))
        for key in READINGS:
            out[key] = apply(design[key], self.beta[key])
        return out


def train(root, data):
    """Estimate a motion update from one executed action per training point."""
    if set(data["split"]) != {"train"} or len(data["scene"]) != 1021:
        raise ValueError("Use all 64 training episodes")
    (start, video, after), _ = calibrated.read(root, data, 0, False)
    geom, state = visible_inputs(calibrated.permitted(data), start, video)
    w = calibrated.weights(data)
    observed, valid = reading(start, after[:, -1])
    prior = np.zeros_like(observed)
    for fold in range(FOLDS):
        evaluation = data["scene"] % FOLDS == fold
        ids = ~evaluation
        if not evaluation.any() or set(data["scene"][ids]) & set(data["scene"][evaluation]):
            raise ValueError("Invalid grouping for first predictions")
        predictor = fit_anchor(geom[ids], valid[ids], observed[ids], w[ids])
        rows = geom[evaluation]
        guess = predictor.predict(rows.reshape(len(rows)*3, -1)).reshape(len(rows), 3, 2)
        prior[evaluation] = guess*state["visible"][evaluation, :, None]
    state["forecast"] = prior
    i, j = pairs(data)
    history = previous(state, observed, valid, i)
    query = current(state, j)
    r, seen, x = vectors(history, query)
    mask = seen & valid[j]
    y = observed[j]-prior[j]
    weight = w[j, None]*mask
    denom = np.sum(weight*(r*r).sum(-1))
    if denom <= 0.:
        raise ValueError("No usable innovations")
    scalar = float(np.sum(weight*(r*y).sum(-1))/denom)
    beta = {k:fit_rule(z, y, mask, w[j]) for k, z in x.items()}
    stats = dict(pairs=len(i), matched_colors=int(mask.sum()), scalar=scalar,
                 coefficients={k:v.tolist() for k,v in beta.items()})
    return Model(fit_anchor(geom, valid, observed, w), scalar, beta), stats
