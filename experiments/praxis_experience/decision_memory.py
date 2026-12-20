"""Learn action values from out-of-fold prediction errors.

Each training state supplies one randomly assigned movement. The paired
study also exposes the original movement from the same state. A forest
groups related observations without any knowledge of the eventual targets.
Leaf averages can then be applied to any new cost function. The baseline
uses a point estimate of motion. The cost correction uses the difference
between the observed change in loss and the forecast change in loss.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.ensemble import ExtraTreesRegressor

from loop_plan import sha
from midpoint_update import length, SEEDS, TREES
from response_score import stable_mix
import practice_predictions as bank
from stereo_observations import data, requests, outcomes
from stereo_update import exposure, selected

LEAF = 8
FEATURES = .6



def controls(root, phase, profile=0):
    d, x, menu, _ = data.load(root, phase, profile)
    xyz = requests(root, phase, d, x, menu)
    moves = menu["large"]
    path = xyz["large"]
    if phase != "train":
        moves = {k:np.concatenate([a, menu["small"][k][:,1:]], axis=1) for k,a in moves.items()}
        path = np.concatenate([path, xyz["small"][:,1:]], axis=1)
    g, views = bank.features(x, moves, path)
    g["sequence"] = moves["grip"]
    return d, x, g, views


def past(root):
    d, x, g, views = controls(root, "train")
    record, _ = outcomes(root, d, x)
    first = selected(record, np.zeros(len(x["hand"]), dtype=int))
    weights = stable_mix(d["task"], d["scene"], len(d["task"]))
    return d, g, views, record, first, weights


def context(g, view, forecast, pair):
    if forecast.shape != g["displacement"].shape or forecast.shape[2:] != (3,3):
        raise ValueError("Require one outcome forecast per command and color")
    base = g["features"]
    n,k = base.shape[:2]
    def common(a):
        return np.broadcast_to(a[:,None], (n,k,3,a.shape[-1]))
    def spread(a):
        return np.broadcast_to(a[:,:,None], (n,k,3,a.shape[-1]))
    extra = [base, common(view), forecast, length(forecast)[...,None],
             length(forecast - g["screen"])[...,None]]
    if pair:
        grip = g["sequence"]
        change = grip - grip[:,:1]
        fields = [forecast, g["screen"], g["drop"], g["displacement"]]
        extra += [common(forecast[:,0]), spread(np.broadcast_to(grip[:,:1],grip.shape)), spread(change),
                  spread(np.max(np.abs(change),axis=2,keepdims=True))]
        for v in fields:
            diff = v - v[:,:1]
            extra += [diff, length(diff)[...,None]]
    f = np.concatenate(extra, axis=-1)
    if not np.isfinite(f).all():
        raise ValueError("Check forecast features")
    return f


def coincidence(g):
    """Duplicate movements keep zero advantage over the original movement."""
    commands = g["sequence"]
    identity = np.all(commands == commands[:,:1], axis=2)
    arm = g["displacement"]
    identity &= np.all(arm == arm[:,:1], axis=(2,3))
    # Endpoint identity suffices only if all six intermediate poses match.
    # The geometry includes the full path and every grip request.
    f = g["features"]
    identity &= np.all(f == f[:,:1], axis=(2,3))
    return identity


@dataclass
class Training:
    forecast: np.ndarray
    reading: np.ndarray
    features: np.ndarray
    weight: np.ndarray
    available: int
    seed: int
    reference: str

    @property
    def paired(self):
        return self.reading.shape[1] == 2


def training(root, practice, draw, view, pair=True):
    d, g, z, record, first, weights = practice
    path = root/"practice-predictions"/f"draw-{draw}.npz"
    seed = SEEDS[draw]
    chosen = exposure(d, seed, "random")
    label = selected(record, chosen)
    with np.load(path, allow_pickle=False) as f:
        if str(f["spec"]) != bank.plan(root) or int(f["seed"]) != seed or view not in bank.VIEWS:
            raise ValueError("Unknown training source")
        for key,val in dict(**d, choice=chosen, measured=label["change"], valid=label["valid"]).items():
            np.testing.assert_array_equal(f[key], val)
        preds = f[view].astype(float)
    idx = (np.arange(len(chosen)), chosen)
    xp = context(g, z[view], preds, pair)[idx]
    valid = g["valid"][idx] & label["valid"]
    measured = [label["change"]]
    p = [preds[idx]]
    if pair:
        valid &= first["valid"]
        measured.append(first["change"])
        p.append(preds[:,0])
    y = np.stack(measured, axis=2)[valid]
    p = np.stack(p, axis=2)[valid]
    w = np.broadcast_to(weights[:,None], valid.shape)[valid]
    return Training(p, y, xp[valid], w, int(valid.any(1).sum()), seed, sha(path))


@dataclass
class Memory:
    trees: list
    inputs: int
    rows: int

    def apply(self, x, values):
        """Average new functions of training outcomes within the fitted leaves."""
        if (x.ndim != 2 or x.shape[1] != self.inputs or values.ndim != 2 or
            values.shape[0] != self.rows or not np.isfinite(values).all()):
            raise ValueError("Mismatched inputs or value functions")
        out = np.zeros((len(x), values.shape[1]))
        x = np.ascontiguousarray(x, dtype=np.float32)
        for tree, weights in self.trees:
            leaf = tree.apply(x, check_input=False)
            table = weights @ values
            out += table[leaf]
        return out / len(self.trees)


def fit(t, trees=TREES):
    if (t.forecast.shape != t.reading.shape or t.reading.ndim != 3 or
        t.reading.shape[1:] not in ((1,3),(2,3)) or t.features.ndim != 2 or
        len(t.features) != len(t.reading) or t.weight.shape != (len(t.reading),) or
        not np.all(t.weight > 0) or not np.isfinite(t.reading).all()):
        raise ValueError("One assigned outcome and an optional matched reference are required")
    err = t.reading - t.forecast
    if t.paired:
        err = err[:,0] - err[:,1]
    else:
        err = err[:,0]
    # Both magnitude and sign determine which experiences belong together.
    target = np.column_stack([err, length(err)])
    model = ExtraTreesRegressor(n_estimators=trees,min_samples_leaf=LEAF,
        max_features=FEATURES,random_state=t.seed,n_jobs=1)
    model.fit(t.features, target, sample_weight=t.weight)
    nodes = []
    ix = np.arange(len(t.features))
    for tree in model.estimators_:
        leaf = tree.apply(t.features)
        denom = np.bincount(leaf, weights=t.weight)
        normalized = t.weight / denom[leaf]
        weights = csr_matrix((normalized,(leaf,ix)),shape=(tree.tree_.node_count,len(ix)))
        nodes.append((tree,weights))
    memory = Memory(nodes, model.n_features_in_, len(ix))
    np.testing.assert_allclose(memory.apply(t.features[:30],target),model.predict(t.features[:30]),
                               rtol=1.e-9,atol=1.e-10)
    return memory


def distance(y, goals):
    """Return distances for a list of object displacements in millimeters."""
    if goals.ndim != 2 or goals.shape[1:] != (3,) or y.ndim != 2 or y.shape[1:] != (3,):
        raise ValueError("Use vectors with three coordinates")
    return length(y[:,None] - goals[None])


def delta_cost(pair, goals, relative):
    a,b = pair[:,0],pair[:,1]
    if relative:
        return distance(a-b, goals) - length(goals)[None]
    return distance(a, goals) - distance(b, goals)

def estimate(t, model, g, view, forecast, goals):
    """Score future options from information available at the decision."""
    if goals.shape[1:] != (3,) or not np.isfinite(goals).all():
        raise ValueError("Request a finite goal")
    x = context(g, view, forecast, t.paired)
    n,k,c,d = forecast.shape
    keep = g["valid"].reshape(-1)
    flat = x.reshape(n*k*c,-1)
    p = forecast.reshape(-1,d)
    columns = {"motion":(t.reading - t.forecast).reshape(len(t.reading),-1)}
    modes = ["absolute"]
    if t.paired:
        modes.append("relative")
        for mode in modes:
            ref = delta_cost(t.forecast, goals, mode == "relative")
            measured = delta_cost(t.reading, goals, mode == "relative")
            columns[mode+"_value"] = measured
            columns[mode+"_error"] = measured - ref
    else:
        ref = distance(t.forecast[:,0], goals)
        measured = distance(t.reading[:,0], goals)
        columns["absolute_value"] = measured
        columns["absolute_error"] = measured - ref
    raw = np.concatenate(list(columns.values()), axis=1)
    prediction = np.zeros((len(p),raw.shape[1]))
    if keep.any():
        prediction[keep] = model.apply(flat[keep],raw)
    cut = np.cumsum([a.shape[1] for a in columns.values()])[:-1]
    mean = dict(zip(columns,np.split(prediction,cut,axis=1),strict=True))
    unchanged = coincidence(g)
    def orient(z):
        return z.reshape(n,k,c,-1).swapaxes(2,3)
    original = np.broadcast_to(forecast[:,:1],forecast.shape).reshape(-1,d)
    pair = np.stack([p,original],1)
    table = {}
    for mode in modes:
        if t.paired:
            diff = delta_cost(pair,goals,mode=="relative")
            q = pair + mean["motion"].reshape(-1,2,3)
            point = delta_cost(q,goals,mode=="relative")
        else:
            diff = distance(p,goals)
            point = distance(p+mean["motion"],goals)
        rows = dict(base=diff,point=point,empirical=mean[mode+"_value"],
                    corrected=diff+mean[mode+"_error"])
        for name,values in rows.items():
            a = orient(np.where(keep[:,None],values,diff))
            if not t.paired:
                a = a-a[:,:1]
            a = np.where(unchanged[:,:,None,None],0.,a)
            if not np.isfinite(a).all() or np.any(a[:,0]!=0):
                raise ValueError("Every original movement needs a zero advantage")
            table[mode+"_"+name] = a
    return table
