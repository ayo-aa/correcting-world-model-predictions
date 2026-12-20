"""Retrieve camera experience about object motion before executing a new proposal.

The proposed path and the initial front view pick the closest visible object.
A different task supplies the memory. Each selected episode contributes one
measured coefficient. No alternative action outcome enters a key or a value.
The simulator is used only to score the four new pairs of commands.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist

from arm_branches import BASE, PROBES
from arm_coupling import tool, measured
from arm_data import prepare
from color_evidence import TRACK_TIMES
from image_tracks import project, read_colors
from native_readout import uncertainty
from surface_analysis import sha
from tracker_analysis import read_points

TIMES = (3, 6, 12)
K = (8, 2, 16)
CONTRASTS = (
    ("geometry", "geometry_video"), ("geometry_wrong", "geometry_video"),
    ("direct_video", "geometry_video"), ("direct_geometry", "geometry_video"),
    ("geometry", "geometry_residual"), ("direct_video", "geometry_residual"),
    ("geometry_video", "joint_residual"), ("camera", "commands"),
    ("geometry", "geometry_pixels"), ("geometry", "geometry_taps"),
    ("geometry", "geometry_cmd"), ("geometry_cmd", "complete"),
    ("geometry", "complete"), ("no_motion", "geometry_video"),
    ("camera", "geometry"), ("commands", "geometry"),
    ("all_memory", "geometry"), ("video", "geometry_video"),
    ("geometry_values_wrong", "geometry"), ("geometry_cmd", "geometry"),
    ("geometry", "direct_video"), ("all_memory", "video"),
    ("geometry", "geometry_wrong"), ("geometry", "geometry_cameras"),
)


@dataclass(frozen=True)
class Prior:
    keys: dict
    chosen: np.ndarray
    usable: np.ndarray
    approximate: np.ndarray
    geometry: np.ndarray
    distance: np.ndarray


def fit_coefficient(dxy, arm, valid):
    """Estimate how much the object follows a moving tool in the image."""
    if dxy.shape != arm.shape or dxy.shape[:-1] != valid.shape:
        raise ValueError("Track and hand samples are misaligned")
    w = valid[..., None].astype(float)
    numerator = np.sum(dxy*arm*w, axis=(1, 2))
    denominator = np.sum(arm**2*w, axis=(1, 2)) + .5
    return np.clip(numerator/denominator, 0., 1.)


def features(frame, palm, commands, imagined, tap_mean, tap_change, mask, first, forecast):
    """Use only fields available before executing any part of this proposal."""
    horizon = TIMES[-1]
    t = np.array(TIMES)
    start = project(measured(palm))
    positions = project(tool(commands[:, :horizon]))
    path = np.concatenate((start[:, None], positions), axis=1)
    assert first.ndim == 3 and first.shape[:2] == mask.shape
    visible = (first[..., 0] > 0) & mask
    distance = np.linalg.norm(path[:, :, None]-first[:, None, :, 1:3], axis=-1).min(1)
    nearest = np.where(visible, distance, np.inf).argmin(1)
    rows = np.arange(len(visible))
    ix = (rows, nearest)
    xy = first[ix][:, 1:3]
    valid = visible[ix]
    near = distance[ix]
    # Center each imagined stream at its own first frame to avoid decoder offsets.
    f = forecast[rows, :, nearest]
    ok = valid[:, None] & (f[:, :1, 0] > 0) & (f[:, 1:, 0] > 0)
    delta = f[:, 1:, 1:3]-f[:, :1, 1:3]
    expected = path[:, t]-start[:, None, :]
    v = fit_coefficient(delta, expected, ok)
    grip = np.column_stack([palm[:, 7], commands[:, :horizon, -1]]).clip(0., 1.)
    gap = path-xy[:, None, :]
    gd = np.clip(1.-np.linalg.norm(gap[:, -1], axis=1)/22., 0., 1.)*grip[:, -1]
    # Object-relative positions and gripper state have fixed physical scales.
    ts = np.r_[0, t]
    geom = np.column_stack([np.clip(gap[:, ts]/22., -3., 3.).reshape(len(rows), -1),
                            grip[:, ts], np.minimum(near/22., 3.)])
    # Tool paths in millimeters and dimensionless angle and finger commands.
    traj = commands[:, :horizon].astype(float)
    traj[:, :, :3] = (traj[:, :, :3]-palm[:, None, :3])/.05
    flatten = lambda x: np.asarray(x, float).reshape(len(rows), -1)
    keys = dict(geometry=geom, video=v[:, None], commands=flatten(traj),
                camera=flatten(frame), pixels=flatten(imagined.astype(float)-frame[:, None]),
                taps=np.column_stack([np.tanh(tap_mean), np.tanh(tap_change)]))
    if not all(np.isfinite(x).all() for x in keys.values()):
        raise ValueError("Invalid retrieval key")
    return Prior(keys, nearest, valid, v, gd, near)


def memory_values(prior, rows, start, hand, real):
    """Read executed observations only at source indices."""
    observed = np.stack([project(measured(a)) for a in hand[rows].transpose(1, 0, 2)], axis=1)
    arm = observed-project(measured(start[rows]))[:, None]
    actual = real[rows, :, prior.chosen[rows]]
    ok = (actual[:, :1, 0] > 0) & (actual[:, 1:, 0] > 0)
    values = fit_coefficient(actual[:, 1:, 1:3]-actual[:, :1, 1:3], arm, ok)
    return values, np.any(ok, axis=1)


def first_per_episode(d, groups, k):
    """Select each episode's closest decision, then rank across episodes."""
    if d.ndim != 2 or d.shape[1] != len(groups) or not np.isfinite(d).all():
        raise ValueError("Bad search table")
    if len(np.unique(groups)) < k:
        raise ValueError("Insufficient distinct source episodes")
    index = []
    for g in np.unique(groups):
        ids = np.flatnonzero(groups == g)
        index.append(ids[d[:, ids].argmin(1)])
    winners = np.column_stack(index)
    scores = np.take_along_axis(d, winners, axis=1)
    order = scores.argsort(1, kind="stable")[:, :k]
    return np.take_along_axis(winners, order, axis=1)


def distance(train, test):
    # Unit average squared distance on the source bank. Never fit on queries.
    denom = 2.*train.var(0, dtype=np.float64).sum()
    return cdist(test, train, metric="sqeuclidean")/max(denom, 1.e-10)


def search(prior, source, target, groups):
    d = {k: distance(x[source], x[target]) for k, x in prior.keys.items()}
    g = d["geometry"]
    # Select a wrong imagined future in the same source task, with the closest
    # geometry in another episode. Leave the measured memory values intact.
    a = prior.keys["geometry"][source]
    between = distance(a, a)
    between[groups[:, None] == groups[None, :]] = np.inf
    assert np.isfinite(between.min(1)).all()
    swap = between.argmin(1)
    v = d["video"]
    d.update(geometry_video=g+v, geometry_wrong=g+v[:, swap],
             geometry_pixels=g+d["pixels"], geometry_taps=g+d["taps"],
             geometry_cmd=g+d["commands"], geometry_cameras=g+d["camera"],
             complete=g+d["commands"]+v)
    order = {k: first_per_episode(x, groups, max(K)) for k, x in d.items()}
    return order, swap


def predict(prior, source, target, vals, groups, order, swap, k):
    v = prior.approximate[target]
    cal = vals-prior.approximate[source]
    out = {name: vals[ix[:, :k]].mean(1) for name, ix in order.items()}
    avg = np.mean([vals[groups == g].mean() for g in np.unique(groups)])
    out.update(no_motion=np.zeros_like(v), direct_video=v, direct_geometry=prior.geometry[target],
               all_memory=np.full_like(v, avg),
               geometry_values_wrong=vals[swap][order["geometry"][:, :k]].mean(1))
    for name, key in (("geometry_residual", "geometry"), ("joint_residual", "geometry_video")):
        out[name] = np.clip(v+cal[order[key][:, :k]].mean(1), 0., 1.)
    return out

def make_prior(p, mask, obs, pred):
    ticks = [TRACK_TIMES.index(x) for x in (0,)+TIMES]
    return features(p["start"], p["hand0"], p["commands"], p["imagined"],
                    p["tap_mean"], p["tap_change"], mask, obs[:, 0, 0, 0],
                    pred[:, ticks, 0, 0])


def infer(p, mask, obs, pred, split):
    prior = make_prior(p, mask, obs, pred)
    ticks = [TRACK_TIMES.index(x) for x in (0,)+TIMES]
    hands = [p.index(x) for x in TIMES]
    query = np.flatnonzero((p.split == split) & prior.usable)
    store = {k: {} for k in K}
    chosen = {}
    details = {}
    for task in sorted(np.unique(p.task)):
        tr = np.flatnonzero((p.split == "train") & (p.task != task) & prior.usable)
        loc = np.flatnonzero(p.task[query] == task)
        ev = query[loc]
        assert set(p.group[tr]).isdisjoint(p.group[ev])
        assert set(p.seed[tr]).isdisjoint(p.seed[ev])
        v, valid = memory_values(prior, tr, p["hand0"], p["hand"][:, hands],
                                 obs[:, ticks, 0, 0])
        train = tr[valid]
        v = v[valid]
        groups = p.group[train]
        order, swap = search(prior, train, ev, groups)
        details[str(task)] = dict(source_episodes=len(set(groups)), source=len(v),
                                  total=int(np.sum((p.split == split) & (p.task == task))),
                                  decisions=len(ev))
        for name, ix in order.items():
            if name not in chosen:
                chosen[name] = np.full((len(query), max(K)), -1, int)
            chosen[name][loc] = train[ix]
        for k in K:
            result = predict(prior, train, ev, v, groups, order, swap, k)
            for name, y in result.items():
                if name not in store[k]:
                    store[k][name] = np.full(len(query), np.nan)
                store[k][name][loc] = y
    assert all(np.isfinite(y).all() for z in store.values() for y in z.values())
    for matches in chosen.values():
        assert (matches >= 0).all() and np.all(p.task[query, None] != p.task[matches])
        assert np.all(p.split[matches] == "train")
        assert all(len(set(g)) == max(K) for g in p.group[matches])
    return query, prior, store, chosen, details


def evaluate(p, rows, truth, scale, predictions):
    """Average over pairs and decisions, then give each recorded episode one vote."""
    assert truth.shape == scale.shape == (len(rows), 4, 3)
    groups = np.unique(p.group[rows])
    if set(groups) != set(np.unique(p.group[p.split == p.split[rows[0]]])):
        raise ValueError("An entire episode is missing")
    tasks = np.array([p.meta[g]["task"] for g in groups])
    seeds = np.array([p.meta[g]["scene"] for g in groups])
    assert all((seeds == s).sum() == 2 for s in np.unique(seeds))
    err = {k: np.linalg.norm(truth-scale*v[:, None, None], axis=-1)
           for k, v in predictions.items()}
    episode = lambda x: np.stack([x[p.group[rows] == g].mean(0) for g in groups])
    losses = {k: episode(v.mean(1)) for k, v in err.items()}
    stats = {}
    for name in ("all", *np.unique(tasks)):
        use = np.ones(len(groups), bool) if name == "all" else tasks == name
        stats[str(name)] = dict(
            n=int(use.sum()), mae={k: float(v[use].mean()) for k, v in losses.items()},
            by_axis={k: episode(v)[use].mean(0).tolist() for k, v in err.items()},
            rms={k: float(np.sqrt(episode(v*v)[use].mean())) for k, v in err.items()},
            improvements={a+"-"+b: uncertainty(seeds[use], losses[a][use]-losses[b][use])
                          for a, b in CONTRASTS},
            wins={a+"-"+b: int(np.sum(losses[a][use] > losses[b][use])) for a, b in CONTRASTS})
    return stats, err


def score(table, planned):
    """Unseal the simulated alternative endpoints only after retrieval."""
    query, prior, store, chosen, details = planned
    p = table.p
    obj = prior.chosen[query]
    q = tool(table.arm[query, len(PROBES):, TIMES[-1]-1])
    scale = 1000.*(q[:, ::2]-q[:, 1::2])
    realized = table.y[query, BASE, :, obj]
    truth = realized[:, ::2]-realized[:, 1::2]
    saved = dict(rows=query, obj=obj, group=p.group[query], task=p.task[query],
                 scene=p.seed[query], call=p["call"][query], gap=prior.distance[query],
                 truth=truth, proposal=scale, **{"choice_"+k: v for k, v in chosen.items()})
    result = {"counts": details}
    for k in K:
        stats, err = evaluate(p, query, truth, scale, store[k])
        result[k] = stats
        for name, v in store[k].items():
            saved[f"value_{k}_{name}"] = v
            saved[f"error_{k}_{name}"] = err[name]
    return result, saved


def freeze(out):
    out.mkdir(exist_ok=True, parents=True)
    files = ("episodic_memory.py", "arm_coupling.py", "image_tracks.py", "tracker_analysis.py",
             "arm_data.py", "arm_branches.py", "point_readout.py", "native_readout.py")
    spec = dict(files={k: sha(Path(__file__).with_name(k)) for k in files},
                bank="Same physics, different task, source layouts 2100 to 2131",
                query="Pilot 2000 to 2003 and evaluation 2200 to 2207",
                scope="Exploratory study on reused examples. No query outcomes in search.",
                target="Closest visible object to the tool path in the first front view",
                primary="Mean paired error decrease in mm for geometry versus geometry plus video",
                readout="Use the average past fraction of projected hand motion followed by the object",
                times=TIMES, neighbors=K, primary_reader="point", alternate_reader="color",
                bootstrap="Resample paired scene IDs across tasks. Average the decisions per episode.",
                predictions="Four 3D differences at tick 12 for eight unexecuted commands",
                tests=CONTRASTS)
    file = out/"protocol.json"
    data = json.dumps(spec, sort_keys=True, indent=2)+"\n"
    if file.exists() and file.read_text() != data:
        raise ValueError("Protocol changed")
    if not file.exists():
        file.write_text(data)
    return sha(file)


def run(root, out, split):
    print("Memory specification", freeze(out), flush=True)
    if split == "plan":
        return
    table = prepare(root, TIMES[-1])
    for name, read in [("point", read_points), ("color", read_colors)]:
        a, b = read(table.p, root/"colors")
        planned = infer(table.p, table.mask, a, b, split)
        result, saved = score(table, planned)
        path = out/(name+"-"+split)
        path.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
        np.savez_compressed(path.with_suffix(".npz"), **saved)
        print(name, split, result["counts"], result[K[0]]["all"]["improvements"]["geometry-geometry_video"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("split", choices=["plan", "pilot", "eval"])
    args = p.parse_args()
    run(args.root, args.out, args.split)
