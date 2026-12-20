"""Score a 2 x 2 crossing of Praxis video noise and action noise at fixed inputs.

For each factor there are two within-history comparisons. Treat their mean
as one observation. Each layout has two histories. A repeated draw gives a
numerical control. The system saves the unscaled paired pixel products, so
alignment, differences and calibration remain separate measurements.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import solve

from cpu_factorial import FRAMES, READS, split, freeze as sampling_plan, filename
from loop_plan import sha

PAIRS = {"video": ((0, 1), (2, 3)), "action": ((0, 2), (1, 3)), "repeat": ((0, 4),)}
VIEWS = ("exterior", "wrist")
RIDGES = (.3, .03, 3.)
POOL = 16
GEOMETRY = ("pinch", "hand", "positions", "grip", "button_depth")
COLUMNS = ("command_mm", "command_final_mm", "command_grip", "hand_mm", "hand_final_mm",
           "pinch_mm", "pinch_final_mm", "grip", "object_mm", "object_final_mm",
           "object_peak_mm", "button_peak_mm", "status_changed", "latent_rms", "latent_same",
           "video_same", "command_same", "final_same", "observed_same", "normalized_rms")
PICTURE = ("imagined_mse", "actual_mse", "dot", "paired_credit", "cosine", "zero_minus_raw",
           "imagined_same", "actual_same")


def plan(out):
    out.mkdir(parents=True, exist_ok=True)
    sampling = sampling_plan(out/"generation")
    spec = dict(sampling=sampling, pairs=PAIRS, views=VIEWS, axes=COLUMNS, images=PICTURE,
        unit="Average within a call, then within a scene and then within each task.",
        inference="Paired bootstrap by task on the complete balanced collection.",
        primary="Nearest pairing of raw imagined and measured frame changes under video noise.",
        alignment="Pre-command. Pool both cameras and four instants in each contrast.",
        scale="Compare raw pixel differences to zero. Analyze each camera and post-command images.",
        ties="Score positive inner products as 1, negative as 0 and ties as 0.5.",
        control="Vary action noise at fixed video noise. Score the exact-seed repeat identically.",
        prediction="Cross-validated pixel prediction after 16 by 16 spatial pooling.",
        command="Kernel ridge on command differences, modulated by mean command and initial views.",
        extension="Fit a direct coefficient on the matching video difference with the same kernel.",
        held="Exclude both the query task and its scene ID from the fit.",
        ridges=RIDGES, primary_ridge=RIDGES[0], pool=POOL, code=sha(Path(__file__)))
    text = json.dumps(spec, indent=2, sort_keys=True)+"\n"
    path = out/"analysis.json"
    if path.exists() and path.read_text() != text:
        raise ValueError("Scoring plan changed")
    if not path.exists():
        path.write_text(text)
    return sampling


def verification(data, meta, path, protocol):
    """Verify the declared design independently of measured effects."""
    task, scene, i = (meta[k] for k in ("task", "scene", "call"))
    assert task in split.task_order() and scene in split.SEEDS and i in split.CALLS
    assert meta["protocol"] == protocol and path.name == filename(task, scene, i)
    assert meta["prompt"] and meta["renderer"] and str(meta["job"]).isnumeric()
    assert meta["offset"] == 21+(i-1)*24 and int(data["depth"]) == 1
    assert data["prefix"].shape == (meta["offset"], 13)
    assert meta["initial"] == split.digest(data["initial"])
    assert data["initial"][-1] == meta["offset"]
    for key, target in (("frames", FRAMES), ("readings", READS), ("cells", split.CELLS)):
        np.testing.assert_array_equal(data[key], target)
    seed = int(data["sample_seed"])
    assert seed == 1000*scene+i
    check = [{k: (int(data[k+"_seeds"][a]), str(data[k+"_noise"][a]))
              for k in ("video", "action")} for a in range(5)]
    split.check_draws(check, seed)
    for key in ("final", "latent_hash", "video_noise", "action_noise"):
        assert data[key].shape == (5,) and all(re.fullmatch(r"[0-9a-f]{64}", x) for x in data[key])
    for field in ("imagined", "observed", "initial_camera"):
        assert data[field].dtype == np.uint8
    assert data["imagined"].shape == (5, 4, 224, 832, 3)
    assert data["observed"].shape == (5, 8, 224, 832, 3)
    assert data["initial_camera"].shape == (224, 832, 3)
    assert data["commands"].shape == (5, 24, 13)
    assert data["actions_normalized"].shape[0] == 5
    assert data["hand"].shape == (5, 25, 7)
    assert data["pinch"].shape == (5, 25, 3)
    assert data["positions"].shape == (5, 25, len(data["objects"]), 3)
    assert len(data["objects"]) > 0
    ld = data["latent_distance"]
    assert ld.shape == (5, 5) and (ld >= 0).all()
    np.testing.assert_array_equal(ld.T, ld)
    np.testing.assert_array_equal(ld.diagonal(), np.zeros(5))
    for key in GEOMETRY + ("success", "failed", "ik", "bad_row"):
        q = data[key]
        assert q.shape[:2] == (5, 25)
        np.testing.assert_array_equal(q[:, 0], np.broadcast_to(q[0, 0], q[:, 0].shape))
    for k, v in data.items():
        if np.issubdtype(v.dtype, np.number) and not np.isfinite(v).all():
            raise ValueError(k)
    for a in range(5):
        for b in range(a):
            if data["latent_hash"][a] == data["latent_hash"][b]:
                assert ld[a, b] == 0.
            if np.array_equal(data["commands"][a], data["commands"][b]):
                for k in GEOMETRY + ("final", "success", "failed", "observed"):
                    np.testing.assert_array_equal(data[k][a], data[k][b])


def motion(a, b):
    """Use every executed tick except the shared starting state."""
    return np.linalg.norm(a[1:]-b[1:], axis=-1)*1000.


def effects(d, a, b):
    cmd = d["commands"]
    z = np.linalg.norm(cmd[a, :, :3]-cmd[b, :, :3], axis=1)*1000.
    pinch = motion(*d["pinch"][[a, b]])
    hand = motion(*d["hand"][[a, b], :, :3])
    body = motion(*d["positions"][[a, b]]).max(1)
    depth = np.abs(d["button_depth"][a, 1:]-d["button_depth"][b, 1:])*1000.
    grip = np.abs(d["grip"][a, 1:]-d["grip"][b, 1:]).mean()
    status = np.any(d["success"][a] != d["success"][b])
    equal = lambda k: np.array_equal(d[k][a], d[k][b])
    norm = d["actions_normalized"][[a, b]].astype(float)
    return np.array([z.mean(), z[-1], np.abs(cmd[a, :, -1]-cmd[b, :, -1]).mean(),
        hand.mean(), hand[-1], pinch.mean(), pinch[-1], grip,
        body.mean(), body[-1], body.max(), depth.max(), status, d["latent_distance"][a, b],
        equal("latent_hash"), equal("imagined"), equal("commands"), equal("final"), equal("observed"),
        np.sqrt(np.mean((norm[0]-norm[1])**2))], float)

def moments(guess, actual):
    """Return three raw pixel sums and the corresponding pixel counts."""
    g = guess.astype(np.float32)
    y = actual.astype(np.float32)
    assert g.shape == y.shape and g.shape[-3:] == (224, 832, 3)
    def by_camera(z):
        parts = z.reshape(*g.shape[:-3], 224, 2, 416, 3)
        return parts.sum(axis=(-4, -2, -1), dtype=np.float64)
    return np.stack([by_camera(g*g), by_camera(y*y), by_camera(g*y),
                     np.full((*g.shape[:-3], 2), 224*416*3)], axis=-1)


def image_scores(m):
    g, y, prod, pixels = np.moveaxis(m, -1, 0)
    den = np.sqrt(g*y)
    cosine = np.divide(prod, den, out=np.zeros_like(prod, float), where=den > 0.)
    return np.stack([g/pixels, y/pixels, prod/pixels, .5+.5*np.sign(prod), cosine,
                     (2*prod-g)/pixels, (g == 0.), (y == 0.)], axis=-1)


def pool(x):
    shape = x.shape[:-3]+(224//POOL, POOL, 832//POOL, POOL, 3)
    return x.reshape(shape).mean((-4, -2), dtype=np.float32)


def analyze(d):
    """Use signed differences throughout. Avoid unsigned wraparound."""
    products = []
    physics = []
    for indices in PAIRS.values():
        for a, b in indices:
            physics.append(effects(d, a, b))
            g = d["imagined"][b].astype(np.int16)-d["imagined"][a]
            y = d["observed"][b].astype(np.int16)-d["observed"][a]
            products.append([moments(g, y[i::2]) for i in (0, 1)])
    return dict(moments=np.array(products), physical=np.stack(physics), commands=d["commands"],
                frames=pool(d["imagined"]), actual=pool(d["observed"]),
                current=pool(d["initial_camera"]), prefix=d["prefix"], last=d["final"][0],
                ik=d["ik"], bad=d["bad_row"])


def reduce_file(path, out, protocol):
    cache = out/"stats"/path.name
    cache.parent.mkdir(parents=True, exist_ok=True)
    h = sha(path)
    if not cache.exists():
        with np.load(path, allow_pickle=False) as loaded:
            d = {k: loaded[k] for k in loaded.files}
        meta = json.loads(str(d["metadata"]))
        verification(d, meta, path, protocol)
        stats = analyze(d)
        with cache.with_suffix(".partial").open("wb") as stream:
            np.savez_compressed(stream, **stats, metadata=d["metadata"], source=h,
                                objects=d["objects"])
        cache.with_suffix(".partial").replace(cache)
    with np.load(cache, allow_pickle=False) as f:
        if str(f["source"]) != h:
            raise ValueError("Saved trial changed")
        data = {k: f[k] for k in f.files}
    info = json.loads(str(data.pop("metadata")))
    assert info["protocol"] == protocol
    return (info["task"], info["scene"], info["call"]), (data, info)


def chain(u, v):
    a, _ = u
    b, current = v
    assert str(a["last"]) == current["initial"]
    np.testing.assert_array_equal(b["prefix"], np.vstack((a["prefix"], a["commands"][0])))
    np.testing.assert_array_equal(a["objects"], b["objects"])


def panel(folder, out, protocol):
    packed = {}
    for name in sorted(folder.glob("*.npz")):
        key, record = reduce_file(name, out, protocol)
        if key in packed:
            raise ValueError("Duplicate trial")
        packed[key] = record
    if not packed:
        raise ValueError("No trials")
    items = sorted(packed)
    for task, seed, i in items:
        if i == split.CALLS[-1] and (task, seed, i-1) in packed:
            chain(packed[(task, seed, i-1)], packed[(task, seed, i)])
    fields = ("moments", "physical", "commands", "frames", "actual", "current", "ik", "bad")
    result = {k: np.stack([packed[x][0][k] for x in items]) for k in fields}
    result.update(task=np.array([a for a, _, _ in items]), scene=np.array([b for _, b, _ in items]),
                  call=np.array([c for _, _, c in items]), job=np.array([packed[x][1]["job"] for x in items]))
    return result


def skill(x, task, balanced):
    x = np.asarray(x, dtype=float)
    assert x.ndim == 1 and np.isfinite(x).all()
    tasks = np.unique(task)
    scores = np.array([x[task == t].mean() for t in tasks])
    out = dict(calls=float(x.mean()), per_task=dict(zip(tasks.tolist(), scores.tolist())))
    if balanced:
        assert len(tasks) == 18 and len(x) == 108
        rng = np.random.default_rng(594912)
        replicates = scores[rng.integers(0, len(tasks), size=(20000, len(tasks)))].mean(1)
        out["task_ci"] = np.quantile(replicates, [.025, .975]).tolist()
        out["positive_tasks"] = int((scores > 0.).sum())
    return out


def report(data, balanced):
    task = data["task"]
    score = lambda x: skill(x, task, balanced)
    result = dict(calls=len(task), tasks=len(set(task)), balanced=balanced,
                  jobs=np.unique(data["job"]).tolist(), ik=int(data["ik"].max()),
                  invalid=int(data["bad"].max()))
    offset = 0
    for factor, pairs in PAIRS.items():
        sl = slice(offset, offset+len(pairs))
        offset += len(pairs)
        values = data["physical"][:, sl].mean(1)
        result[factor] = {"effects": {k: score(v) for k, v in zip(COLUMNS, values.T)}}
        for j, when in enumerate(("pre", "post")):
            m = data["moments"][:, sl, j]
            z = {}
            for camera, idx in [("both", [0, 1]), ("exterior", [0]), ("wrist", [1])]:
                joint = m[:, :, :, idx, :].sum((2, 3))
                raw = image_scores(joint)
                img = {k: score(v) for k, v in zip(PICTURE, raw.mean(1).T)}
                ss = joint.sum((0, 1))
                img["actual_rms"] = float(np.sqrt(ss[1]/ss[-1]))
                img["imagined_rms"] = float(np.sqrt(ss[0]/ss[-1]))
                img["matches"] = int((raw[..., 3] == 1.).sum())
                img["ties"] = int((raw[..., 3] == .5).sum())
                img["comparisons"] = int(raw[..., 3].size)
                img["by_tick"] = image_scores(m[:, :, :, idx, :].sum(3)).mean((0, 1)).tolist()
                z[camera] = img
            result[factor][when] = z
    return result

def kernel(command_a, command_b, frame):
    """A sign flip of an action pair reverses its feature vector."""
    units = np.array([.08]*3+[.5]*9+[.5])
    n, t, _ = command_a.shape
    base = ((command_a+command_b)/2./units).reshape(n, -1)
    shift = ((command_b-command_a)/units).reshape(n, -1)
    x = frame.reshape(n, -1)/25.
    sim = np.exp(-.5*(cdist(base, base, "sqeuclidean")/t+
                      cdist(x, x, "sqeuclidean")/x.shape[1]))
    return (np.einsum("ij,kj->ik", shift, shift)/t)*(.25+.75*sim)


def errors(a, b, zz):
    """Mean squared residual from the cross-products of the two sample banks."""
    return np.einsum("ij,ij->i", np.einsum("ij,jk->ik", a, zz), b)


def conditional_scores(k, v, y, tasks, scenes, ridge):
    """Learn the coefficient on the same pixels after adjusting for the commands.

    The training objective is ||Y-XB-alpha*V||^2 + lambda*||B||^2. The
    unpenalized coefficient follows from eliminating B. All test residuals
    use weights estimated from the other training tasks and scene IDs.
    """
    n = len(tasks)
    assert len(scenes) == n and k.shape == (n, n) and y.shape == v.shape
    y, v = (np.asarray(z, float).reshape(n, -1) for z in (y, v))
    channels = y.shape[1]
    yy = np.einsum("ij,kj->ik", y, y)/channels
    vv = np.einsum("ij,kj->ik", v, v)/channels
    vy = np.einsum("ij,kj->ik", v, y)/channels
    left = np.eye(n)
    coefficient = np.full(n, np.nan)
    plain = np.full(n, np.nan)
    for task, scene in sorted(set(zip(tasks, scenes))):
        train = np.flatnonzero((tasks != task) & (scenes != scene))
        test = np.flatnonzero((tasks == task) & (scenes == scene))
        if len(train) == 0:
            raise ValueError("The control fit needs distinct tasks and scene IDs")
        rows = np.ix_(train, train)
        a = k[rows]
        lam = ridge*max(1.e-10, a.trace()/len(train))
        inv = solve(a+np.eye(len(train))*lam, np.eye(len(train)), assume_a="pos")
        left[np.ix_(test, train)] = -np.einsum("ij,jk->ik", k[np.ix_(test, train)], inv)
        num = np.sum(inv*vy[rows])
        den = np.sum(inv*vv[rows])
        coefficient[test] = num/den if den > 1.e-10 else 0.
        plain[test] = vy[rows].trace()/max(vv[rows].trace(), 1.e-10)
    prior = errors(left, left, yy)
    rv = coefficient[:, None]*left
    corrected = prior+errors(rv, rv, vv)-2.*errors(rv, left, vy)
    rev = rv-2.*np.diag(coefficient)
    swapped = prior+errors(rev, rev, vv)-2.*errors(rev, left, vy)
    assert np.min(corrected) >= -1.e-6
    results = dict(zero=yy.diagonal(), unscaled=(yy+vv-2.*vy).diagonal(),
                   linear=yy.diagonal()+plain**2*vv.diagonal()-2.*plain*vy.diagonal(),
                   commands=prior, plus_video=corrected, wrong_video=swapped, scale=coefficient,
                   marginal=prior-corrected, matched=swapped-corrected)
    if not all(np.isfinite(z).all() for z in results.values()):
        raise ValueError("Numerical failure")
    return results


def cv(data, factor, when, ridge):
    ix = np.asarray(PAIRS[factor])
    a, b = ix.T
    n = len(data["task"])
    def pair(x):
        return x.reshape(n*len(a), *x.shape[2:]).astype(float)
    cmd = data["commands"]
    y = data["actual"][:, :, when::2]
    v = data["frames"]
    k = kernel(pair(cmd[:, a]), pair(cmd[:, b]), np.repeat(data["current"], len(a), axis=0))
    rows = lambda name: np.repeat(data[name], len(a))
    out = conditional_scores(k, pair(v[:, b]-v[:, a]), pair(y[:, b]-y[:, a]),
                             rows("task"), rows("scene"), ridge)
    return {key: val.reshape(n, -1).mean(1) for key, val in out.items()}


def run(folder, out, check=False):
    protocol = plan(out)
    print("Generation", protocol, "analysis", sha(out/"analysis.json"), flush=True)
    if check:
        return
    d = panel(folder, out, protocol)
    full = len(d["task"]) == len(split.task_order())*len(split.SEEDS)*len(split.CALLS)
    info = report(d, full)
    saved = {k: d[k] for k in ("task", "scene", "call", "job", "moments", "physical", "ik", "bad")}
    for factor in ("video", "action", "repeat"):
        x = info[factor]
        print(factor, "decisions", len(d["task"]), "mm", x["effects"]["pinch_mm"]["calls"],
              "match", x["pre"]["both"]["paired_credit"]["calls"],
              "same video", x["effects"]["video_same"]["calls"])
        if full and factor != "repeat":
            for j, when in enumerate(("pre", "post")):
                for r in RIDGES:
                    measures = cv(d, factor, j, r)
                    key = f"cv_{when}_{r}"
                    x[key] = {k: skill(z, d["task"], True) for k, z in measures.items()}
                    for lab, values in measures.items():
                        saved[f"{factor}_{key}_{lab}"] = values
    np.savez_compressed(out/"measures.npz", **saved)
    (out/"summary.json").write_text(json.dumps(info, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--plan", action="store_true")
    a = p.parse_args()
    run(a.folder, a.out, a.plan)
