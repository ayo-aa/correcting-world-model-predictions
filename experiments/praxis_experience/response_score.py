"""Evaluate acquisition, forecasting and goal choice on a fixed support-query split."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from response_data import (LABELS, Q, DIRECTIONS, GRIP, TRIALS, NEW_TASKS, archive_trials,
                           new_trials, sha, stack, subset)
import response_memory as model

MEASURES = ("position", "arm", "grip", "effect", "keep", "carry", "decision", "wins")
PRIMARY = "forecast-grip"
FIXED_METRIC = "effect"
NAMES = ("proprio", "images", "forecast")
UNCERTAINTY_SEED = 184228
REPLICATIONS = 20000


def outcomes(x):
    """Apply the declared contrasts to any B x ... x 24 x 3 tensor."""
    z = x.reshape(*x.shape[:-2], 4, 6, 3)
    arm = z[..., ::2, :]-z[..., 1::2, :]
    grip = z[..., 3, :, :]-z[..., 2, :, :]
    return arm, grip


def assess(truth, loss, predictions, preferences):
    """Rank candidate actions, resolving ties in their common presentation order.

    The primary forecast score equally weights opposed arm movements and
    open-versus-closed comparisons. Position error is an additional check.
    The decision score weights keeping and carrying equally.
    """
    assert truth.ndim == 3 and predictions.ndim == 4
    b, n, c, d = predictions.shape
    assert c == 24 and d == 3 and truth.shape == (b, c, d)
    assert preferences.shape == (b, n, 7, c) and loss.shape == (b, 7, c)
    delta = predictions-truth[:, None]
    err = np.linalg.norm(delta, axis=-1).mean(-1)
    arm, grip = outcomes(delta)
    ax = np.linalg.norm(arm, axis=-1).mean(axis=(-1, -2))
    gr = np.linalg.norm(grip, axis=-1).mean(axis=-1)
    choice = preferences.argmin(-1)
    idx = np.arange(b)[:, None, None], np.arange(7)[None, None], choice
    paid = loss[idx]
    extra = paid-loss.min(-1)[:, None]
    assert extra.min() >= -1.e-8 and np.isfinite(extra).all()
    still, carry = extra[:, :, 0], extra[:, :, 1:].mean(-1)
    hit = .5*((still < .5).astype(float)+(extra[:, :, 1:] < .5).mean(-1))
    result = np.stack((err, ax, gr, .5*(ax+gr), still, carry, .5*(still+carry), hit), axis=-1)
    assert np.isfinite(result).all()
    return result, choice


def stable_mix(tasks, scenes, number, equal=True):
    """Return row weights with equal task, scene and within-scene weight."""
    task, tid = np.unique(tasks, return_inverse=True)
    unique, sid = np.unique(np.char.add(np.char.add(tasks.astype(str), "_"), scenes.astype(str)),
                            return_inverse=True)
    assert np.all(np.bincount(sid) > 0)
    scene_weight = 1./np.bincount(sid)[sid]
    if equal:
        per = np.bincount(tid, weights=scene_weight)
        w = scene_weight/per[tid]/len(task)
    else:
        w = scene_weight/len(unique)
    assert len(w) == number and np.isclose(w.sum(), 1.)
    return w


def predicted(query, mem, w, picks):
    goal = model.objectives(query)
    truth = query["displacement"][:, Q:, -1]
    loss = model.distances_to_goal(truth[:, None], goal)[:, 0]
    weights = np.concatenate([mem.weight[:, None], w], axis=1)
    mean = model.means(mem, weights)
    expected = model.expected_errors(mem, weights, goal)
    data, choices = assess(truth, loss, mean, expected)
    point, decision = assess(truth, loss, mean, model.distances_to_goal(mean, goal))
    alt_truth = query["instructed"][:, Q:, -1]
    alt_loss = model.distances_to_goal(alt_truth[:, None], goal)[:, 0]
    named, _ = assess(alt_truth, alt_loss, mean, expected)
    return dict(data=data, point=point, named=named, choices=choices,
                point_choices=decision, mean=mean, strategy=picks)


def label_results(p, record, fixed, prefix):
    table = {}
    n = len(p["scene"])
    idx = np.arange(n)
    primary = record["data"]
    chosen = record["strategy"]
    t = primary[:, 1:]
    for label, values in (("prior", primary[:, 0]), ("one", t[:, 0]),
                          ("random", t[:, 1:].mean(1)), ("fixed", t[:, fixed])):
        table[prefix+"-"+label] = values
    for j, k in enumerate(LABELS[1:], 1):
        table[prefix+"-probe-"+k] = t[:, j]
    for name, which in chosen.items():
        table[prefix+"-"+name] = t[idx, which]
    a = chosen["active"]
    table[prefix+"-mean"] = record["point"][idx, a+1]
    table[prefix+"-named"] = record["named"][idx, a+1]
    return table


def baselines(p):
    goal = model.objectives(p)
    truth = p["displacement"][:, Q:, -1]
    loss = model.distances_to_goal(truth[:, None], goal)[:, 0]
    price = {}
    for model_name, v in model.aimed(p).items():
        pred = v[:, None, Q:]
        perf, _ = assess(truth, loss, pred, model.distances_to_goal(pred, goal))
        price[model_name] = perf[:, 0]
    return price


def study(a, b, fixed=None, requested=None):
    assert set(a["split"]) == {"train"}
    assert set(a["scene"]).isdisjoint(b["scene"])
    dists = model.distances(model.inputs(b), model.inputs(a))
    scores = baselines(b)
    details, instructed = {}, {}
    for k in NAMES:
        for sensor in model.SENSE:
            name = k+"-"+sensor
            if requested is not None and name not in requested:
                continue
            mem, w, choice, gain, var = model.infer(a, b, dists[k], sensor)
            row = predicted(b, mem, w, choice)
            if fixed is None:
                weights = stable_mix(b["task"], b["scene"], len(b["scene"]))
                values = row["data"][:, 2:, MEASURES.index(FIXED_METRIC)]
                j = int(1+np.sum(weights[:, None]*values, axis=0).argmin())
            else:
                j = fixed[name]
            instructed[name] = j
            scores.update(label_results(b, row, j, name))
            details[name] = dict(gain=gain, variance=var, strategy=choice, data=row["data"],
                                 mean=row["mean"], choices=row["choices"], indices=mem.indices, weights=w)
    return scores, details, instructed

def weighted(x, w):
    return np.einsum("i,i...->...", w, x)


def direct_choice(p):
    """Separate decision baseline. Close for carrying. Release on the table.

    Among the six directions, choose the hand endpoint nearest each target.
    The grip heuristic uses the observed pinch height and the current finger
    opening. The carry goal always uses closure.
    """
    ref = p["displacement"][:, Q:, -1]
    loss = model.distances_to_goal(ref[:, None], model.objectives(p))[:, 0]
    shift = p["request"][:, Q:Q+6, -1]
    goal = model.objectives(p)
    g = p["palm"][:, 7]
    height = np.array([model.hand_position(a)[2] for a in p["palm"]])
    keep = ((height > .060) & (g > .10) & (g < .90))
    which = np.linalg.norm(shift[:, None]-goal[:, :, None], axis=-1).argmin(-1)
    def choose(closed):
        picks = which+18
        picks[:, 0] = which[:, 0]+np.where(closed, 18, 12)
        paid = np.take_along_axis(loss, picks[..., None], axis=-1)[..., 0]-loss.min(2)
        out = .5*(paid[:, 0]+paid[:, 1:].mean(-1))
        return np.column_stack((paid[:, 0], paid[:, 1:].mean(-1), out))
    return {"direct": choose(keep), "open": choose(np.zeros(len(keep), bool)),
            "closed": choose(np.ones(len(keep), bool))}


def grouped(p, values):
    """Within-source tests pair scene IDs. New-task tests resample tasks."""
    labels = p["task"] if set(p["split"]) == {"held"} else p["scene"]
    units = np.unique(labels)
    means = []
    for u in units:
        ix = labels == u
        # Different tasks can have different numbers of calls for one scene.
        # The contrast must use the same episode weights as the point estimates.
        w = stable_mix(p["task"][ix], p["scene"][ix], int(ix.sum()))
        means.append(weighted(values[ix], w))
    return units, np.stack(means)


def describe(p, measures):
    flat = np.column_stack(list(measures.values()))
    units, data = grouped(p, flat)
    n = len(units)
    w = stable_mix(p["task"], p["scene"], len(flat))
    np.testing.assert_allclose(data.mean(0), weighted(flat, w), atol=1.e-8, rtol=0.)
    rng = np.random.default_rng(UNCERTAINTY_SEED)
    draw = rng.integers(0, n, size=(REPLICATIONS, n))
    result = {}
    for j, k in enumerate(measures):
        x = data[:, j]
        boot = x[draw].mean(1)
        result[k] = dict(mean=float(x.mean()), interval=np.quantile(boot, [.025, .975]).tolist(),
                         per_unit=dict(zip(map(str, units), x.tolist())),
                         positive=int((x > 1.e-8).sum()), negative=int((x < -1.e-8).sum()))
    return result


def report(p, scores, details, fixed, output):
    output.mkdir(parents=True, exist_ok=True)
    h = stable_mix(p["task"], p["scene"], len(p["scene"]))
    direct = direct_choice(p)
    paired = {}
    saved = {k: p[k] for k in ("task", "split", "scene", "call", "cell", "body", "target", "job",
                                "any_failure", "same_target")}
    for name, info in details.items():
        a = info["strategy"]["active"]
        # Reassign the same set of follow-up tests independently of what was
        # measured. Compute the exact mean over permutations of this set.
        freq = np.bincount(a, weights=h, minlength=Q)
        scores[name+"-reassigned"] = np.einsum("nkp,k->np", info["data"][:, 1:], freq)
        for k in ("active", "uncertain"):
            saved[name+"-"+k+"-probe"] = info["strategy"][k]
        for k in ("choices", "mean", "indices", "weights", "gain", "variance"):
            saved[name+"-"+k] = info[k]
        for prev, follow in (("prior", "one"), ("one", "active"), ("prior", "active"),
                             ("random", "active"), ("fixed", "active"), ("uncertain", "active"),
                             ("reassigned", "active"), ("mean", "active")):
            for metric in ("effect", "decision"):
                j = MEASURES.index(metric)
                paired[f"{metric}/{name}/{prev}-to-{follow}"] = (
                    scores[name+"-"+prev][:, j]-scores[name+"-"+follow][:, j])
    for a, b in (("proprio-grip-active", "images-grip-active"),
                 ("images-grip-active", PRIMARY+"-active"), ("proprio-grip-active", PRIMARY+"-active"),
                 (PRIMARY+"-active", "forecast-marker-active"), ("gated", PRIMARY+"-active"),
                 ("hand", PRIMARY+"-active"), ("stationary", PRIMARY+"-active")):
        for metric in ("position", "effect", "decision"):
            j = MEASURES.index(metric)
            paired[f"{metric}/{a}-to-{b}"] = scores[a][:, j]-scores[b][:, j]
    for name, values in direct.items():
        for option in (PRIMARY+"-prior", PRIMARY+"-one", PRIMARY+"-fixed", PRIMARY+"-active",
                       "proprio-grip-active", "forecast-marker-active"):
            paired[f"decision/{name}-to-{option}"] = values[:, 2]-scores[option][:, MEASURES.index("decision")]
    average = {k: dict(zip(MEASURES, weighted(v, h).tolist())) for k, v in scores.items()}
    pol = {k: dict(zip(("keep", "carry", "decision"), weighted(v, h).tolist())) for k, v in direct.items()}
    hist = {k: np.bincount(v["strategy"]["active"], minlength=Q).tolist() for k, v in details.items()}
    identity = "|".join(map(str, sorted(set(p["split"]))))
    result = dict(n=len(h), split=identity, tasks=sorted(set(p["task"])), scenes=np.unique(p["scene"]).tolist(),
                  fixed=fixed, followup=hist, performance=average, policy=pol, differences=describe(p, paired),
                  flags=p["any_failure"].sum((0, 1)).tolist(), matched=int(p["same_target"].sum()))
    extra = {"score_"+k: v for k, v in scores.items()}
    extra.update({"rule_"+k: v for k, v in direct.items()})
    np.savez_compressed(output/"scores.npz", **saved, **extra)
    (output/"results.json").write_text(json.dumps(result, sort_keys=True, indent=1, allow_nan=False)+"\n")
    print(identity, len(h), len(result["tasks"]), "effects, decision loss",
          [(k, round(average[k]["effect"], 3), round(average[k]["decision"], 3))
           for k in (PRIMARY+"-prior", PRIMARY+"-one", PRIMARY+"-fixed", PRIMARY+"-active")])
    return result

def design(folder, fixed):
    folder.mkdir(parents=True, exist_ok=True)
    names = ("response_data.py", "response_memory.py", "response_score.py", "replay.py")
    from cross_contact import design as contact_protocol
    spec = dict(code={k: sha(Path(__file__).with_name(k)) for k in names},
                contact=contact_protocol(folder/"contacts"), neighbors=model.N_NEAR, trials=TRIALS,
                first="Observe the original, select one experiment before receiving the goal.",
                follow=LABELS, fixed=fixed, selection=FIXED_METRIC, sensors=model.SENSE,
                marker="Special comparison with exact displacement of the preselected object in each probe.",
                assignment="Score the initial object closest to the proposed pinch path. No object input.",
                secondary="Score the first named color wherever it is unambiguous.",
                original="Source training includes 64 H100 episodes with simulator-labeled alternatives.",
                period="0.8 seconds after the start. Grip reporting at 0.4 and 0.8 seconds.",
                motion="Weight three axis contrasts at each grip and closure versus opening equally by group.",
                hypothesis="Experience improves prediction of the effects of new actions and reduces goal error.",
                contrasts=["prior-to-one", "one-to-active", "fixed-to-active", "images-to-forecast"],
                main=PRIMARY, score=["effect", "decision"],
                outcomes="Give keeping the object still and carrying it to six targets equal total weight.",
                targets="The intended pinch displacement plus 12 mm in six signed directions, and zero.",
                primary_controls="Compare to the prespecified pilot optimum and a task-independent grip rule.",
                control="Random averages the five probes. Reassignment preserves the selected marginal mix.",
                unit="Average four proposals and two calls per layout, three layouts per task. Bootstrap tasks.",
                caution="Source tests and marker, alternate-object and subgroup comparisons are exploratory.",
                required=list(NEW_TASKS), scenes=[4012, 4013, 4016], calls=[3, 4], cells=[0, 1, 2, 3],
                bootstrap=[REPLICATIONS, UNCERTAINTY_SEED])
    path = folder/"plan.json"
    content = json.dumps(spec, indent=2, sort_keys=True)+"\n"
    if not path.exists():
        path.write_text(content)
    if content != path.read_text():
        raise ValueError("Analysis protocol differs from the one on disk")
    return sha(path)


def main(root, out, phase):
    pool = stack(archive_trials(root))
    t = subset(pool, pool["split"] == "train")
    pilot = subset(pool, pool["split"] == "pilot")
    assert len(t["task"]) == 1021 and len(pilot["task"]) == 120
    scores, details, fixed = study(t, pilot)
    print("Protocol", design(out, fixed), "fixed", fixed)
    if phase == "plan":
        report(pilot, scores, details, fixed, out/"pilot")
        return
    if phase == "source":
        test = subset(pool, pool["split"] == "eval")
        assert len(test["task"]) == 252
    else:
        trials = stack(new_trials(root, out/"contacts"))
        test = subset(trials, trials["split"] == phase)
        plan = json.loads((out/"plan.json").read_text())
        keys = {(t, s, c, i) for t in plan["required"] for s in plan["scenes"]
                for c in plan["calls"] for i in plan["cells"]}
        if phase == "held":
            present = set(zip(*[test[k] for k in ("task", "scene", "call", "cell")], strict=True))
            if keys != present:
                raise ValueError(f"Unbalanced data. Missing {len(keys-present)} of {len(keys)}")
    result = study(t, test, fixed)
    report(test, *result, out/phase)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("phase", choices=("plan", "source", "held"))
    args = ap.parse_args()
    main(args.root, args.out, args.phase)
