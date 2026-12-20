"""Separate the information used to choose a probe from its measured outcome.

Compare the same final estimator when the next movement is selected before
the original experiment, after an exactly expected measurement, or after the
actual first measurement. The initial experiment, chosen probe and final
estimator use separate switches. No test goal enters experimental design.
"""
from __future__ import annotations

from pathlib import Path
import argparse
import json

import numpy as np

import response_memory as m
import response_score as sc
from response_data import Q, archive_trials, new_trials, subset, stack, sha


def prior_policy(mem, p):
    z = np.einsum("bk,bks->bs", mem.weight, mem.sensory[:, :, 0])
    first = np.zeros(len(mem.weight), int)
    expected = m.update(mem, mem.weight, first, z)
    before = m.select(mem, mem.weight, p)[0]["active"]
    pretend = m.select(mem, expected, p)[0]["active"]
    return dict(before=before, expected=pretend)


def choose(train, data, dist, k=m.N_NEAR):
    """Complete all decisions with the first response alone."""
    p = m.inputs(data)
    orig = np.zeros(len(dist), int)
    result = {}
    for source in m.SENSE:
        mem = m.committee(train, p, dist, sensor=source, k=k)
        first = m.reading(data, orig, source)
        post = m.update(mem, mem.weight, orig, first)
        policy, utility, spread = m.select(mem, post, p)
        decision = dict(**prior_policy(mem, p), **policy)
        predicted = np.einsum("bk,bks->bs", mem.weight, mem.sensory[:, :, 0])
        discrepancy = np.linalg.norm(first-predicted, axis=1)
        result[source] = dict(mem=mem, posterior=post, policy=decision, criterion=utility,
                              uncertainty=spread, surprise=discrepancy)
    return result


def finish(banks, p, first, second, move):
    """Use one observed follow-up on top of the first measurement."""
    a, b = banks[first], banks[second]
    np.testing.assert_array_equal(a["mem"].indices, b["mem"].indices)
    prior = a["posterior"]
    observed = m.reading(p, move, second)
    r = m.update(b["mem"], prior, move, observed)
    return np.where(m.duplicate(m.inputs(p), move)[:, None], prior, r)


def evaluate(p, banks, reference, name):
    b = len(p["task"])
    mem = banks["grip"]["mem"]
    params = {}
    recompute = {}
    for a in m.SENSE:
        for k, option in banks[a]["policy"].items():
            params[a+"-"+k] = finish(banks, p, a, a, option)
        for c in m.SENSE:
            for d in m.SENSE:
                probe = banks[a]["policy"]["active"]
                params["choose-"+a+"-first-"+c+"-second-"+d] = finish(banks, p, c, d, probe)
        idx = reference[name+"-"+a+"-active-probe"]
        np.testing.assert_array_equal(idx, banks[a]["policy"]["active"])
        recompute[a] = reference["score_"+name+"-"+a+"-active"]
    w = np.stack(list(params.values()), axis=1)
    goal = m.objectives(p)
    truth = p["displacement"][:, Q:, -1]
    cost = m.distances_to_goal(truth[:, None], goal)[:, 0]
    est = m.means(mem, w)
    price = m.expected_errors(mem, w, goal)
    values, _ = sc.assess(truth, cost, est, price)
    ratings = dict(zip(params.keys(), np.moveaxis(values, 1, 0), strict=True))
    for a in m.SENSE:
        np.testing.assert_allclose(ratings[a+"-active"], recompute[a], atol=1.e-9, rtol=0.)
    ww = sc.stable_mix(p["task"], p["scene"], b)
    changes, policies, stored = {}, {}, {}
    names = []
    for a in m.SENSE:
        choices = banks[a]["policy"]
        policies[a] = {key: dict(hist=np.bincount(v, minlength=Q).tolist(),
                                  different=int((v != choices["active"]).sum()))
                       for key, v in choices.items()}
        for key, v in choices.items():
            stored[a+"-"+key] = v
        stored[a+"-surprise"] = banks[a]["surprise"]
        for alternative in ("before", "expected", "uncertain"):
            names.append((a+"-"+alternative, a+"-active"))
        def key(first, second):
            return "choose-"+a+"-first-"+first+"-second-"+second
        names += [(key("grip", "grip"), key("marker", "grip")),
                  (key("grip", "grip"), key("grip", "marker")),
                  (key("grip", "marker"), key("marker", "marker")),
                  (key("marker", "grip"), key("marker", "marker"))]
    other = (banks["grip"]["policy"]["active"] != banks["marker"]["policy"]["active"])
    policies["changing_sensor"] = int(other.sum())
    for a in m.SENSE:
        for d in m.SENSE:
            suffix = "-first-"+a+"-second-"+d
            names.append(("choose-grip"+suffix, "choose-marker"+suffix))
    for u, v in names:
        delta = ratings[u]-ratings[v]
        for k in ("position", "effect", "decision"):
            changes[k+"/"+u+"-to-"+v] = delta[:, sc.MEASURES.index(k)]
    results = dict(n=b, selectors=policies, differences=sc.describe(p, changes),
                   means={k: dict(zip(sc.MEASURES, sc.weighted(x, ww).tolist())) for k, x in ratings.items()})
    return results, dict(**stored, **{"score_"+k: v for k, v in ratings.items()})


def run(root, out, group):
    pool = stack(archive_trials(root))
    source = subset(pool, pool["split"] == "train")
    if group == "source":
        query = subset(pool, pool["split"] == "eval")
    else:
        cross = stack(new_trials(root, root/"response-locked"/"contacts"))
        query = subset(cross, cross["split"] == "held")
    with np.load(root/"response-locked"/group/"scores.npz") as saved:
        ref = dict(saved)
    for key in ("task", "scene", "call", "cell"):
        np.testing.assert_array_equal(query[key], ref[key])
    distance = m.distances(m.inputs(query), m.inputs(source))
    out.mkdir(parents=True, exist_ok=True)
    result = dict(code=sha(Path(__file__)), protocol=sha(root/"response-locked"/"plan.json"))
    for name, d in distance.items():
        bank = choose(source, query, d)
        results, record = evaluate(query, bank, ref, name)
        np.savez_compressed(out/(name+".npz"), **record)
        result[name] = results
        print(name, "changes", results["selectors"]["changing_sensor"],
              "marker", [round(results["means"][f"marker-{k}"]["effect"], 3)
                         for k in ("before", "expected", "active", "uncertain")])
    (out/"results.json").write_text(json.dumps(result, indent=1, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("group", choices=("source", "held"))
    args = parser.parse_args()
    run(args.root, args.output, args.group)
