"""Represent uncertainty about movement using individual memories.

Compare applying an average observed response with choosing for the average
distance over those same predicted responses. For a Bernoulli distribution
over no movement and rigid transmission, the second rule recovers the raw
command ranking for any positive probability shared by every action.
Stratify decisions using the selected memories' earlier fingertip contacts.
These classifications are reserved for interpretation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from arm_data import prepare
from contact_score import summaries
from episodic_memory import make_prior, memory_values, TIMES
from memory_decisions import regret, distribute
from memory_menu import costs, goals, gather, SUBSETS
from tracker_analysis import read_points
from surface_analysis import sha
from color_evidence import TRACK_TIMES


def outcome_cost(step, v, goal):
    """Compute the expectation of the distance over the sampled positions."""
    a = np.zeros((len(step), len(goal), step.shape[1]), float)
    for value in v.T:
        a += costs(step*value[:, None, None], goal)/v.shape[1]
    return a.round(8)


def memory(t, root):
    p = t.p
    real, dream = read_points(p, root/"colors")
    prior = make_prior(p, t.mask, real, dream)
    j = [TRACK_TIMES.index(i) for i in (0,)+TIMES]
    actual = [p.index(i) for i in TIMES]
    v, good = memory_values(prior, np.arange(len(p.group)), p["hand0"], p["hand"][:, actual],
                            real[:, j, 0, 0])
    return v, good, prior


def panels(root, split, t, source):
    bank, _, c = gather(root, split)
    q = bank["rows"]
    tr = bank["indices_forecast"]
    values, good, prior = source
    assert np.all(good[tr]) and np.all(prior.usable[tr])
    assert np.all(t.p.task[tr] != t.p.task[q, None])
    assert np.all(t.p.seed[tr] != t.p.seed[q, None])
    assert np.all(t.p.split[tr] == "train")
    v = values[tr]
    np.testing.assert_array_equal(v.mean(1), bank["forecast"])
    with np.load(root/"contact-analysis"/"rotation.npz") as f:
        source_ids = f["rows"]
        mapping = np.full(len(t.p.task), -1, int)
        mapping[source_ids] = np.arange(len(source_ids))
        assert (mapping[tr] >= 0).all()
        src_pads = f["pad"][mapping[tr], 0, -1]
        phi = f["position"][mapping[tr], :27]
        contact = (src_pads & 3) == 3
    old = (phi[:, :, 1:]-phi[:, :, :1])*1000.
    g = c["position"][:, :27]
    realized = (g[:, 1:]-g[:, :1])*1000.
    x = c["choices"][:, 1:9]
    step = np.concatenate([x, .5*x[:, :6], 1.5*x[:, :6], 2.*x[:, :6]], axis=1)
    return bank, c, step, realized, v, contact, old


def score(ix, data, target, menu):
    bank, c, step, realized, v, contact, old = data
    x = step[ix][:, menu]
    s = v[ix]
    paid = costs(realized[ix][:, menu], target)
    raw = costs(x, target)
    avg = costs(x*s.mean(1)[:, None, None], target)
    policy = {"command": raw, "mean": avg, "risk": outcome_cost(x, s, target),
              "median": costs(x*np.median(s, axis=1)[:, None, None], target)}
    # Subsets based on terms present before outcomes. These do not use contact as input.
    if not np.any(np.isin(menu, (6, 7))):
        # The remaining 24 poses have matched XYZ changes in all source tasks.
        o = old[ix][:, :, menu]
        policy["branch_mean"] = costs(o.mean(1), target)
        policy["branch_risk"] = sum(costs(z, target) for z in o.transpose(1, 0, 2, 3))/o.shape[1]
    out = {}
    for k, a in policy.items():
        w = distribute(a, raw)
        out[k] = regret(paid, w).mean(1)
        out[k+"_size"] = (w*np.linalg.norm(x, axis=-1)[:, None]).sum(-1).mean(1)
    contrasts = [("command", "risk"), ("command", "mean"), ("mean", "risk"), ("mean", "median")]
    if "branch_mean" in policy:
        contrasts += [("command", "branch_mean"), ("command", "branch_risk"), ("branch_mean", "branch_risk")]
    for a, b in contrasts:
        out[a+"-"+b] = out[a]-out[b]
    return out

def run(root, out):
    out.mkdir(exist_ok=True, parents=True)
    spec = dict(source="Reused target goals. Selected memory set is fixed before the choice.",
        note="The analysis asks how maintaining uncertainty over those memories affects decisions.",
        primary="Mean versus expected cost, holding all eight measured fractions constant.",
        groups="Group by both-pad contact at the end of each original source action.",
        arms="Also measure previous 3D consequences using all 24 translation interventions.",
        sources={k: sha(Path(__file__).with_name(k)) for k in
                ("memory_distribution.py", "contact_score.py", "memory_menu.py")})
    text = json.dumps(spec, indent=2, sort_keys=True)+"\n"
    plan = out/"protocol.json"
    if plan.exists() and plan.read_text() != text:
        raise ValueError("Plan changed")
    plan.write_text(text)
    t = prepare(root, 12)
    source = memory(t, root)
    target = goals()["sphere"]
    for split in ("eval", "pilot", "rotation"):
        data = panels(root, split, t, source)
        bank, c, step, realized, v, contact, old = data
        ids = np.arange(len(v))
        count = contact.sum(1)
        groups = dict(all=np.ones_like(count, bool), mixed=(count > 0) & (count < 8),
                      held=count == 8, free=count == 0)
        result = {}
        for tag, menu in [("full", SUBSETS["full"]), ("translation", np.r_[0:6, 8:26])]:
            rows = [score(ix, data, target, menu) for ix in np.array_split(ids, 1+len(ids)//32)]
            all_values = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
            if tag == "full":
                with np.load(root/"menus"/(split+".npz")) as z:
                    np.testing.assert_allclose(z["forecast"], all_values["mean"], atol=1.e-8)
                    np.testing.assert_allclose(z["command"], all_values["command"], atol=1.e-8)
            result[tag] = {k: summaries(bank, g, all_values) for k, g in groups.items()}
            np.savez_compressed(out/(split+"-"+tag+".npz"), **all_values, rows=bank["rows"],
                                contact=contact, values=v)
            print(split, tag, result[tag]["all"]["mean-risk"], flush=True)
        (out/(split+".json")).write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.root, args.out)
