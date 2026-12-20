"""Score the first disputed command separately from repeated intervention."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from itertools import product
from pathlib import Path

import numpy as np

from audit_placement import check_commands
from first_difference import METHODS, TASKS, check_path, source
from loop_plan import sha
from placement_results import changes, check_source, records


def verify(runs, experiment, audit, blocks):
    metadata = json.loads((experiment/"complete.json").read_text())
    code = sha(Path(__file__).with_name("first_difference.py"))
    design = sha(Path(__file__).with_name("FIRST_DIFFERENCE.md"))
    assert metadata["code"] == code and metadata["design"] == design
    physical = records([audit])
    cases = list(product(blocks, range(len(TASKS)), (7, 8)))
    assert len(metadata["rows"]) == len(cases)
    reference = None
    results = []
    for (block, index, setting), file_case in zip(cases, metadata["rows"], strict=True):
        expected, parents = source(runs, block, index, setting)
        assert {k:v for k,v in file_case.items() if k != "paths"} == expected
        if reference is None:
            reference = parents["feedback"][0]["protocol"]
            check_source(json.loads(reference), runs)
        assert all(p[0]["protocol"] == reference for p in parents.values())
        row = dict(task=TASKS[index], scene=expected["scene"], setting=setting, block=block,
                   step=expected["step"], first=expected["first"], applied=None, delivered_before_hit=False, outcome={})
        if expected["step"] is None:
            # There is no qualifying decision at which to intervene. We impute
            # only the paired difference (zero), never the individual outcomes.
            assert not file_case["paths"]
            results.append(row)
            continue
        assert set(file_case["paths"]) == set(METHODS)
        paired = []
        for method in METHODS:
            path = experiment/(expected["stem"]+"-"+method+".npz")
            replay = physical.pop(path.name)
            with np.load(path, allow_pickle=False) as z:
                m = json.loads(str(z["metadata"]))
                assert m["protocol"] == reference and m["code"] == code and m["design"] == design
                assert (m["task"], m["scene"], m["world"]) == (row["task"], row["scene"], setting)
                assert replay["ticks"] == check_commands(z, m)
                assert replay["checked"] == m["contact_checks"]
                score = check_path(expected, method, parents[method], m, z)
                assert replay["sha"] == sha(path)
                assert file_case["paths"][method] == dict(**score, sha=replay["sha"])
                hit = score["hit"]
                row["outcome"][method] = dict(success=int(hit is not None),
                    retained=int(score["retained"] is True), dropped=int(score["retained"] is False),
                    late=int(hit is not None and score["retained"] is None), hit=hit,
                    ticks=score["ticks"], checks=replay["checked"])
                paired.append({k:z[k] for k in ("issued","physical","qpos","qvel","prefix")})
        start = row["first"]
        a, b = paired
        for k in ("issued","physical","qpos","qvel"):
            limit = start+int(k in ("qpos","qvel"))
            np.testing.assert_array_equal(a[k][:limit], b[k][:limit])
        assert not np.array_equal(a["issued"][start], b["issued"][start])
        delivery = changes(a["physical"], b["physical"])
        row["applied"] = delivery
        observed = [r["hit"] if r["hit"] is not None else r["ticks"] for r in row["outcome"].values()]
        row["delivered_before_hit"] = delivery is not None and delivery < min(observed)
        limit = min(len(a["physical"]), len(b["physical"])) if delivery is None else delivery
        assert limit >= start
        for k in ("qpos", "qvel"):
            np.testing.assert_array_equal(a[k][:limit+1], b[k][:limit+1])
        if not row["delivered_before_hit"]:
            assert all(p["hit"] == row["outcome"]["feedback"]["hit"] for p in row["outcome"].values())
        results.append(row)
    assert not physical
    return results


def summary(rows):
    cases = [r for r in rows if r["step"] is not None]
    result = dict(starts=len(rows), disputed=len(cases), delivered_before_hit=sum(r["delivered_before_hit"] for r in cases),
                  no_delivery=sum(r["applied"] is None for r in cases),
                  decisions_by_task=dict(Counter(r["task"] for r in cases)))
    for method in METHODS:
        paths = [r["outcome"][method] for r in cases]
        counts = {k:sum(p[k] for p in paths) for k in
                  ("success","retained","late","dropped","ticks","checks")}
        assert counts["success"] == counts["retained"]+counts["late"]+counts["dropped"]
        result[method] = counts
    for metric in ("success","retained"):
        groups = defaultdict(list)
        for row in rows:
            outcomes = row["outcome"]
            d = outcomes["feedback"][metric]-outcomes["wrong"][metric] if outcomes else 0
            groups[row["task"]].append(d)
        samples = np.asarray(list(groups.values()), dtype=float)
        means = samples.mean(1)
        rng = np.random.default_rng(9147)
        sim = rng.choice(means,(100000,len(means)),replace=True).mean(1)
        assert np.isclose(samples.mean(), means.mean())
        result[metric] = dict(wins=int((samples == 1).sum()), losses=int((samples == -1).sum()),
             all_starts=float(means.mean()), conditional=float(samples.sum()/len(cases)) if cases else None,
             task_interval=np.quantile(sim,[.025,.975]).tolist(), by_task=dict(zip(groups,map(float,means))))
    return result


def run(root, experiment, audit, dest):
    rows = verify(root, experiment, audit, [0,1,2])
    panels = {label:summary([r for r in rows if r["block"] in which])
              for label,which in (("initial",[0]), ("block1",[1]), ("block2",[2]),
                                  ("replication",[1,2]), ("pooled",[0,1,2]))}
    dest.mkdir(exist_ok=False)
    (dest/"summary.json").write_text(json.dumps(dict(rows=rows,panels=panels),allow_nan=False,indent=2)+"\n")
    for label, info in panels.items():
        print(label,info["disputed"],"/",info["starts"],"disputed, wins and losses",
              [(info[k]["wins"],info[k]["losses"]) for k in ("success","retained")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("root","experiment","audit","dest"):
        parser.add_argument(item, type=Path)
    run(**vars(parser.parse_args()))
