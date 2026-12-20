"""Audit the paired CPU Praxis episodes and report transfers by task.

Only scores from finished pairs enter the main contrasts. Task-level
uncertainty is computed once both layouts of all 16 primary tasks are present.
Two source tasks and the qualification trials remain separate. The nominal
trial can also serve as the uncorrected arm for retention under normal dynamics.
"""
from __future__ import annotations
import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from closed_loop import array_hash
from loop_plan import (COMPARISONS, PRIMARY, RETAIN, NEW_TASKS, bank, conditions,
                       sources, trials, sha, plan)

LABELS = PRIMARY + COMPARISONS + RETAIN
CONTRASTS = (PRIMARY, ("raw", "context"), ("context", "anchor_active"),
             ("raw", "pair_fixed"), ("anchor_active", "pair_fixed"),
             ("nominal", "raw"), ("nominal", "anchor_active"), RETAIN,
             ("nominal", "normal_active"))
FIELDS = ("number", "task", "scene", "scope", "origin", "condition", "method",
          "success", "success_tick", "ticks", "calls", "ik", "off", "target_mean_mm",
          "target_peak_mm", "controller_mm", "job", "source_sha", "initial", "first_input")


@dataclass
class Episode:
    record: dict
    input0: str
    latent0: np.ndarray
    poses0: np.ndarray
    state0: str
    time_limit: int


def audit(path, case, label, prior, software, protocol):
    controller, plant = conditions(prior, case, label)
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(str(f["metadata"]))
        expected = dict(task=case.task, scene=case.scene, index=case.index, seed=case.seed,
                        number=case.number, method=label, condition=case.family, group=case.scope,
                        calibration_origin=case.origin, protocol=protocol, software=software)
        for k, v in expected.items():
            if v != meta.get(k):
                raise ValueError(f"{path.name} has incompatible {k}")
        assert bool(f["finished"]) and meta["renderer"] and meta["prompt"] and meta["initial"]
        for key, target in (("estimate", controller.parameters), ("probes", controller.probes),
                            ("hidden", plant.parameters)):
            np.testing.assert_array_equal(f[key], target)
        r = json.loads(str(f["summary"]))
        n = int(r["ticks"])
        success = int(r["success"])
        limit = int(meta["time_limit"])
        assert 0 < n <= limit and not r["bad_rows"]
        if success:
            assert 0 < int(r["success_tick"]) <= n
            assert min(int(r["success_tick"])+15, limit) == n
        else:
            assert n == limit and r["success_tick"] is None
        steps, inputs, latent, checks, jobs = (f[k] for k in ("steps", "inputs", "latent", "checks", "jobs"))
        qpos, qvel, frames = f["qpos"], f["qvel"], f["images"]
        poses, corrected, actual, hand, grip = (f[k] for k in ("poses", "corrected", "actual", "hand", "grip"))
        calls = len(steps)
        assert steps.shape == (calls, 4) and calls == (n+26)//24
        assert len(checks) == len(inputs) == len(jobs) == len(latent) == calls
        assert latent.shape[1:3] == (1, 6) and latent.shape[-1] >= 40
        assert frames.shape == (calls+1, 144, 512, 3) and frames.dtype == np.uint8
        assert np.all(np.ptp(frames, axis=(1, 2, 3)) > 5)
        assert len(qpos) == len(qvel) == len(hand) == len(grip) == n+1
        assert hand.shape == (n+1, 7)
        assert all(np.isfinite(a).all() for a in (poses, actual, corrected, latent, hand, grip, qpos, qvel))
        assert poses.shape == (n, 13) and corrected.shape == actual.shape == (n, 12)
        np.testing.assert_allclose(controller.apply(poses[:, :12]), corrected, atol=1.e-11, rtol=0.)
        np.testing.assert_allclose(plant.apply(corrected), actual, atol=1.e-11, rtol=0.)
        np.testing.assert_array_equal(poses[:, 2:12], actual[:, 2:])
        start = 0
        for k, (offset, count, depth, seed) in enumerate(steps.astype(int)):
            batch = 24 if k else 21
            assert offset == start and depth == min(k, 1) and seed == case.seed+k
            assert count == min(n-offset, batch)
            assert len(inputs[k]) == 64 and len(checks[k]) == 64 and str(jobs[k]).isdigit()
            start += count
            # The recording retains executed rows only. A truncated final chunk
            # can be checked at the actuator but lacks unexecuted command rows.
            if count == batch:
                span = slice(offset, start)
                stamp = array_hash(poses[span], corrected[span], actual[span], qpos[start], qvel[start],
                                   hand[start], float(grip[start]), int(count))
                if stamp != checks[k]:
                    raise ValueError(f"Physical state or commands changed at call {k} in {path.name}")
        assert start == n
        target_mm = 1000.*np.linalg.norm(actual[:, :2]-poses[:, :2], axis=-1)
        shift_mm = 1000.*np.linalg.norm(corrected[:, :2]-poses[:, :2], axis=-1)
        assert float(shift_mm.max()) <= 40.+1.e-7
        row = dict(number=case.number, task=case.task, scene=case.scene, scope=case.scope,
                   origin=case.origin, condition=case.family, method=label, success=success,
                   success_tick=r["success_tick"], ticks=n, calls=calls,
                   ik=int(r["ik_misses"]), off=int(r["object_off_table"]),
                   target_mean_mm=float(target_mm.mean()), target_peak_mm=float(target_mm.max()),
                   controller_mm=float(shift_mm.mean()), job=",".join(np.unique(jobs)),
                   source_sha=sha(path), initial=meta["initial"], first_input=str(inputs[0]))
        state = array_hash(qpos[0], qvel[0], hand[0], grip[0], frames[0], meta["prompt"], meta["initial"])
        return Episode(row, str(inputs[0]), latent[0].copy(), poses[:21].copy(), state, limit)


def match(a, b):
    if a.input0 != b.input0 or a.state0 != b.state0 or a.time_limit != b.time_limit:
        raise ValueError("Paired episodes differ at the first decision")
    np.testing.assert_array_equal(a.latent0, b.latent0)
    n = min(len(a.poses0), len(b.poses0))
    np.testing.assert_array_equal(a.poses0[:n], b.poses0[:n])


def comparison(rows, scope, before, after, planned):
    block = {k: v for k, v in rows.items() if v["scope"] == scope}
    keys = [i for i in planned if (i, before) in block and (i, after) in block]
    z = {"completed": len(keys), "expected": len(planned), "missing": sorted(set(planned)-set(keys))}
    if not keys:
        return z
    x = np.array([block[i, before]["success"] for i in keys])
    y = np.array([block[i, after]["success"] for i in keys])
    d = y-x
    tasks = np.array([block[i, before]["task"] for i in keys])
    names, sizes = np.unique(tasks, return_counts=True)
    z.update(before=int(x.sum()), after=int(y.sum()), gains=[i for i, v in zip(keys, d) if v == 1],
             losses=[i for i, v in zip(keys, d) if v == -1], difference=float(d.mean()),
             both=int((x*y).sum()), neither=int(((1-x)*(1-y)).sum()), pairs=keys,
             by_task={t: [int(x[tasks == t].sum()), int(y[tasks == t].sum()), int(n)]
                      for t, n in zip(names, sizes, strict=True)})
    if scope == "primary" and len(keys) == len(planned):
        assert len(keys) == 32 and set(names) == set(NEW_TASKS) and np.all(sizes == 2)
        delta = np.array([d[tasks == t].mean() for t in NEW_TASKS])
        assert np.mean(delta) == d.mean()
        wins, losses = int(np.sum(delta > 0)), int(np.sum(delta < 0))
        samples = np.random.default_rng(50927).choice(delta, (50000, len(delta))).mean(axis=1)
        z["tasks"] = dict(wins=wins, losses=losses, ties=len(delta)-wins-losses,
            paired_interval=np.quantile(samples, [.025, .975]).tolist(),
            sign_p=float(binomtest(wins, wins+losses).pvalue) if wins+losses else 1.)
    return z


def qualify(a, b, case, records):
    """Independent setup jobs can expose changes in the sampled commands.

    Every scientific pair requires matching policy output. Save any setup
    discrepancy for diagnosis and exclude that comparison from paired scores.
    The rule for primary and source episodes always raises on mismatch.
    """
    try:
        match(a, b)
    except AssertionError:
        if case.scope != "qualify":
            raise
        n = min(len(a.poses0), len(b.poses0))
        gap = np.linalg.norm(a.poses0[:n, :3]-b.poses0[:n, :3], axis=1)*1000.
        records.append(dict(number=case.number, methods=[a.record["method"], b.record["method"]],
                            jobs=[a.record["job"], b.record["job"]], initial=a.input0,
                            latent_equal=bool(np.array_equal(a.latent0, b.latent0)),
                            mean_mm=float(gap.mean()), max_mm=float(gap.max())))
        return False
    return True


def analyze(data, prior, protocol, out):
    definition = protocol/"protocol.json"
    if json.loads(definition.read_text()) != json.loads(json.dumps(plan())):
        raise ValueError("Protocol mismatch")
    signature = sha(definition)
    memory = bank(prior)
    cases = trials()
    expected = {c.file(k): (c, k) for c in cases.values() for k in LABELS}
    extra = {p.name for p in data.glob("*.npz")}-set(expected)
    if extra:
        raise ValueError(f"Unexpected files {extra}")
    rows, conflicts, invalid = {}, [], set()
    for case in cases.values():
        earlier = []
        for k in LABELS:
            p = data/case.file(k)
            if p.is_file():
                e = audit(p, case, k, memory, sources(), signature)
                for ref in earlier:
                    if not qualify(ref, e, case, conflicts):
                        invalid.add((case.number, frozenset([ref.record["method"], k])))
                earlier.append(e)
                rows[case.number, k] = e.record
    panels = {}
    for scope in ("primary", "source", "qualify"):
        expected = [i for i, c in cases.items() if c.scope == scope]
        panels[scope] = {}
        for a, b in CONTRASTS:
            excluded = [i for i in expected if (i, frozenset((a, b))) in invalid]
            usable = {k: v for k, v in rows.items() if k[0] not in excluded}
            result = comparison(usable, scope, a, b, expected)
            if excluded:
                result["unmatched"] = excluded
            panels[scope][a+"-to-"+b] = result
    out.mkdir(parents=True, exist_ok=True)
    with (out/"episodes.csv").open("w", newline="") as f:
        stream = csv.DictWriter(f, fieldnames=FIELDS)
        stream.writeheader()
        stream.writerows(rows.values())
    result = dict(protocol=signature, scorer=sha(__file__), software=sources(), trials=len(rows),
                  groups=panels, unmatched_setup_pairs=conflicts)
    if conflicts:
        print("Unmatched setup comparisons", len(conflicts), "excluded from paired scores")
    (out/"summary.json").write_text(json.dumps(result, indent=1, allow_nan=False)+"\n")
    print("Validated", len(rows), "completed episodes")
    for name, item in panels.items():
        row = item["raw-to-anchor_active"]
        print(name, row["completed"], "of", row["expected"],
              row.get("before"), row.get("after"), row.get("gains"), row.get("losses"))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("protocol", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    analyze(a.directory, a.previous, a.protocol, a.out)
