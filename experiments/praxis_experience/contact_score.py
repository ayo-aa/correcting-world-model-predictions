"""Link the contact interventions to previously frozen memory predictions.

Conditions defined by the native requested gripper trajectory are available
before execution. Groups defined by realized contact are descriptive only.
The sampled contacts can miss events occurring between control ticks.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from arm_branches import BASE, PROBES
from arm_data import prepare
from contact_sweep import GRID, GRIPS, H, NAMES, SAMPLES, plan, sha
from memory_decisions import distribute, loss, regret


def spec():
    return dict(sweep=plan(), scoring=sha(Path(__file__)),
        main="Average signed travel produced by three pairs of 24 mm opposed commands at tick 12.",
        comparison="Use the requested grip or prevent it opening past its first command.",
        subset="Start with requested closure above 0.5, end below 0.5. No observed outcomes in selection.",
        negative="Verify all states with an identical requested sequence under both interventions.",
        contact="Both pads touch the selected object at a control tick. External contacts come from outside the arm.",
        objects="Reuse the closest visible object to the proposed path in the original evaluation.",
        supplemental="Also force closure to zero or one throughout. Report each group separately.",
        choice="Test a 6 mm desired object shift using three more translation sizes for each direction.",
        uncertainty="Equal weight per episode with a qualifying observation. Resample paired IDs over the available groups.")


def load(t, bank, root, folder):
    p = t.p
    rows = bank["rows"]
    oid = bank["obj"]
    group = p.group[rows]
    selected = []
    target = hashlib_json(plan())
    for g in np.unique(group):
        record = p.meta[g]
        indices = np.flatnonzero(group == g)
        ids = rows[indices]
        name = record["name"]+".npz"
        with np.load(folder/name, allow_pickle=False) as f, np.load(root/"arm"/name, allow_pickle=False) as prev:
            assert bool(f["verified"]) and str(f["spec"]) == target
            assert str(f["source"]) == sha(root/"tapes"/name)
            assert str(f["original"]) == record["digest"]
            np.testing.assert_array_equal(f["objects"], prev["objects"])
            np.testing.assert_array_equal(f["start_sha"], prev["start_sha"])
            np.testing.assert_array_equal(f["call"], prev["call"])
            np.testing.assert_array_equal(f["tick"], prev["tick"])
            for a, b in (("modes", GRIPS), ("actions", NAMES), ("steps", SAMPLES), ("grid", GRID)):
                np.testing.assert_array_equal(f[a], b)
            # Recheck all nine original conditions on every object and both horizons.
            h = np.where(np.isin(prev["horizons"], SAMPLES))[0]
            j = [0, *range(len(PROBES), len(PROBES)+8)]
            np.testing.assert_array_equal(f["positions"][:, :9], prev["positions"][:, BASE][:, j][:, :, h])
            np.testing.assert_array_equal(f["hand"][:, :9], prev["sensor"][:, BASE][:, j][:, :, h])
            k = p["call"][ids]
            obj = oid[indices] if len(f["objects"]) > 1 else np.zeros_like(k)
            pos = f["positions"][k, :, -1, obj, :].astype(float)
            pad = f["contacts"][k, :, :, obj]
            assert pad.shape == (len(k), len(GRID), H+1)
            kept = (pad & 3) == 3
            surrounding = (pad & 4) != 0
            flags = f["flags"][k]
            selected.append((indices, pos, kept, surrounding, flags, pad))
    index, pos, kept, surrounding, flags, pad = [np.concatenate(z) for z in zip(*selected)]
    order = np.argsort(index)
    np.testing.assert_array_equal(index[order], np.arange(len(rows)))
    pos, kept, surrounding, flags, pad = [a[order] for a in (pos, kept, surrounding, flags, pad)]
    assert np.isfinite(pos).all()
    return pos, kept, surrounding, flags, pad


def hashlib_json(d):
    import hashlib
    return hashlib.sha256((json.dumps(d, indent=2, sort_keys=True)+"\n").encode()).hexdigest()


def summaries(bank, sel, measures):
    g = bank["group"]
    episode = np.unique(g[sel])
    result = dict(n=int(sel.sum()), episodes=len(episode))
    if not len(episode):
        return result
    ix = [np.flatnonzero((g == k) & sel) for k in episode]
    s = np.array([bank["scene"][v[0]] for v in ix])
    result["scenes"] = len(np.unique(s))
    for key, val in measures.items():
        assert val.ndim == 1 and np.isfinite(val).all()
        m = np.array([val[v].mean() for v in ix])
        result[key] = dict(mean=float(m.mean()), pooled=float(val[sel].mean()))
        if result["scenes"] >= 6:
            rng = np.random.default_rng(800361)
            us = np.unique(s)
            n = np.array([(s == a).sum() for a in us])
            z = np.array([m[s == a].sum() for a in us])
            draw = rng.integers(0, len(us), (20000, len(us)))
            result[key]["interval"] = np.quantile(z[draw].sum(1)/n[draw].sum(1), [.025, .975]).tolist()
    return result

def choices(bank, positions, cmd):
    # The nominal move is the reference. The menu excludes this move.
    shifts = cmd[:, 1:7]
    options = np.concatenate([cmd[:, 1:9], .5*shifts, 1.5*shifts, 2.*shifts], axis=1)
    truth = (positions[:, 1:len(NAMES)]-positions[:, :1])*1.e3
    assert options.shape == truth.shape
    true = loss(truth, "shift_6")
    direct = loss(options, "shift_6")
    raw = regret(true, distribute(direct))
    result = dict(commands=raw.mean(1))
    for k in ("current", "forecast", "taps", "imagined_only", "finger_end"):
        c = loss(options*bank[k][:, None, None], "shift_6")
        z = regret(true, distribute(c, direct))
        result[k] = z.mean(1)
        result["benefit_"+k] = (raw-z).mean(1)
    return result


def score(t, bank, root, folder):
    from arm_coupling import tool
    p = t.p
    pos, kept, external, flags, pad = load(t, bank, root, folder)
    rows = bank["rows"]
    g = p["commands"][rows, :H, -1]
    shift = np.array([GRID.index((m, 0)) for m in range(4)])
    offset = shift[:, None]+np.arange(9)[None]
    x = pos[:, offset]
    stay = kept[:, offset]
    diag = (x[:, :, 1:7:2]-x[:, :, 2:7:2])*1000.
    np.testing.assert_allclose(diag[:, 0], bank["effect"][:, :3], atol=.0001)
    direct = np.diagonal(diag, axis1=-2, axis2=-1)
    gain = direct.mean(-1)
    # Hold the same request whenever the native command never opens past its first row.
    same = np.all(g >= g[:, :1], axis=1)
    for arr in (x, stay, external[:, offset]):
        np.testing.assert_array_equal(arr[same, 0], arr[same, 1])
    hands = tool(t.arm[rows, :, H-1])
    proposal = np.concatenate([hands[:, :1], hands[:, len(PROBES):]], axis=1)
    cmd = (proposal-proposal[:, :1])*1.e3
    menu = choices(bank, pos, cmd)
    both = kept[:, 0, 0]
    hold = kept[:, 0, H]
    classes = dict(all=np.ones(len(rows), bool), opening=(g[:, 0] > .5) & (g[:, -1] < .5),
                   same=same, not_opening=~((g[:, 0] > .5) & (g[:, -1] < .5)),
                   held=both & hold, lost=both & ~hold, gained=~both & hold, free=~both & ~hold)
    means = dict(uncorrected=gain[:, 0], restricted=gain[:, 1], free_open=gain[:, 2],
                 maximum_closure=gain[:, 3], closure_minus_open=gain[:, 3]-gain[:, 2],
                 effect=gain[:, 1]-gain[:, 0], absolute_effect=np.abs(gain[:, 1]-gain[:, 0]),
                 contact=hold.astype(float), contact_floor=kept[:, shift[1], H].astype(float),
                 contact_change=kept[:, shift[1], H].astype(float)-hold,
                 lost=(both & ~hold).astype(float), other=external[:, 0, H].astype(float),
                 mismatch=(stay[:, 0, 1:, H] != hold[:, None]).mean(1),
                 error=bank["error_forecast"].mean(1), estimated=bank["forecast"]*24.)
    out = dict(groups={k: summaries(bank, sel, means) for k, sel in classes.items()},
               extended=summaries(bank, classes["all"], menu),
               totals=dict(flags=dict(zip(('task_failed', 'ik_miss', 'bad_command'), flags.sum((0, 1)).tolist())), cases=len(rows),
                           matched=int(same.sum()), branches=int(np.prod(flags.shape[:2]))))
    return out, dict(**{k: bank[k] for k in ("rows", "call", "task", "scene", "group")},
                     requested=g, direct=direct, pad=pad, flags=flags, choices=cmd, position=pos)


def run(root, folder, out, splits):
    out.mkdir(exist_ok=True, parents=True)
    path = out/"protocol.json"
    protocol = json.dumps(spec(), indent=2, sort_keys=True)+"\n"
    if path.exists() and path.read_text() != protocol:
        raise ValueError("Protocol changed")
    path.write_text(protocol)
    if not splits:
        return
    t = prepare(root, 12)
    for split in splits:
        with np.load(root/"retrieval-controls"/("point-"+split+".npz")) as z:
            bank = {k: z[k] for k in z.files}
        findings, data = score(t, bank, root, folder)
        np.savez_compressed(out/(split+".npz"), **data)
        (out/(split+".json")).write_text(json.dumps(findings, allow_nan=False, indent=2)+"\n")
        print("Checked", split, findings["totals"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "folder", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("splits", choices=["pilot", "eval", "rotation"], nargs="+")
    a = p.parse_args()
    run(a.root, a.folder, a.out, a.splits)
