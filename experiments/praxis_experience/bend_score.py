"""Evaluate transfer of learned delay compensation to changes in move direction."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from bend_plan import CELLS, CONDITIONS, STEPS, freeze, choices, sha
from local_branches import restore, snap


ACTIONS = ("raw", "first", "sham", "reverse", "final", "final_sham", "mean", "centered",
           "anchored", "direct", "inverse", "ordinary_shift")
FIELDS = ("path_mm", "middle_mm", "end_mm", "maximum_mm", "angle", "grip", "object_mm",
          "ik", "bad", "fall", "hit")
COMPARISONS = (("raw", "first"), ("sham", "first"), ("first", "direct"), ("first", "inverse"),
               ("raw", "mean"), ("raw", "centered"), ("raw", "anchored"), ("first", "final"),
               ("final_sham", "final"), ("mean", "first"), ("ordinary_shift", "first"))
TIMES = np.arange(STEPS)
SHIFT = np.rint(2.*np.sin(np.pi*TIMES/(STEPS-1))**2).astype(int)


def rms_parts(poses, reference):
    d = np.linalg.norm(poses[:, :3]-reference[:, :3], axis=1)*1000.
    p, q = poses[:, 3:7], reference[:, 3:7]
    sim = np.sum(p*q, axis=1)/(np.linalg.norm(p, axis=1)*np.linalg.norm(q, axis=1))
    angle = np.degrees(2.*np.arccos(np.abs(sim).clip(0., 1.)))
    return [d.mean(), d[6:18].mean(), d[-1], d.max(), angle.mean(), np.abs(poses[:, 7]-reference[:, 7]).mean()]


def validate(output, item, tape, spec):
    tick, k = item["tick"], item["call"]
    assert (int(tape["seed"][k]), int(tape["start"][k]), int(tape["length"][k])) == (item["seed"], tick, STEPS)
    with np.load(output, allow_pickle=False) as f:
        assert str(f["spec"]) == spec and json.loads(str(f["item"])) == item
        assert str(f["prompt"]) == str(tape["prompt"]) and str(f["job"]).isdigit()
        np.testing.assert_array_equal(f["cells"], CELLS)
        np.testing.assert_array_equal(f["history"], tape["hand"][tick-21:tick+1].astype("f4"))
        np.testing.assert_array_equal(f["grip"].ravel(), tape["finger"][tick-21:tick+1].astype("f4"))
        x, norm, amp = f["commands"], f["normalized"], f["amplitudes"]
        assert x.shape == (len(CELLS), STEPS, 13) and norm.shape == (len(CELLS), STEPS, 10)
        assert amp.shape == (len(CELLS),) and np.all(amp[:2] == 0.) and np.all(amp[2:] > 0.)
        for y in (x, norm):
            assert np.isfinite(y).all()
            np.testing.assert_array_equal(y[0], y[1])
            np.testing.assert_array_equal(y[2], y[-1])
    return x.astype(float)


def controllers(x):
    b = dict(zip(CELLS, x, strict=True))
    u = b["reference"]
    delta = b["first_plus"][:, :3]-u[:, :3]
    def add(xyz):
        v = u.copy()
        v[:, :3] += xyz
        return v
    def change(ids):
        v = u.copy()
        v[:, :12] = u[ids, :12]
        return v
    forward = change(np.minimum(STEPS-1, TIMES+2))
    avg = np.mean(forward[:, :3]-u[:, :3], axis=0)
    result = dict(raw=u, first=b["first_plus"], sham=b["sham_plus"], reverse=b["first_minus"],
        final=b["final_plus"], final_sham=b["final_sham_plus"], mean=add(delta.mean(0)),
        centered=add(delta-delta.mean(0)), anchored=add(delta-np.linspace(delta[0], delta[-1], STEPS)),
        direct=change(TIMES+SHIFT), inverse=forward, ordinary_shift=add(avg))
    assert tuple(result) == ACTIONS
    for label in ("anchored", "direct"):
        np.testing.assert_array_equal(result[label][[0, -1]], u[[0, -1]])
    return result


def shift(u, before=None):
    v = u.copy()
    v[2:, :12] = u[:-2, :12]
    v[:2, :12] = u[0, :12] if before is None else before[-2:, :12]
    return v


def align(x):
    a = dict(zip(CELLS, x, strict=True))
    u = a["reference"][:, :3]
    d = u[TIMES+SHIFT]-u[TIMES-SHIFT]
    out = {}
    for name, control in (("first", "sham"), ("final", "final_sham")):
        delta = a[name+"_plus"][:, :3]-a[name+"_minus"][:, :3]
        null = a[control+"_plus"][:, :3]-a[control+"_minus"][:, :3]
        for form, fx in (("raw", lambda z: z), ("centered", lambda z: z-z.mean(0)),
                         ("velocity", lambda z: np.diff(z, axis=0))):
            goal, response = fx(d), fx(delta-null)
            out[name+"_"+form] = [float(1.e6*np.sum(goal*response)), float(1.e6*np.sum(goal*goal))]
        out[name+"_endpoint_mm"] = float(1000.*np.linalg.norm(delta[-1]))
    return out


def environment(cfg, name):
    from praxis_sim.env import SimEnv
    from praxis_sim.config import SimConfig, from_dict
    c = from_dict(SimConfig, cfg)
    c.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    c.task.name = name
    s = c.env_config()
    s.render = False
    return SimEnv(s)


def replay(env, item, tape, native):
    task, scene = item["key"].rsplit("-", 1)
    t = item["tick"]
    assert str(tape["original_sha"]) == item["original"]
    assert int(tape["start"][item["call"]]) == t
    env.reset(int(scene))
    assert env.prompt == str(tape["prompt"])
    commands = np.column_stack([tape["pose"], tape["grip"]])
    for i in range(t):
        env.step(commands[i, :12], float(commands[i, 12]))
    np.testing.assert_array_equal(env.data.qpos, tape["qpos"][t])
    np.testing.assert_array_equal(env.data.qvel, tape["qvel"][t])
    start = snap(env)
    bodies = [env.model.body(k).id for k in json.loads(str(tape["info"]))["names"] if k != "board"]
    def simulate(u, check=False):
        restore(env, start)
        hand, objects = [], []
        for j, row in enumerate(u):
            o = env.step(row[:12], float(row[12]))
            hand.append(np.r_[o.ee_pose, o.grip])
            objects.append(env.data.xpos[bodies].copy())
            if check:
                np.testing.assert_array_equal(env.data.qpos, tape["qpos"][t+1+j])
                np.testing.assert_array_equal(env.data.qvel, tape["qvel"][t+1+j])
                np.testing.assert_array_equal(o.ee_pose, tape["hand"][t+1+j])
        flags = [env.arm.ik_misses-start[3], env.arm.bad_rows-start[4],
                 int(env.task.status.failed), int(env.task.status.success)]
        return np.stack(hand), np.stack(objects), flags
    base = commands[t:t+STEPS]
    simulate(base, check=True)
    if native is None:
        return None
    acts = controllers(native)
    goal, obj, target_flags = simulate(acts["raw"])
    records, motions = [], []
    for queue in (None, commands[:t]):
        rows, history = [], []
        for u in acts.values():
            hand, xyz, flags = simulate(shift(u, queue))
            error = 1000.*float(np.linalg.norm(xyz-obj, axis=-1).mean())
            rows.append([*rms_parts(hand, goal), error, *flags])
            history.append(hand[:, :3])
        records.append(rows)
        motions.append(history)
    simulate(base, check=True)
    assert np.isfinite(records).all()
    rms, ratio = choices(np.stack([acts["raw"][:, :3]*1000.]))
    return dict(results=np.asarray(records), motion=motions, target=goal[:, :3], target_flags=target_flags,
                impact=json.dumps(align(native)), rms=rms[0], ratio=ratio[0],
                cpu_h100_mm=np.linalg.norm(base[:, :3]-acts["raw"][:, :3], axis=1).mean()*1000.)


def protocol(root, plan, out, cluster=False):
    spec = sha(plan) if cluster else freeze(root, plan)
    config = dict(parent=spec, checks={p: sha(Path(__file__).with_name(p)) for p in
        ("bend_score.py", "local_branches.py", "grip_replay.py")},
        outcomes=FIELDS, comparisons=COMPARISONS, methods=ACTIONS, queues=("repeat current", "finish previous"),
        measure="Primary delay repeats the first target as in the opening study. Also simulate the two prior commands.",
        activation="Use only a delay estimate obtained on the separate prior movement. Verify every estimate.",
        aggregate="Keep both tasks together by scene. Report matched bootstrap intervals after each set is complete.",
        motion="Report nominal projection, centered projection, velocity projection and endpoints. "
               "Pool numerator and denominator for low-motion cases.")
    out.mkdir(exist_ok=True, parents=True)
    p = out/"protocol.json"
    txt = json.dumps(config, indent=1, sort_keys=True)+"\n"
    if p.exists() and p.read_text() != txt:
        raise ValueError("Study changed")
    if not p.exists():
        p.write_text(txt)
    return spec, sha(p)


def aggregate(rows, group, category, desired):
    from native_readout import uncertainty
    keep = [r for r in rows if r["group"] == group and r["category"] == category]
    if len(keep) != desired:
        return dict(completed=len(keep), planned=desired, complete=False)
    r = dict(completed=len(keep), planned=desired, complete=True)
    ids = np.array([int(k["key"].rsplit("-", 1)[1]) for k in keep])
    assert len(np.unique(ids)) == len(ids)//2
    for k in ("rms", "ratio", "motion_mm", "consistency", "cpu_h100_mm"):
        r[k] = float(np.mean([v[k] for v in keep]))
    r["alignment"] = {}
    for k in keep[0]["impact"]:
        vals = np.asarray([v["impact"][k] for v in keep])
        if vals.ndim == 1:
            r["alignment"][k] = float(vals.mean())
        else:
            x, y = vals.T
            r["alignment"][k] = dict(pooled=float(x.sum()/y.sum()), count_positive=int((x > 0).sum()))
    for i, name in enumerate(("repeat", "finish")):
        data = np.stack([v["scores"][i] for v in keep])
        tab = dict(zip(ACTIONS, data.transpose(1, 0, 2), strict=True))
        q = {k: dict(zip(FIELDS, u.mean(0).tolist(), strict=True)) for k, u in tab.items()}
        changes = {}
        for a, b in COMPARISONS:
            dx = tab[a][:, 0]-tab[b][:, 0]
            changes[a+"-to-"+b] = dict(interval=uncertainty(ids, dx), better=int(np.sum(dx > 0)),
                worse=int(np.sum(dx < 0)), by_task={task: float(dx[[row["key"].startswith(task)
                for row in keep]].mean()) for task in ("peg", "stack")})
        r[name] = dict(controls=q, contrast=changes)
    return r


def main(root, plan, data, out, check, cluster=False, verified_only=False):
    spec, digest = protocol(root, plan, out, cluster)
    settings = root/"runs/option-b-capture-v2/settings.json" if cluster else root/"settings.json"
    tapes = root/"runs/experience-tapes-v1" if cluster else root/"tapes"
    cfg = json.loads(settings.read_text())["config"]
    if cluster:
        estimates = json.loads(plan.with_name("delay-readings.json").read_text())
    samples = json.loads(plan.read_text())["samples"]
    rows = []
    for item in samples:
        key = item["key"]
        stem = key+"-"+item["category"]+".npz"
        inp, dst = data/stem, out/stem
        if not check and not inp.is_file():
            continue
        if cluster:
            memory = estimates[key]
        else:
            with np.load(root/"tempo-physical"/(key+".npz"), allow_pickle=False) as hist:
                memory = json.loads(str(hist["memory"]))
        assert memory["estimated"] == [0, 2] and memory["source"].split("-")[0] != key.split("-")[0]
        if verified_only and not dst.is_file():
            continue
        if check or not dst.is_file():
            with np.load(tapes/(key+".npz"), allow_pickle=False) as f:
                tape = {k: f[k] for k in f.files}
            native = None if check else validate(inp, item, tape, spec)
            with environment(cfg, key.rsplit("-", 1)[0]) as env:
                result = replay(env, item, tape, native)
            print("Verified", stem, flush=True)
            if check:
                continue
            with dst.with_suffix(".partial").open("wb") as f:
                np.savez_compressed(f, spec=digest, source=sha(inp), memory=json.dumps(memory, sort_keys=True), **result)
            dst.with_suffix(".partial").replace(dst)
        with np.load(dst, allow_pickle=False) as f:
            assert str(f["spec"]) == digest and str(f["source"]) == sha(inp)
            assert json.loads(str(f["memory"])) == memory
            rows.append(dict(**item, scores=f["results"].tolist(), impact=json.loads(str(f["impact"])),
                    ratio=float(f["ratio"]), rms=float(f["rms"]), cpu_h100_mm=float(f["cpu_h100_mm"])))
    if check or cluster:
        print("All frames verified", len(samples) if check else len(rows))
        return
    groups = {k: {c: aggregate(rows, k, c, n) for c in CONDITIONS} for k, n in [("pilot", 8), ("held", 16)]}
    (out/"summary.json").write_text(json.dumps(dict(cases=rows, groups=groups, spec=digest),
                                             allow_nan=False, indent=1)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "plan", "data", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--cluster", action="store_true")
    p.add_argument("--verified-only", action="store_true")
    a = p.parse_args()
    main(a.root, a.plan, a.data, a.out, a.check, a.cluster, a.verified_only)
