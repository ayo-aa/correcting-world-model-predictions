"""Replay individual components of the command change after editing imagined timing.

These are exploratory physical interventions on the output of the frozen CPU
policy. The controller can construct every command using only that proposal,
the response to a video edit, and the previously estimated two-step delay.
The reference trajectories stay hidden until scoring.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import numpy as np

from grip_replay import initial_state
from native_readout import uncertainty
from native_tempo import HELD, PILOTS, STEPS, CELLS
from tempo_memory import delay, digest, alternatives
from tempo_transfer import simulate, rms_parts, ACTIONS

EDITS = ("first_plus", "final_plus", "sham_plus", "final_sham_plus")
MODES = ("mean", "trend", "endpoints", "phase")
FIELDS = ("path", "middle", "endpoint", "peak", "orientation", "grip")
BASES = ("reference", "advance", "full")
VARIANTS = ("native", "position", "other") + tuple(k+s for k in MODES for s in ("", "_rest"))
CONSTANT = np.linspace(-1., 1., STEPS)


def partition(delta, goal, mode):
    if delta.shape != (STEPS, 3) or goal.shape != delta.shape:
        raise ValueError("Expected one complete XYZ proposal")
    if mode == "mean":
        a = np.broadcast_to(delta.mean(0), delta.shape)
    elif mode == "trend":
        slope = np.sum(delta*CONSTANT[:, None], axis=0)/np.sum(CONSTANT**2)
        a = delta.mean(0)+CONSTANT[:, None]*slope
    elif mode == "endpoints":
        a = np.linspace(delta[0], delta[-1], STEPS)
    elif mode == "phase":
        energy = np.sum(goal**2)
        if energy < 1.e-12:
            raise ValueError("No timing variation")
        a = goal*(np.sum(delta*goal)/energy)
    else:
        raise KeyError(mode)
    return a.copy(), delta-a


def construct(proposals):
    base = np.asarray(proposals["reference"], dtype=float)
    ideal = proposals["advance"][:, :3].astype(float)-base[:, :3]
    choices = {k: proposals[k].astype(float) for k in BASES}
    for key in EDITS:
        delta = proposals[key].astype(float)-base
        def add(name, xyz, nonpos=False):
            u = base.copy()
            u[:, :3] += xyz
            if nonpos:
                u[:, 3:] = proposals[key][:, 3:]
            choices[key+"-"+name] = u
        add("native", delta[:, :3], True)
        add("position", delta[:, :3])
        add("other", 0., True)
        for mode in MODES:
            x, r = partition(delta[:, :3], ideal, mode)
            add(mode, x)
            add(mode+"_rest", r)
            np.testing.assert_allclose(x+r, delta[:, :3], atol=1.e-12, rtol=0.)
        np.testing.assert_array_equal(choices[key+"-native"], proposals[key])
        np.testing.assert_array_equal(choices[key+"-endpoints_rest"][[0, -1]], base[[0, -1]])
    if len(choices) != len(BASES)+len(EDITS)*len(VARIANTS):
        raise ValueError("Variant mismatch")
    return choices


def protocol(root, out):
    code = ["tempo_components.py", "tempo_memory.py", "tempo_transfer.py", "native_readout.py"]
    plan = dict(inputs=digest(root/"tempo-physical"/"protocol.json"), pilot=PILOTS, evaluation=HELD,
                code={k: digest(Path(__file__).with_name(k)) for k in code}, controls=BASES,
                edits=EDITS, modes=MODES, outcomes=FIELDS,
                aim="Determine how much improvement comes from the time-independent position change.",
                compare="Apply only the mean displacement or only its centered residual on each axis. "
                        "Hold the grip and rotation fixed for all positional comparisons.",
                summary="Average the two marginal contributions with the other term present and absent. "
                        "Resample by paired scene identifier keeping both tasks together.",
                caution="Exploratory replay after observing the full timing intervention, with no new task success claim.")
    out.mkdir(parents=True, exist_ok=True)
    path = out/"protocol.json"
    s = json.dumps(plan, sort_keys=True, indent=2)+"\n"
    if not path.exists():
        path.write_text(s)
    elif path.read_text() != s:
        raise ValueError("Study changed")
    return digest(path)


def run(root, folder, cfg, case, spec):
    from praxis_sim.env import SimEnv
    from praxis_sim.config import SimConfig, from_dict
    source = root/"native-tempo"/(case+".npz")
    saved = root/"tempo-physical"/(case+".npz")
    dst = folder/(case+".npz")
    if dst.exists():
        with np.load(dst, allow_pickle=False) as f:
            assert str(f["parent"]) == digest(saved) and str(f["spec"]) == spec
            return f["labels"], f["scores"]
    task, seed = case.rsplit("-", 1)
    with np.load(source, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["cells"], CELLS)
        assert str(f["task"]) == task
        u = construct(alternatives(f["commands"]))
    config = from_dict(SimConfig, cfg)
    config.task.name = task
    config.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    s = config.env_config()
    s.render = False
    with np.load(saved, allow_pickle=False) as f:
        assert str(f["source_sha"]) == digest(source)
        np.testing.assert_array_equal(f["actions"], ACTIONS)
        guess = json.loads(str(f["memory"]))["estimated"][1]
        assert guess == 2
        target = f["motion"][0, 0]
        original = f["motion"][1]
    with SimEnv(s) as env:
        env.reset(int(seed))
        state = initial_state(env)
        sims = [simulate(env, int(seed), state, delay(cmd, guess)) for cmd in u.values()]
    motion, flags = map(np.stack, zip(*sims, strict=True))
    assert not np.any(flags[:, :3])
    labels = list(u)
    for k in BASES+EDITS:
        label = k if k in BASES else k+"-native"
        np.testing.assert_array_equal(motion[labels.index(label)], original[ACTIONS.index(k)])
    scores = np.array([rms_parts(v, target) for v in motion])
    assert np.isfinite(scores).all()
    with dst.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(f, parent=digest(saved), spec=spec, labels=labels, scores=scores,
                            response=motion[:, :, :3], flags=flags, desired=target[:, :3])
    dst.with_suffix(".partial").replace(dst)
    return np.array(labels), scores


def analyze(cases, rows):
    labels, scores = zip(*(rows[k] for k in cases), strict=True)
    assert all(np.array_equal(labels[0], l) for l in labels)
    s = np.stack(scores)
    data = dict(zip(labels[0], s.transpose(1, 0, 2), strict=True))
    ids = np.array([int(k.rsplit("-", 1)[-1]) for k in cases])
    def report(x):
        return dict(interval=uncertainty(ids, x), better=int((x>0).sum()), worse=int((x<0).sum()))
    effects = {}
    raw = data["reference"][:, 0]
    for key in EDITS:
        q = {k: data[key+"-"+k][:, 0] for k in VARIANTS}
        res = dict(native=report(raw-q["native"]), position=report(raw-q["position"]),
                   other=report(raw-q["other"]), splits={})
        for k in MODES:
            a, b = q[k], q[k+"_rest"]
            x = .5*(raw-a+b-q["position"])
            y = .5*(raw-b+a-q["position"])
            np.testing.assert_allclose(x+y, raw-q["position"], rtol=0., atol=1.e-9)
            res["splits"][k] = dict(first=report(x), second=report(y),
                alone=report(raw-a), rest=report(raw-b), extra=report(a-q["position"]))
        effects[key] = res
    return dict(n=len(cases), fields=FIELDS, means={k: d.mean(0).tolist() for k, d in data.items()},
                attribution=effects)


def main(root, out):
    spec = protocol(root, out)
    cfg = json.loads((root/"settings.json").read_text())["config"]
    rows = {}
    for key in PILOTS+HELD:
        rows[key] = run(root, out, cfg, key, spec)
        print("Verified", key, flush=True)
    result = dict(spec=spec, held=analyze(HELD, rows), pilot=analyze(PILOTS, rows))
    (out/"summary.json").write_text(json.dumps(result, allow_nan=False, indent=1)+"\n")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("root", type=Path)
    a.add_argument("out", type=Path)
    args = a.parse_args()
    main(args.root, args.out)
