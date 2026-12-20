"""Select contrasting mid-episode commands without observing their consequences."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from native_tempo import PILOTS, HELD

CONDITIONS = ("variable", "consistent")
CELLS = ("reference", "unchanged", "first_plus", "first_minus", "sham_plus", "sham_minus",
         "final_plus", "final_minus", "final_sham_plus", "final_sham_minus", "repeat")
STEPS = 24


def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def choices(paths):
    if paths.ndim != 3 or paths.shape[1:] != (STEPS, 3):
        raise ValueError("Expected 24-step proposals")
    t = np.arange(STEPS)
    delta = paths[:, np.minimum(STEPS-1, t+2)]-paths[:, np.maximum(0, t-2)]
    rms = np.sqrt(np.sum(delta**2, axis=-1).mean(1))
    ratio = np.linalg.norm(delta.mean(1), axis=-1)/np.maximum(rms, 1.e-10)
    return rms, ratio


def select(paths):
    rms, ratio = choices(paths)
    a, b = np.nonzero((rms[:, None] >= 7.) & (rms[None, :] >= 7.) & ~np.eye(len(rms), dtype=bool))
    if not len(a):
        raise ValueError("Fewer than two moving sequences")
    score = ratio[b]-ratio[a]-.30*np.abs(np.log(rms[b]/rms[a]))
    best = score.argmax()
    return [int(a[best]), int(b[best])], rms, ratio


def plan(root):
    samples = []
    for key in PILOTS + HELD:
        with np.load(root/"tapes"/(key+".npz"), allow_pickle=False) as f:
            starts = f["start"]
            valid = np.flatnonzero((f["length"] == STEPS) & (starts > 0))
            path = f["pose"][starts[valid, None]+np.arange(STEPS), :3]*1000.
            idx, rms, ratio = select(path)
            for label, j in zip(CONDITIONS, idx, strict=True):
                k = int(valid[j])
                samples.append(dict(key=key, category=label, call=k, tick=int(starts[k]),
                                    seed=int(f["seed"][k]), original=str(f["original_sha"]),
                                    group="pilot" if key in PILOTS else "held",
                                    motion_mm=float(rms[j]), consistency=float(ratio[j])))
    return dict(samples=samples, cells=CELLS, files={k: sha(Path(__file__).with_name(k)) for k in
                ("bend_plan.py", "bend_native.py", "native_tempo.py", "cpu_praxis.py")},
                selection="Pair mid-episode proposals that differ in the ratio of net directional movement "
                          "to typical movement, with a penalty for differing motion scale.",
                primary="Two-step actuator delay at a new decision. Mean 3D hand error across 24 ticks "
                        "for the variable-direction stratum, relative to unshifted CPU commands.",
                intervention="Change the last six noisy video bins at the second step using a derivative of "
                             "the first denoised estimate. Compare to raw, sham and direct action retiming.",
                other="Repeat for steady movement. Measure the achieved change after subtracting its average "
                      "displacement. Compare with final-forecast edit and direct delay compensation.",
                uncertainty="Resample eight scene IDs with both tasks together. Report both tasks and all cases.",
                scope="Use archived H100 proposals for sampling and the preceding 21 frames for context. "
                      "Neither H100 action targets nor future observations go into the CPU model. "
                      "Score every selected case even when the CPU proposal has different geometry.")


def freeze(root, path):
    txt = json.dumps(plan(root), allow_nan=False, sort_keys=True, indent=1)+"\n"
    if path.exists() and path.read_text() != txt:
        raise ValueError("Changed case selection")
    if not path.exists():
        path.write_text(txt)
    return sha(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("plan", type=Path)
    a = p.parse_args()
    print(freeze(a.root, a.plan))
