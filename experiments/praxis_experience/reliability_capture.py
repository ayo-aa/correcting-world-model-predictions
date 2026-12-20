"""Extract video forecast errors from the audited H100 calls.

Compare each decoded forecast frame with the image before executing the
corresponding command. Keep post-command scores as a second timing check.
Save two cameras separately and verify the executed commands and physical
positions against the original exact replay. CPU only.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np

TIMES = (3, 9, 15)
PIXELS = (224, 832, 3)
JOBS = ("14322742", "14325324", "14368088")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tiles(x):
    if x.shape[-3:] != PIXELS or x.dtype != np.uint8:
        raise ValueError("Expected two tiled 224 by 416 RGB images")
    return x.reshape(*x.shape[:-3], 224, 2, 416, 3)


def discrepancy(a, b):
    """Mean squared pixel intensity error in units of 0 to 255, per view."""
    if a.shape != b.shape:
        raise ValueError("Pair the same cameras and time indices")
    delta = tiles(a).astype(np.int32)-tiles(b).astype(np.int32)
    return (delta*delta).mean(axis=(-4, -2, -1))


def pool(x):
    tiles(x)
    return np.rint(x.reshape(*x.shape[:-3], 14, 16, 52, 16, 3).mean((-4, -2))).astype("u1")


def metrics(now, guess, before, after):
    if now.shape != PIXELS or guess.shape != (len(TIMES),)+PIXELS:
        raise ValueError("Missing an initial or forecast view")
    initial = np.broadcast_to(now, guess.shape)
    return dict(now=pool(now), guess=pool(guess), before=pool(before),
                loss=discrepancy(guess, before), post=discrepancy(guess, after),
                persistence=discrepancy(initial, before), movement=discrepancy(guess, initial))


def read(f, tape, k):
    start, length = int(tape["start"][k]), int(tape["length"][k])
    a = slice(start, start+length)
    b = slice(start, start+length+1)
    steps = np.arange(length+1)+start
    for key, actual in (("observed_tick", steps), ("pre_step_tick", steps[:-1]),
                        ("post_step_tick", steps[1:]), ("seed", tape["seed"][k]),
                        ("observed_pose", tape["hand"][b]), ("observed_grip", tape["finger"][b]),
                        ("object_xyz", tape["object_xyz"][b])):
        np.testing.assert_array_equal(f[key], actual)
    for src, dst in (("proposed_pose", "pose"), ("proposed_grip", "grip")):
        np.testing.assert_array_equal(f[src][:length], tape[dst][a])
    pred, frames = f["predicted_canvas"], f["observed_canvas"]
    if pred.shape != (length,)+PIXELS or frames.shape != (length+1,)+PIXELS:
        raise ValueError("Unexpected camera recording shape")
    ids = np.asarray(TIMES)
    row = metrics(frames[0], pred[ids], frames[ids], frames[ids+1])
    row.update(call=k, tick=start, length=length, seed=int(f["seed"]))
    return row


def one(args):
    src, reference, out = args
    dest = out/reference.name
    digest, code = sha(reference), sha(__file__)
    if dest.exists():
        with np.load(dest, allow_pickle=False) as prior:
            if str(prior["source"]) != digest or str(prior["code"]) != code:
                raise ValueError("An earlier extraction differs")
            return reference.name, len(prior["call"]), "cached"
    with np.load(reference, allow_pickle=False) as f:
        tape = dict(f)
    meta = json.loads(str(tape["info"]))
    if (not meta["passed"] or meta["maximum_error"] != 0. or str(meta["job"]) not in JOBS
            or str(tape["original_sha"]) != meta["digest"] or reference.stem != meta["name"]):
        raise ValueError("Expected an audited H100 recording")
    source = src/reference.stem
    summary = json.loads((source/"summary.json").read_text())
    for k, v in (("task", meta["task"]), ("scene_seed", meta["scene"]), ("calls", meta["calls"]),
                 ("job_id", meta["job"]), ("success_tick", meta["first_success"])):
        np.testing.assert_array_equal(summary[k], v)
    if shutil.disk_usage(out).free < 3*1024**3:
        raise OSError("Insufficient space for the recording")
    rows = []
    for k in np.flatnonzero(tape["length"] >= 19):
        file = source/f"call_{k:03d}.npz"
        with np.load(file, allow_pickle=False) as f:
            row = read(f, tape, int(k))
        rows.append(row)
    if len(rows) != meta["eligible"] or len(rows) < 3:
        raise ValueError("Incomplete H100 recording")
    result = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    tmp = dest.with_suffix("."+os.environ["SLURM_JOB_ID"]+".partial")
    with tmp.open("xb") as f:
        np.savez_compressed(f, info=tape["info"], code=code, source=digest, times=TIMES,
                            job=os.environ["SLURM_JOB_ID"], **result)
    if dest.exists():
        raise FileExistsError(dest)
    tmp.replace(dest)
    return dest.name, len(rows), "verified"


def main(root, out, workers):
    if os.getenv("SLURM_JOB_GPUS") or int(os.environ["SLURM_CPUS_PER_TASK"]) < workers:
        raise RuntimeError("Require a CPU assignment with enough workers")
    src = root/"runs/option-b-capture-v2"
    tapes = sorted((root/"runs/experience-tapes-v1").glob("*.npz"))
    if len(tapes) != 88:
        raise ValueError("Expected the 88 audited recordings")
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for j, (name, n, state) in enumerate(pool.map(one, [(src, f, out) for f in tapes])):
            print(j+1, name, n, state, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    main(args.root, args.out, args.workers)
