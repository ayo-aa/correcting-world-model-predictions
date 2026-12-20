"""Reproduce selected paired outcomes with a CPU renderer.

For each task and sign of the change, show the first such trial in data
collection order. Report all trials separately. The images illustrate the
comparison and never determine a label or a choice of correction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from calibration_rollout import FAMILIES, command, episode, filename, sha, with_options
from grip_replay import initial_state
from software_views import prepare, simulation

EXAMPLES = (
    ("recorded", 0, "stack_three_blocks", 2202, "base", 1),
    ("recorded", 1, "peg_in_hole_6mm", 2202, "reach", 1),
    ("recorded", 1, "peg_in_hole_6mm", 2206, "mixed", -1),
    ("scripted", 1, "block_in_small_bowl", 12201, "reach", 1),
    ("scripted", 5, "block_in_small_bowl", 12205, "mixed", -1),
    ("scripted", 1, "stack_small_block", 12201, "reach", 1),
)


def validate_selection(root):
    for mode, i, task, scene, family, delta in EXAMPLES:
        with np.load(root/("cal-score-"+mode)/"paired.npz", allow_pickle=False) as f:
            labels = list(f["labels"])
            hit = f["values"][:, 1:5, :, 0]
            dif = hit[:, :, labels.index("anchor_active")]-hit[:, :, labels.index("raw")]
            rows, cols = np.where((dif == delta) & (f["task"][:, None] == task))
            a, b = rows[0], cols[0]
            assert (int(f["index"][a]), int(f["scene"][a]), FAMILIES[1+b]) == (i, scene, family)


def render(root, memory, out, cfg, record):
    mode, i, task, scene, family, delta = record
    name = filename(i, task, scene)
    reference = root/"runs"/f"experience-cal-{mode}-v2"/name
    output = out/name
    if output.exists():
        raise FileExistsError(output)
    index = FAMILIES.index(family)
    methods = ("raw", "anchor_active", "oracle")
    chosen = [memory["methods"].index(method) for method in methods]
    params = memory["beta"][i, index, chosen]
    with np.load(reference, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["methods"], memory["methods"])
        assert bool(f["verified"]) and tuple(f["families"]) == FAMILIES
        scores = f["values"][index, chosen]
        digest = str(f["raw_sha"])
    assert scores[1, 0]-scores[0, 0] == delta
    with simulation(cfg, task) as sim:
        cameras = sim.cameras
        sim.cameras = None
        try:
            start, raw, _, _, _ = episode(sim, mode, task, scene, root/"runs"/"experience-tapes-v1", cfg)
            assert hashlib.sha256(raw.tobytes()).hexdigest() == digest
            ticks = sorted(set(np.linspace(0, len(raw), 8).astype(int).tolist()+
                               [int(x) for x in scores[:, 1] if x > 0]))
            images, state, hand, summary = [], [], [], []
            for label, b, known in zip(methods, params, scores, strict=True):
                poses, _ = command(raw[:, :12], params[-1], False, b, label == "oracle")
                sim.reset(scene)
                np.testing.assert_array_equal(initial_state(sim), start)
                frames, pos, ee = [], [], []
                for t in range(len(raw)+1):
                    if t:
                        sim.step(poses[t-1], float(raw[t-1, 12]))
                    if t in ticks:
                        views = cameras.render(sim.data, overview=False)
                        frames.append(np.stack((views["exterior"], views["wrist"])))
                    pos.append(sim.data.qpos.copy())
                    ee.append(sim.arm.ee_pose().copy())
                r = sim.summary()
                np.testing.assert_array_equal(known[:6], [int(r["success"]), r["success_tick"] or -1,
                     int(r["object_off_table"]), r["ik_misses"], r["bad_rows"], r["ticks"]])
                images.append(frames)
                state.append(pos)
                hand.append(ee)
                summary.append(r)
            assert np.array_equal(images[0][0], images[1][0])
            for k, row in enumerate(hand):
                err = np.asarray(row[1:], "f4")[:, :3].astype(float)-np.asarray(hand[-1][1:], "f4")[:, :3]
                np.testing.assert_allclose(1000.*np.linalg.norm(err, axis=1).mean(), scores[k, 8], atol=1.e-9)
            with output.with_suffix(".partial").open("xb") as f:
                np.savez_compressed(f, mode=mode, index=i, task=task, scene=scene, family=family, delta=delta,
                     ticks=ticks, labels=methods, score=scores, parameters=params, images=images, state=state,
                     hand=hand, source=sha(reference), code=sha(__file__), renderer=cameras.renderer,
                     summary=json.dumps(summary, default=lambda a: a.item(), allow_nan=False))
            output.with_suffix(".partial").replace(output)
            print("Verified", name, ticks, scores[:, 0], output.stat().st_size, flush=True)
        finally:
            sim.cameras = cameras


def main(root, folder, out):
    if os.environ.get("SLURM_JOB_GPUS") or shutil.disk_usage(root).free < 8*1024**3:
        raise ValueError("CPU qualification and storage required")
    out.mkdir(exist_ok=True, parents=True)
    cfg = json.loads((root/"runs"/"option-b-capture-v2"/"settings.json").read_text())["config"]
    memory = with_options(folder, folder/"alternatives.npz")
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        prepare(Path(directory))
        for row in EXAMPLES:
            render(root, memory, out, cfg, row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("calibration", type=Path, nargs="?")
    p.add_argument("out", type=Path, nargs="?")
    a = p.parse_args()
    if a.calibration is None:
        validate_selection(a.root)
    else:
        main(a.root, a.calibration, a.out)
