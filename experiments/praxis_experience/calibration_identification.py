"""Measure how much information an endpoint-only calibration discards.

The fixed probe pair gives four numbers for six calibration coefficients.
Construct opposite mixed perturbations that are identical at both requested
endpoints. Compare their measured hand trajectories in the simulator. Also
check rank and identification for the independently sampled settings.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import numpy as np

from calibration_map import FAMILIES, features, residual
from calibration_probes import initial_state, simulate
from loop_plan import MEMORY_SHA, sha

PAIR = (7, 8)
OTHER = 9


def ambiguity(poses):
    x = features(poses[list(PAIR), -1, :12]).reshape(-1, 6)
    # Project the first coefficient direction into the null space. Its sign
    # and magnitude specify one deterministic, physically admissible example.
    _, singular, vectors = np.linalg.svd(x, full_matrices=True)
    assert len(singular) == 4 and singular[-1] > .1
    kernel = vectors[4:]
    b = np.einsum("ij,i->j", kernel, kernel[:, 0])
    b *= 12./np.linalg.norm(b)
    np.testing.assert_allclose(np.einsum("ij,j->i", x, b), 0., atol=1.e-12)
    norms = np.linalg.norm(b.reshape(3, 2), axis=1)
    assert np.all(norms > (3., 4., 6.)) and np.all(norms < (8., 10., 15.))
    return np.stack([b, -b]), singular


def simulator(root, out):
    from praxis_sim.config import SimConfig, from_dict
    from praxis_sim.env import SimEnv
    name = root/"cal-test/probe-11900.npz"
    with np.load(name, allow_pickle=False) as f:
        moves = f["motion"]
        task, scene = str(f["task"]), int(f["scene"])
    b, singular = ambiguity(moves)
    params = json.loads((root/"settings.json").read_text())["config"]
    cfg = from_dict(SimConfig, params)
    cfg.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    cfg.task.name = task
    spec = cfg.env_config()
    spec.render = False
    ids = [*PAIR, OTHER]
    motion = moves[ids]
    with SimEnv(spec) as env:
        env.reset(scene)
        start = initial_state(env)
        def run(v, u):
            path, flags = simulate(env, scene, u, v, False, start)
            assert not flags.any()
            return path
        traces = np.array([[run(v, u) for u in motion] for v in b])
        np.testing.assert_array_equal(traces[0, 0], run(b[0], motion[0]))
    target = np.stack([residual(motion[:, :, :12], v) for v in b])
    ideal = np.linalg.norm(target[0]-target[1], axis=-1)
    difference = 1000.*np.linalg.norm(traces[0, :, :, :2]-traces[1, :, :, :2], axis=-1)
    np.testing.assert_allclose(ideal[:2, -1], 0., atol=1.e-10)
    np.savez_compressed(out/"example.npz", ids=ids, coefficients=b, motion=motion, traces=traces,
                        difference=difference, interface=ideal, singular=singular, archive=sha(name))
    return dict(ids=ids, beta=b.tolist(), samples=len(motion[0]), singular=singular.tolist(),
                interface_end_mm=ideal[:, -1].tolist(), measured_end_mm=difference[:, -1].tolist(),
                peak_mm=difference.max(1).tolist(), peak_tick=(difference.argmax(1)+1).tolist(),
                measured_18_mm=difference[:, 17].tolist())


def matrix_report(root):
    path = root/"cal-plan/memory-11.npz"
    if sha(path) != MEMORY_SHA:
        raise ValueError("Changed calibration setup")
    with np.load(path, allow_pickle=False) as data:
        methods = list(data["methods"])
        selection = data["probes"]
        posterior = data["posterior"]
        settings = data["settings"]
        np.testing.assert_array_equal(data["families"], FAMILIES)
    pair = methods.index("pair_fixed")
    at = methods.index("anchor_active")
    np.testing.assert_array_equal(selection[:, :, pair], np.tile([7, 8, -1], (32, 6, 1)))
    np.testing.assert_array_equal(selection[:, :, pair], selection[:, :, methods.index("pair_linear")])
    active = selection[:, 1:5, at, 1]
    ranks = {}
    labels = ("single", "pair_fixed", "anchor_active", "three_fixed", "three_active")
    for label in labels:
        matrices = []
        for i, s in enumerate(settings):
            with np.load(root/"cal-test"/f"probe-{s}.npz", allow_pickle=False) as f:
                poses = features(f["motion"][:, :, :12])
            for j in range(1, 5):
                ids = selection[i, j, methods.index(label)]
                matrices.append(poses[ids[ids >= 0]])
        arr = np.stack(matrices)
        result = {}
        for key, x in (("endpoints", arr[:, :, -1]), ("whole", arr)):
            a = x.reshape(len(arr), -1, 6)
            sv = np.linalg.svd(a, compute_uv=False)
            rank = np.sum(sv > 1.e-8, axis=1)
            result[key] = dict(rank=[int(rank.min()), int(rank.max())],
                               rank6=int((rank == 6).sum()), n=len(arr),
                               median_smallest_value=float(np.median(sv[:, -1])))
        ranks[label] = result
    prob = posterior[:, :, pair]
    summary = {k: dict(average=prob[:, j].mean(0).tolist(),
                        counts=np.bincount(prob[:, j].argmax(1), minlength=5).tolist()) for j, k in enumerate(FAMILIES)}
    return dict(ranks=ranks, posterior=summary, response_dependent=int(np.sum(np.ptp(active, axis=1)>0)))


def main(root, out):
    out.mkdir(exist_ok=False)
    report = dict(code=sha(__file__), example=simulator(root, out), sample=matrix_report(root))
    (out/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(report["example"])
    print(report["sample"]["ranks"])


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("root", type=Path)
    a.add_argument("out", type=Path)
    args = a.parse_args()
    main(args.root, args.out)
