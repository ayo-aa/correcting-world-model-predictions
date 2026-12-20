"""Estimate arm calibration from a whole movement with the same measurements at rest.

Fit a linear model of hand response on ordinary H100 commands. Differentiate
its predicted path with respect to the six calibration coefficients. Update
the same calibration belief sequentially from the two observed coordinates
at each tick. All methods share the endpoint sensor errors of the original
test and have access only to observations of their own previous movements.
The stored second experiment choices stay fixed for this comparison.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from calibration_belief import update, prior
from calibration_map import FAMILIES, transmit
from calibration_probes import GRADE
from calibration_forecast import capture
from loop_plan import sha, MEMORY_SHA
from native_readout import uncertainty
from tempo_memory import fit, regressors, TRAIN

DESIGN = {
    "early": ("single", (1, 35)),
    "sparse": ("single", (2, 5, 11, 17)),
    "moving": ("single", tuple(range(18))),
    "full": ("single", tuple(range(36))),
    "repeat_full": ("repeat", tuple(range(36))),
    "anchor_full": ("anchor_fixed", tuple(range(36))),
    "active_full": ("anchor_active", tuple(range(36))),
    "one_test": ("pair_fixed", tuple(range(36))),
    "pair_full": ("pair_fixed", tuple(range(36))),
    "pair_sparse": ("pair_fixed", (1, 35)),
    "three_full": ("three_fixed", tuple(range(36))),
}
CONTRASTS = (("single", "early"), ("single", "moving"), ("single", "full"),
             ("anchor_active", "full"), ("anchor_fixed", "full"), ("pair_fixed", "full"),
             ("full", "repeat_full"), ("full", "anchor_full"), ("full", "active_full"),
             ("anchor_full", "active_full"), ("one_test", "pair_full"), ("pair_fixed", "pair_full"),
             ("active_full", "pair_full"), ("pair_full", "three_full"))


def nominal(model, initial, u):
    return 1000.*u[:, :2]+np.einsum("ij,jk->ik", regressors(initial, u), model[:, :2])


def response(model, initial, u):
    """Exact response under the fitted linear filter, in millimeters."""
    base = nominal(model, initial, u)
    grad = np.stack([nominal(model, initial, transmit(u, unit))-base for unit in np.eye(6)], axis=-1)
    assert grad.shape == (len(u), 2, 6)
    return base, grad


def noise(seed, terminal):
    g = np.random.default_rng([605230, int(seed)])
    e = g.normal(0., GRADE, size=(3, 36, 2))
    e[:, -1] = terminal
    return e


def stream(model, initial, moves, observed, eps, selection, old_names, sigma=GRADE):
    actions = {}
    for j, u in enumerate(moves):
        actions[j] = response(model, initial, u[:, :12])
    result = np.empty((len(FAMILIES), len(DESIGN), 6))
    for f in range(len(FAMILIES)):
        for row, (label, (source, ticks)) in enumerate(DESIGN.items()):
            ids = selection[f, old_names.index(source)]
            if label == "one_test":
                ids = ids[:1]
            belief = prior()
            for t, idx in enumerate(ids):
                if idx < 0:
                    break
                base, grad = actions[int(idx)]
                y = 1000.*observed[f, idx, :, :2].astype(float)-base+eps[t]
                for tick in ticks:
                    belief = update(belief, grad[tick], y[tick], sigma)
            result[f, row] = belief.estimate()
    if not np.isfinite(result).all():
        raise ValueError("Invalid estimate")
    return result


def create(root, sigma=GRADE):
    path = root/"cal-plan"/"memory-11.npz"
    if sha(path) != MEMORY_SHA:
        raise ValueError("Changed calibration design")
    with np.load(path, allow_pickle=False) as m:
        data = {k: m[k] for k in ("settings", "targets", "probes", "beta", "sources")}
        labels = list(map(str, m["methods"]))
        np.testing.assert_array_equal(m["families"], FAMILIES)
    model = fit(root)
    result = []
    for i, seed in enumerate(data["settings"]):
        p = root/"cal-test"/f"probe-{seed}.npz"
        assert sha(p) == data["sources"][i]
        with np.load(p, allow_pickle=False) as f:
            key = str(f["task"])+"-"+str(int(f["scene"]))
            assert key not in TRAIN
            with np.load(root/"tapes"/(key+".npz"), allow_pickle=False) as t:
                start = t["hand"][0, :3].astype(float)
                assert str(t["original_sha"]) == str(f["source"])
            result.append(stream(model, start, f["motion"], f["hand"], noise(seed, f["noise"]),
                                 data["probes"][i], labels, sigma))
    data["beta"] = np.concatenate([data["beta"], np.stack(result)], axis=2)
    data["methods"] = tuple(labels)+tuple(DESIGN)
    return data, model


def evaluate(root, out, sigma):
    memory, model = create(root, sigma)
    z, ids, tasks, scenes = capture(root, memory)
    labels = list(memory["methods"])
    table = {}
    for fam, columns in (("usual", [1, 2, 3, 4]), *((key, [j]) for j, key in enumerate(FAMILIES))):
        values = np.stack([z[ids == i][:, columns].mean((0, 1)) for i in range(32)])
        stats = {}
        for k, col in (("position", 0), ("effect24", 3), ("after_inverse", 5)):
            avg = dict(zip(labels, values[:, :, col].mean(0).tolist(), strict=True))
            diff = {a+"-to-"+b: uncertainty(np.arange(32), values[:, labels.index(a), col]-values[:, labels.index(b), col])
                    for a, b in CONTRASTS}
            stats[k] = dict(mean=avg, gains=diff)
        table[fam] = stats
    out.mkdir(exist_ok=False)
    report = dict(code=sha(__file__), model=sha(Path(__file__).with_name("tempo_memory.py")),
                  design=DESIGN, sigma=sigma, measurement=GRADE, train=TRAIN, table=table)
    (out/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    np.savez_compressed(out/"trials.npz", values=z, index=ids, task=tasks, scene=scenes, model=model,
                        methods=labels, settings=memory["settings"], beta=memory["beta"])
    print("Mean position", table["usual"]["position"]["mean"])
    print("Mean effect", table["usual"]["effect24"]["mean"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--sigma", type=float, default=GRADE)
    args = cli.parse_args()
    evaluate(args.root, args.out, args.sigma)
