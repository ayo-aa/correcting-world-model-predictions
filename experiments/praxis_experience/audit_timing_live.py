"""CPU replay of every delivered command and the one-window timing estimate."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np

import timing_live as live


def replay(sim, meta, data):
    obs = sim.reset(meta["scene"])
    assert live.initial_hash(sim) == meta["initial"] and sim.prompt == meta["prompt"]
    assert sim.max_ticks == meta["deadline"]
    names = live.names_for(sim)
    bodies = [sim.model.body(name).id for name in names]
    geometry = {sim.model.geom(name).id: i for i, name in enumerate(names)}
    pads = {int(g): (1 if "left" in name else 2) for g, name in sim.task._pad_ids.items()}
    fingers = sorted(pads)
    base = sim.model.geom_friction[fingers, 0].copy()
    count = 0
    try:
        for tick in range(len(data["physical"])+1):
            np.testing.assert_array_equal(sim.data.qpos, data["qpos"][tick])
            np.testing.assert_array_equal(sim.data.qvel, data["qvel"][tick])
            hand, position = live.sensors(sim, obs, bodies)
            np.testing.assert_array_equal(hand, data["hand"][tick])
            np.testing.assert_array_equal(position, data["position"][tick])
            assert bool(sim.task.condition(sim.data, obs.grip)) == bool(data["conditions"][tick])
            contact, checked = live.contacts(sim, pads, geometry)
            np.testing.assert_array_equal(contact, data["touch"][tick])
            if tick:
                count += checked
            if tick == meta["shift"]:
                sim.model.geom_friction[fingers, 0] = base*meta["mu"]
            if tick < len(data["physical"]):
                u = data["physical"][tick]
                obs = sim.step(u[:12], float(u[12]))
        assert sim.summary() == meta["summary"] and count == meta["contact_checks"]
    finally:
        sim.model.geom_friction[fingers, 0] = base


def verify_scene(args):
    cfg, source, panel, row, entry, folder, protocol = args
    parent, original, trigger = live.setup(source, panel, entry)
    assert (row["task"], row["scene"], row["role"], row["source"], row["tick"]) == (
        parent["task"], parent["scene"], parent["role"], entry["file"], trigger)
    if trigger is None:
        assert not row["paths"]
        return row
    from praxis_sim.config import SimConfig, from_dict
    from praxis_sim.env import SimEnv
    configuration = from_dict(SimConfig, cfg)
    configuration.task.name = parent["task"]
    configuration.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    spec = configuration.env_config()
    spec.render = False
    cells = json.loads(protocol)["cells"]
    with SimEnv(spec) as sim:
        for item, (condition, delay, mu, offset) in zip(row["paths"], cells, strict=True):
            assert item["file"] == live.filename(parent["scene"], condition, offset)
            file = folder/item["file"]
            assert live.sha(file) == item["sha"]
            with np.load(file, allow_pickle=False) as z:
                meta = json.loads(str(z["metadata"]))
                data = {k: z[k] for k in z.files if k != "metadata"}
            assert meta["protocol"] == protocol
            result = live.check(meta, data, parent, original, trigger, delay, mu, offset)
            assert dict(result, condition=condition, file=file.name, sha=item["sha"]) == item
            replay(sim, meta, data)
    return row


def run(root, source, panel, case, output, workers=4):
    assert not os.environ.get("SLURM_JOB_GPUS")
    assert 1 <= workers <= int(os.environ.get("SLURM_CPUS_PER_TASK", workers))
    raw = json.loads((case/"complete.json").read_text())
    p = json.loads(raw["protocol"])
    assigned, protocol = live.allocation(source, panel, p["roles"], p["conditions"], p["offsets"],
        p["part"], p["total"], p["scenes"], p["tasks"], p["limit"])
    assert protocol == p
    assert json.loads((case/"plan.json").read_text()) == dict(protocol=protocol, assigned=assigned)
    assert len(raw["rows"]) == len(assigned)
    settings = root/"runs/option-b-capture-v2/settings.json"
    assert live.sha(settings) == live.SETTINGS_SHA
    cfg = json.loads(settings.read_text())["config"]
    jobs = [(cfg, source, panel, row, entry, case, raw["protocol"])
            for row, entry in zip(raw["rows"], assigned, strict=True)]
    if workers == 1:
        checked = [verify_scene(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            checked = list(pool.map(verify_scene, jobs))
    assert checked == raw["rows"]
    output.mkdir(parents=True, exist_ok=False)
    result = dict(protocol=p, rows=checked, source=live.sha(case/"complete.json"),
                  program=live.sha(Path(__file__)), job=os.environ.get("SLURM_JOB_ID"))
    live.write_json(output/"complete.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "case", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.source = args.source or args.root/"runs/contact-scenes-v1"
    args.panel = args.panel or args.root/"runs/contact-test-v1"
    run(**vars(args))
