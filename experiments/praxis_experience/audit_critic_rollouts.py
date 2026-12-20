"""Reproduce critic rollout states, contacts and labels with CPU simulation."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np

from audit_contact_replan import replay
from critic_rollouts import CELLS, SETTINGS_SHA, check, group_inputs, select_rows, setup, sha, write_json


def verify_scene(args):
    cfg, source, panel, result, allocation, folder, protocol = args
    parent, original, trigger = setup(source, panel, allocation)
    assert (result["scene"], result["task"], result["role"], result["source"], result["tick"]) == (
        parent["scene"], parent["task"], parent["role"], allocation["file"], trigger)
    if trigger is None:
        assert result["paths"] == []
        return result
    from praxis_sim.config import SimConfig, from_dict
    from praxis_sim.env import SimEnv
    config = from_dict(SimConfig, cfg)
    config.task.name = parent["task"]
    config.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    spec = config.env_config()
    spec.render = False
    with SimEnv(spec) as env:
        for item, (level, action) in zip(result["paths"], CELLS, strict=True):
            file = folder/item["file"]
            assert Path(item["file"]).name == item["file"] and sha(file) == item["sha"]
            with np.load(file, allow_pickle=False) as z:
                meta = json.loads(str(z["metadata"]))
                data = {k: z[k] for k in z.files if k != "metadata"}
            assert meta["protocol"] == protocol
            actual = check(meta, data, parent, original, trigger, level, action)
            assert dict(actual, file=file.name, sha=item["sha"]) == item
            replay(env, meta, data, panel/allocation["file"])
    return result


def run(root, source, panel, case, output, workers=4):
    assert not os.environ.get("SLURM_JOB_GPUS")
    assert 1 <= workers <= int(os.environ.get("SLURM_CPUS_PER_TASK", workers))
    raw = json.loads((case/"complete.json").read_text())
    stored = json.loads(raw["protocol"])
    assigned, protocol = select_rows(source, panel, stored["roles"], stored["shard"],
                                     stored["shards"], stored["limit"])
    assert protocol == stored
    assert json.loads((case/"plan.json").read_text()) == dict(protocol=protocol, assigned=assigned)
    assert len(raw["rows"]) == len(assigned)
    settings = root/"runs/option-b-capture-v2/settings.json"
    assert sha(settings) == SETTINGS_SHA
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
    result = dict(protocol=protocol, rows=checked, source=sha(case/"complete.json"),
                  program=sha(Path(__file__)), replay_program=sha(Path(__file__).with_name("audit_contact_replan.py")),
                  job=os.environ.get("SLURM_JOB_ID"))
    write_json(output/"complete.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "case", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--group", choices=("fit", "fresh", "calibrate"), default="fit")
    p.add_argument("--source", type=Path)
    p.add_argument("--panel", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    source, panel, _ = group_inputs(args.root, args.group)
    args.source, args.panel = args.source or source, args.panel or panel
    del args.group
    run(**vars(args))
