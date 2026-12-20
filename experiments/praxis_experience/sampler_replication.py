"""Verify a second native sampler draw before applying frozen response models.

Re-run every episode in the simulator. Generate query branches only for the
evaluation split. The second draw reuses the original layouts and is a test of
sampler robustness. It contributes no independent layout replicates.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import os
import shutil

from arm_branches import run as branches
from compact_tapes import tape
from replay import replay


def plan(source, job, offset):
    manifest = json.loads((source / "settings.json").read_text())
    expected = {f"{x['task']}-{x['seed']}": x for x in manifest["cases"]}
    done = {p.parent.name for p in source.glob("*/summary.json")
            if not p.parent.name.startswith(".")}
    if len(expected) != 88 or done != set(expected):
        raise ValueError(f"Expected 88 completed episodes. Found {len(done)}")
    for name, case in expected.items():
        rec = json.loads((source / name / "summary.json").read_text())
        if (rec["task"], rec["scene_seed"], rec["split"], str(rec["job_id"]),
                rec["sampler_offset"], rec["first_sampler_seed"]) != (
                    case["task"], case["seed"], case["split"], str(job),
                    offset, 1000 * case["seed"] + offset):
            raise ValueError(f"Unexpected record identity for {name}")
    assert sum(c["split"] == "eval" for c in expected.values()) == 16
    return manifest["config"], sorted(expected, key=lambda k: (expected[k]["split"] != "eval", k))


def process(item):
    name, config, source, out = item
    meta = replay((source / name, config, out / "audit"))
    if not meta["passed"] or meta["maximum_error"] != 0.0:
        raise RuntimeError(f"Replay did not match for {name}")
    if meta["split"] == "eval":
        fn, _ = tape((source, meta, out / "tapes"))
        branches((out / "tapes" / fn, config, out / "arm", False))
    return meta


def run(source, out, job, offset, workers):
    cfg, cases = plan(source, job, offset)
    if shutil.disk_usage(out.parent).free < 3 * 1024 ** 3:
        raise OSError("Insufficient storage for replay")
    out.mkdir(exist_ok=False)
    for name in ("audit", "tapes", "arm"):
        (out / name).mkdir()
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for row in pool.map(process, [(name, cfg, source, out) for name in cases]):
            rows.append(row)
            print(len(rows), row["name"], row["ticks"], row["maximum_error"], flush=True)
    summary = {"episodes": len(rows), "branches": sum(x["split"] == "eval" for x in rows),
               "calls": sum(x["calls"] for x in rows), "ticks": sum(x["ticks"] for x in rows),
               "worst_error": max(x["maximum_error"] for x in rows)}
    (out / "audit" / "audit.json").write_text(json.dumps({"summary": summary, "episodes": rows},
                                                    indent=2, allow_nan=False) + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--job", required=True)
    p.add_argument("--offset", type=int, required=True)
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    run(**vars(p.parse_args()))
