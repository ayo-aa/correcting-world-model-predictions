"""Check Runway episode identity and coverage before resuming or reporting a suite."""
import argparse
import hashlib
import json
from pathlib import Path


def verify(suite, sub_dir, out, root, resume):
    vendor = root / "source/vendor/praxis-1-oss"
    models = root / "models"
    fingerprint = {
        "suite": suite.name,
        "model_revisions": [(models / name / "revision.txt").read_text().strip()
                            for name in ("praxis-1-droid", "wan", "Qwen3.5-2B")],
        "sha256": {name: hashlib.sha256((vendor / name).read_bytes()).hexdigest()
                   for name in ("configs/sim_droid.yaml", "scripts/run_sim_eval.py",
                                "packages/praxis-sim/src/praxis_sim/eval_suites.py")},
    }
    manifest = out / "runway-inputs.json"
    records = sorted(out.glob("suite*/*/episode_*.json"))
    if not manifest.exists() and resume and not records:
        manifest.write_text(json.dumps(fingerprint, indent=2) + "\n")
    if json.loads(manifest.read_text()) != fingerprint:
        raise ValueError("The suite, model revisions or runner changed. Use a fresh output directory.")
    expected = {(task, seed, sampler) for sampler in suite.sampler_seeds
                for task, seed in suite.units(sampler)}
    wins = 0
    for path in records:
        record = json.loads(path.read_text())
        key = (record["task"], record["seed"], record["sampler_seed"])
        task, seed, sampler = key
        if (key not in expected or path != out / sub_dir(sampler) / task / f"episode_{seed:03d}.json"
                or record["suite"] != suite.name or record["policy"] != "model"
                or record["checkpoint"] != str(models / "praxis-1-droid")
                or type(record["success"]) is not bool or record["calls"] < 1
                or record["bad_view_ticks"] != 0):
            raise ValueError(f"Inspect invalid episode before using its result: {path}")
        expected.remove(key)
        wins += int(record["success"])
    print(f"{suite.name} verified {len(records)}/{suite.episodes} episodes, {wins} successes")
    if not resume:
        if expected:
            raise ValueError(f"Incomplete suite. Missing {len(expected)} episodes.")
        summary = json.loads((out / "summary.json").read_text())["all"]
        if (summary["episodes"], summary["successes"]) != (suite.episodes, wins):
            raise ValueError("Summary and episode totals disagree.")


if __name__ == "__main__":
    from praxis_sim.eval_suites import SUITES, sub_dir
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("out", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    verify(SUITES[args.suite], sub_dir, args.out, args.root, args.resume)
