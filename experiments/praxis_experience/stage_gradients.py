"""Build a source-gradient regression run from a verified device release."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess


PINS = {
    "nndl_research/native_pilot.py": "25966359b59a0e09dea87456af957ba3fd6ebfa0f9c0d062e0099e30d7551368",
    "nndl_research/correction/record_replay.py": "b56c548f489a2a3a16b0465d53cc7b26ce7287a7499c9faaf43cc6a18e15811c",
    "nndl_research/correction/adapter.py": "0bf2c34c594a824d4ac98c6b3d419b48d781d55c92bc8a5ae40cd60c9ced2b9c",
    "nndl_research/correction/training.py": "57435ab7b2db72ef3729c518fc0c332cc371058c7ee93493c2e4f7f6690a6b9e",
    "nndl_research/correction/native.py": "a8d33dd3deb160a16f578be0d01c31d577c536f0b51d01f53f277477fe76aee5",
    "cluster/praxis_split.sbatch": "ef1792a62a14efe3c751725ebb9f95b56409a42efd340e67506d957bcf0d70da",
}


def stage(base, overlay, out, scale=1, updates=1, seed=1, trajectory_only=False):
    if min(scale, updates) < 1 or seed < 0:
        raise ValueError("Supply a positive scale and update count and a nonnegative seed")
    control = "" if trajectory_only else " --rgb-control"
    for path, expected in PINS.items():
        if hashlib.sha256((base / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Base release changed at {path}")
    job = "cluster/praxis_split.sbatch"
    launch = (base / job).read_text()
    for old, new in [
        ("if [[ $visible == 1 ]]; then updates=2; trial=1; else updates=1; trial=0; fi",
         f"export NNDL_TRACE_GRADIENTS=1\nupdates={updates}; trial={seed}"),
        ('--updates "$updates" --seed "$trial"', f'--updates "$updates" --seed "$trial"{control} --loss-scale {scale}'),
    ]:
        if launch.count(old) != 1:
            raise ValueError(old)
        launch = launch.replace(old, new)
    subprocess.run(["bash", "-n"], input=launch, text=True, check=True)
    changes = {job: launch}
    for path in [p for p in PINS if p.endswith(".py") and not p.endswith("/native.py")] + [
            "nndl_research/correction/gradient_trace.py", "scripts/run_native_pilot.py"]:
        changes[path] = (overlay / path).read_text()
        compile(changes[path], path, "exec")
    shutil.copytree(base, out, symlinks=True)
    for path, body in changes.items():
        dest = out / path
        if dest.is_symlink() or not dest.resolve().is_relative_to(out.resolve()):
            raise ValueError(f"Unsafe release target {path}")
        dest.write_text(body)
        print(hashlib.sha256(body.encode()).hexdigest(), path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "overlay", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--scale", type=int, default=1)
    parser.add_argument("--updates", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--trajectory-only", action="store_true")
    args = parser.parse_args()
    stage(**vars(args))
