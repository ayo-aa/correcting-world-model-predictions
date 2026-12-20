"""Prepare a versioned paired GPU release using the CPU-tested read path.

Keep the sampler, task list, recorder, renderer and replay checks unchanged.
The extra loader stages and verifies the initial policy weights in host RAM.
"""
import argparse
from pathlib import Path
import hashlib
import shutil
import subprocess

EXPECTED = {
    "cluster/praxis_split.sbatch": "38b4e7382a47634ba698355535d916e39cf87054fae7b553cbc01579bb43745c",
    "scripts/breadth.py": "be628e8ee49b8772a3578bb186d53f46887bdce870723e381ea7747224e13d60",
    "scripts/record_praxis_research.py": "d560325fcc3f7e08e1174b95d8ed6f89638ad7db8e42d41e1bde14149ca61842",
}


def prepare(base, out, loader):
    for name, checksum in EXPECTED.items():
        if hashlib.sha256((base/name).read_bytes()).hexdigest() != checksum:
            raise ValueError("Check the paired release before staging "+name)
    script = (base/"cluster/praxis_split.sbatch").read_text()
    if script.count("scripts/breadth.py") != 1:
        raise ValueError("Missing the expected entry point")
    script = script.replace("scripts/breadth.py", "scripts/sequential_weights.py")
    shutil.copytree(base, out, symlinks=True)
    shutil.copy2(loader, out/"scripts/sequential_weights.py")
    path = out/"cluster/praxis_split.sbatch"
    path.write_text(script)
    subprocess.run(["bash", "-n", str(path)], check=True)
    print(hashlib.sha256(loader.read_bytes()).hexdigest(), "loader")
    print(hashlib.sha256(path.read_bytes()).hexdigest(), "launcher")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "out", "loader"):
        ap.add_argument(name, type=Path)
    args = ap.parse_args()
    prepare(args.base, args.out, args.loader)
