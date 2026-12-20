"""Materialize geometry under the environment that produced the simulator tracks."""
from pathlib import Path
import argparse
import numpy as np
from critic_data import windows
from critic_goals import goals
from critic_features import measured_hash


def save(root, runs, file):
    records, x = windows(runs/"contact-fit-v1", ["fit","select"])
    target = goals(root, records, x)
    digest = measured_hash(records, x, target)
    with file.open("xb") as stream:
        np.savez(stream, goals=target, sha=np.array(digest))
    print("Goal inputs", digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "runs", "file"):
        p.add_argument(arg, type=Path)
    save(**vars(p.parse_args()))
