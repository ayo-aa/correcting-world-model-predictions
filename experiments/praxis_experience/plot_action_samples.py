"""Show the largest step-21 object difference in the first 26 verified calls."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from plot_results import BLUE, DARK, GRAY, TEAL, write

FILE = "move_block-4012-3.npz"
EXPECTED = "d5f055d2e04b1c1d121f9524d9e660037eb41a139bd026463135031eab0a397f"


def matched(root, out):
    file = root/"cross"/FILE
    assert hashlib.sha256(file.read_bytes()).hexdigest() == EXPECTED
    with np.load(file, allow_pickle=False) as f:
        m = json.loads(str(f["metadata"]))
        assert m["offset"] == 69 and m["job"] == "14503816"
        assert m["prompt"] == "Move the red block to the right."
        assert list(f["objects"]) == ["red_cube"]
        a, b = 1, 3
        assert f["action_seeds"][a] != f["action_seeds"][b]
        for name in ["video_seeds", "latent_hash", "imagined"]:
            np.testing.assert_array_equal(f[name][a], f[name][b])
        assert not np.array_equal(f["commands"][a], f["commands"][b])
        ticks = np.array([3, 15, 21])
        indices = np.searchsorted(f["frames"], ticks)
        cams = np.searchsorted(f["readings"], ticks)
        np.testing.assert_array_equal(ticks, f["frames"][indices])
        np.testing.assert_array_equal(ticks, f["readings"][cams])
        pics = np.stack([f["imagined"][a, indices], f["observed"][a, cams], f["observed"][b, cams]])
        positions = f["positions"][[a, b], :, 0]
        np.testing.assert_array_equal(positions[0, 0], positions[1, 0])
        z = 1000.*(positions[:, ticks, 2]-positions[:, :1, 2])
    fig = plt.figure(figsize=(11.3, 7.6))
    fig.text(.01, .972, "One video forecast, two sampled actions", fontsize=19, weight="bold")
    fig.text(.01, .915, "Wrist camera   /   Move the red block to the right   /   Both movements start at step 69",
             fontsize=12, color=GRAY)
    width = .270
    height = width*224/416*11.3/7.6
    labels = ("Shared forecast", "Action A", "Action B")
    for i, (label, color) in enumerate(zip(labels, (BLUE, DARK, TEAL), strict=True)):
        y = .822-height-i*(height+.05)
        fig.text(.003, y+height/2+.01, label, color=color, weight="bold", size=11.5)
        fig.text(.003, y+height/2-.024, "Praxis" if not i else "Observed", color=GRAY, size=11.3)
        for j, tick in enumerate(ticks):
            x = .162+j*(width+.009)
            if not i:
                fig.text(x+.5*width, .845, f"Step {tick+m['offset']}", ha="center", weight="bold", size=12.7)
            ax = fig.add_axes([x, y, width, height])
            ax.imshow(pics[i, j, :, 416:])
            ax.set_axis_off()
            if i:
                fig.text(x+.5*width, y-.032, f"Height change   {z[i-1,j]:+.1f} mm",
                         color=color, ha="center", size=11.2)
    write(fig, out, "praxis-shared-forecast")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    matched(args.root, args.out)
