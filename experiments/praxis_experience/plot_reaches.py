"""Show paired reach outcomes and two representative changes in endpoint error."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np

from challenge_worlds import FAMILIES, NEW
from plot_results import TEAL, BLUE, GRAY, INK, GRID, write
from transfer_moves import METHODS

NAMES = ("nominal", "third_disagreement", "three_spread")
STYLES = (("Ordinary arm model", "o", GRAY), ("Adaptive calibration", "o", TEAL),
          ("Fixed calibration", "D", BLUE))


def figure(root, dest):
    data = json.loads((root/"transfer-score"/"summary.json").read_text())["groups"]
    fig = plt.figure(figsize=(11.7, 8.2))
    fig.text(.016, .961, "How often the hand finishes within 5 mm of a new target", size=18, weight="bold")
    fig.text(.016, .918, "Each method plans one movement for the same goal. Each condition includes 192 targets.",
             size=11.8, color=GRAY)
    lines = [Line2D([], [], color=c, marker=m, ms=8.5, ls="none", mec=c, mew=1.9,
                    mfc="white" if i == 0 else c, label=label)
             for i, (label, m, c) in enumerate(STYLES)]
    fig.legend(handles=lines, loc="upper left", bbox_to_anchor=(.001, .90),
               frameon=False, ncol=3, handletextpad=.3, columnspacing=2, fontsize=11.5)
    ax = fig.add_axes([.269, .56, .46, .257])
    labels = ("Sideways drift", "Wrist effect grows with reach", "Slow response",
              "Drift beyond a threshold", "All four conditions")
    loc = [4.45, 3.45, 2.45, 1.45, .12]
    for j, (k, y) in enumerate(zip((*NEW, "new"), loc, strict=True)):
        d = data[k]["opposing"]
        q = d["thresholds"]["5"]["labels"]
        h = np.array([q[tag]["hits"] for tag in NAMES])
        rates = 100.*h/d["cases"]
        assert d["cases"] == (768 if k == "new" else 192)
        ax.plot(rates[:2], [y, y], lw=2.6, color=GRID)
        for i, (_, marker, color) in enumerate(STYLES):
            ax.plot(rates[i], y+(.21 if i == 2 else 0), marker=marker, mec=color,
                    mfc="white" if i == 0 else color, mew=1.9, ms=7.2 if i != 2 else 5.8)
            ax.text(112+i*17, y, str(h[i]), ha="center", va="center", size=12.2,
                    color=color, weight="bold" if k == "new" else "normal", clip_on=False)
    for i, tag in enumerate(("Ordinary", "Adaptive", "Fixed")):
        ax.text(112+i*17, 5.08, tag, color=STYLES[i][2], size=10.1, ha="center", weight="bold")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=.7)
    ax.set_yticks(loc, labels=labels, color=INK)
    ax.get_yticklabels()[-1].set_weight("bold")
    ax.set_xticks(np.arange(0, 101, 20), labels=[f"{x}%" for x in range(0, 101, 20)])
    ax.set_xlim(-1, 101)
    ax.set_ylim(-.43, 5.)
    ax.tick_params(pad=7)
    ax.axhline(.84, color=GRID, linewidth=1)
    fig.text(.016, .458, "Where the hand lands relative to the target", size=14.3, weight="bold")
    fig.text(.016, .418, "The shaded circle marks a 5 mm tolerance. These examples show one gain and one loss.",
             color=GRAY, size=11.6)
    for j, (k, seed, title) in enumerate((("shear", 17144, "Sideways drift"),
                                          ("coupling", 17138, "Wrist effect grows with reach"))):
        with np.load(root/"transfer-reach"/f"reach-{seed}.npz", allow_pickle=False) as f:
            ids = [METHODS.index(tag) for tag in NAMES[:2]]
            delta = f["achieved"][FAMILIES.index(k), ids, 2]-f["targets"][2]
            err = f["distance"][FAMILIES.index(k), ids, 2]
            np.testing.assert_allclose(np.linalg.norm(delta, axis=-1), err, atol=1.e-8)
            assert (err[j] > 5.) and (err[1-j] <= 5.)
        ax = fig.add_axes([.014+.506*j, .077, .252, .25])
        ax.set_title(title, x=.0, loc="left", pad=8)
        ax.add_patch(Circle((0, 0), 5., facecolor="#e5f3ef", ec=TEAL, lw=.9))
        ax.plot(0, 0, "+", c=INK, ms=12., mew=1.)
        for i, (_, marker, color) in enumerate(STYLES[:2]):
            ax.plot(*delta[i], marker=marker, mec=color, mfc="white" if i == 0 else color, mew=1.8, ms=7.5)
        ax.set(aspect="equal", xlim=(-7, 11), ylim=(-6.5, 6.5), xticks=[-5, 0, 5, 10], yticks=[-5, 0, 5])
        ax.set_xlabel("Error in x (mm)", labelpad=5, size=10.)
        ax.set_ylabel("Error in y (mm)", labelpad=3, size=10.)
        x = .28+.506*j
        fig.text(x, .268, "Ordinary", color=GRAY, size=11.)
        fig.text(x, .219, f"{err[0]:.2f} mm", color=GRAY, size=15., weight="bold")
        fig.text(x, .159, "Adaptive", color=TEAL, size=11.)
        fig.text(x, .110, f"{err[1]:.2f} mm", color=TEAL, size=15., weight="bold")
    write(fig, dest, "praxis-reach-goals")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    figure(a.root, a.dest)
