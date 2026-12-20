"""Plot paired estimates after independently resampling orders and test groups."""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from plot_results import write, DARK, BLUE, GRAY, GRID, TEAL, ORANGE

COMPARE = (
    ("uniform", "All movements random"),
    ("alternate", "Alternate open and closed"),
    ("random", "Mixed with random choices"),
    ("prior", "Assume accurate forecasts"),
    ("permuted", "Reassign the chosen actions"),
    ("camera", "Use observed history"),
    ("motion", "Add observed image motion"),
)


def plot(root, dest, phase):
    t = json.loads((root/("mixed-"+phase)/"statistics.json").read_text())
    f = plt.figure(figsize=(11.8, 6.12))
    f.text(.01, .981, "Gains from adaptive selection with Praxis video",
           weight="bold", fontsize=17.2, va="top")
    f.text(.01, .868, "Each dot shows the comparison method’s error minus the adaptive method’s error, in millimeters.",
           color=GRAY, fontsize=11.7)
    f.text(.01, .776, "Comparison method", fontsize=11.6, weight="bold")
    y = np.array([7., 6., 4.6, 3.6, 2.6, 1., 0.])
    for j, (metric, title) in enumerate([("effect", "Prediction gain (mm)"), ("decision", "Goal distance saved (mm)")]):
        ax = f.add_axes([.309+.354*j, .242, .266, .503])
        rows = [t[metric][k+"__minus__video"] for k, _ in COMPARE]
        left, right = np.array([r["combined"] for r in rows]).T
        lower, upper = min(0., min(left)), max(0., max(right))
        wide = upper-lower
        ax.set(xlim=(lower-.09*wide, upper+.1*wide), ylim=(-.55, 7.55), yticks=[])
        ax.set_title(title, pad=12, fontsize=11.7, loc="left")
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        ax.grid(axis="x", color=GRID, lw=.6)
        ax.axvline(0., color=GRAY, lw=1.1, ls=(0, (3, 3)))
        for sep in (5.3, 1.8):
            ax.axhline(sep, lw=.75, color=GRID)
        for i, (v, r, (_, text)) in enumerate(zip(y, rows, COMPARE, strict=True)):
            lo, hi = r["combined"]
            color = TEAL if lo > 0. else ORANGE if hi < 0. else DARK
            if not j:
                ax.text(-1.117, v, text, va="center", fontsize=11., color=BLUE if i >= 5 else DARK,
                        weight="bold" if i >= 5 else "normal", transform=ax.get_yaxis_transform(), clip_on=False)
            ax.plot([lo, hi], [v, v], lw=1.9, color=color)
            ax.scatter(r["mean"], v, color=color, s=40, zorder=3)
            ax.text(1.025, v, f"{r['mean']:+.3f}".replace("-", "−"), color=color, fontsize=10.2,
                    weight="bold", transform=ax.get_yaxis_transform(), va="center")
    f.text(.01, .083, "Positive values favor the adaptive method. Negative values favor the comparison method.",
           color=GRAY, fontsize=10.7)
    f.text(.01, .033, "Lines show 95% bootstrap intervals over 24 training orders and "+
           ("16 evaluation tasks." if phase == "held" else "eight paired layouts in the two training tasks."),
           color=GRAY, fontsize=10.7)
    write(f, dest, "praxis-mixed-"+phase)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("phase", choices=("source", "held"))
    opt = ap.parse_args()
    plot(opt.root, opt.dest, opt.phase)
