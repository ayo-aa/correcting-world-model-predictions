"""Compare original motion, action effects and selections across training designs."""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from plot_results import GRAY, GRID, DARK, TEAL, BLUE, ORANGE, INK, write

METHODS = (
    ("gated", "Command rule", DARK, "s"),
    ("native-history", "Original movement", BLUE, "o"),
    ("one-history", "One random change", TEAL, "o"),
    ("panel-history", "All movements", ORANGE, "D"),
)
PANELS = (("original", "Original movement"), ("effect", "Effect of a change"),
          ("decision", "Extra goal distance"))


def comparison(folder, out, phase):
    stats = json.loads((folder/phase/"statistics.json").read_text())
    held = phase == "held"
    fig = plt.figure(figsize=(11.2, 4.84))
    fig.text(.01, .973, "Prediction and action choice after nine steps", va="top",
             fontsize=18., weight="bold")
    context = ("384 proposals from 16 tasks outside training" if held else
               "251 decisions from 16 insertion and stacking episodes")
    fig.text(.01, .848, context+". Lower values are better.", fontsize=11.6, color=GRAY)
    fig.text(.01, .707, "Training observation", fontsize=11.2, color=INK, weight="bold")
    ypos = np.array([3.25, 2., 1., 0.])
    for m, (metric, label) in enumerate(PANELS):
        ax = fig.add_axes([.232+.257*m, .244, .225, .44])
        results = [stats[metric][k] for k, *_ in METHODS]
        high = max(z["interval"][1] for z in results)
        ax.set_title(label, fontsize=11.2, loc="left", pad=8)
        ax.set(xlim=(0., high*1.24), ylim=(-.5, 3.75), yticks=[])
        ax.xaxis.set_major_locator(plt.MaxNLocator(4, min_n_ticks=2))
        ax.grid(axis="x", color=GRID, lw=.7)
        ax.axhline(2.64, linestyle=(0, (4, 3)), lw=.9, color=GRID)
        for j, (y, r, (_, name, color, marker)) in enumerate(zip(ypos, results, METHODS, strict=True)):
            if m == 0:
                ax.text(-.987, y, name, va="center", color=color, weight="bold", fontsize=11.2,
                        transform=ax.get_yaxis_transform(), clip_on=False)
            lo, hi = r["interval"]
            ax.plot([lo, hi], [y, y], color=color, lw=1.75, zorder=3)
            ax.scatter(r["mean"], y, marker=marker, s=47, color=color, zorder=4)
            ax.text(hi+high*.052, y, f"{r['mean']:.2f}", va="center", fontsize=10.6,
                    color=color, weight="bold")
    fig.text(.01, .087, "Dots show mean error in millimeters. Lines show 95% bootstrap intervals over "+
             ("tasks." if held else "eight scene IDs."), fontsize=10.4, color=GRAY)
    fig.text(.01, .031, "Each training state supplies one outcome to the first two learners and 25 to the last. The rule uses no training data.",
             fontsize=10.4, color=GRAY)
    write(fig, out, "praxis-continuation-"+phase)


def collection(folder, out, phase):
    stats = json.loads((folder/("inquiry-"+phase)/"statistics.json").read_text())
    fig = plt.figure(figsize=(10.7, 5.95))
    fig.text(.01, .975, "What the robot learns from one movement per training state",
             va="top", fontsize=16.5, weight="bold")
    fig.text(.01, .863, "Every method trains the same predictor. Shorter distances indicate more accurate predictions.",
             fontsize=11.2, color=GRAY)
    groups = (("native", "Continue as planned"), ("random", "Choose randomly"),
              ("alternate", "Alternate opening and closing"), ("reverse", "Reverse the planned grip"),
              ("uncertain", "Test the most uncertain motion"),
              ("expected", "Plan before seeing outcomes"),
              ("contrast", "Learn from earlier outcomes"))
    for j, (m, label) in enumerate([("effect", "Action effect error (mm)"),
                                     ("decision", "Extra goal distance (mm)")]):
        ax = fig.add_axes([.365+.338*j, .218, .28, .545])
        ax.set_title(label, fontsize=11.6, loc="left", pad=4)
        values = np.array([[stats[m][f"{k}_{n}"]["mean"] for n in (16, 64)] for k, _ in groups])
        ax.set(ylim=(-.55, len(groups)-.45), yticks=[])
        spread = max(values.max()-values.min(), .5)
        ax.set_xlim(max(0., values.min()-.11*spread), values.max()+.31*spread)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.grid(axis="x", color=GRID, lw=.7)
        for i, ((name, title), (start, end)) in enumerate(zip(groups, values, strict=True)):
            y = len(groups)-1-i
            color = TEAL if name == "contrast" else BLUE if name == "expected" else DARK
            if not j:
                ax.text(-1.265, y, title, va="center", fontsize=11.4,
                        weight="bold" if i >= 5 else "normal", color=color,
                        transform=ax.get_yaxis_transform(), clip_on=False)
            ax.plot([start, end], [y, y], lw=1.75, color=color)
            ax.scatter(start, y, facecolors="white", s=52, edgecolors=color, lw=1.5, zorder=3)
            ax.scatter(end, y, s=34, color=color, zorder=4)
            ax.text(max(start, end)+.061*spread, y, f"{end:.2f}", color=color, va="center", fontsize=10.3)
    fig.text(.01, .082, "Open circles show results after 16 training episodes. Filled circles and labels show results after 64.",
             fontsize=10.7, color=GRAY)
    fig.text(.01, .032, ("Evaluation covers 16 held tasks." if phase == "held" else
                         "Evaluation covers 16 separate episodes of the two source tasks.")+
             " Each score averages five runs.", fontsize=10.7, color=GRAY)
    write(fig, out, "praxis-inquiry-"+phase)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("phase", choices=("source", "held"))
    p.add_argument("--inquiry", action="store_true")
    args = p.parse_args()
    (collection if args.inquiry else comparison)(args.data, args.output, args.phase)
