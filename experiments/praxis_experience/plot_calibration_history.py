"""Show when a previous calibration movement reveals a hidden change."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from plot_results import BLUE, TEAL, ORANGE, GRAY, GRID, INK, write


def explain(root, out):
    with np.load(root/"cal-identification"/"example.npz", allow_pickle=False) as f:
        distance = f["difference"]
        np.testing.assert_array_equal(f["ids"], [7, 8, 9])
        assert np.max(distance[:2, -1]) < .001
    r = json.loads((root/"cal-stream"/"summary.json").read_text())["table"]
    stats = r["usual"]["position"]["mean"]
    fig = plt.figure(figsize=(11.85, 7.0))
    fig.text(.018, .95, "When the hand stops, evidence about the error can disappear", weight="bold", fontsize=18.6)
    fig.text(.019, .892, "Two simulated arms receive the same commands. Their calibration errors have opposite signs.", color=GRAY, fontsize=12)
    ax = fig.add_axes([.08, .485, .873, .302])
    ax.set_title("Distance between measured hand positions (mm)", loc="left", fontsize=12.7)
    ax.set_xlim(0, 2.45)
    ax.set_ylim(-.95, 19)
    ax.set_yticks([0, 4, 8, 12, 16])
    ax.set_xticks([0, .4, .8, 1.2, 1.6, 2, 2.4], ["0", "0.4", "0.8", "1.2", "1.6", "2.0", "2.4 s"])
    ax.grid(axis="y", color=GRID, lw=.75)
    ax.axvline(1.2, color=GRAY, ls=":", lw=1.3)
    ax.set_axisbelow(True)
    ax.text(1.23, 8.6, "The hand holds its final target.", fontsize=11, color=GRAY)
    t = np.arange(37)/15.
    for k, color, style in ((2, ORANGE, "--"), (0, TEAL, "-")):
        d = np.r_[0., distance[k] if k == 2 else distance[:2].mean(0)]
        ax.plot(t, d, style, color=color, lw=2.5)
        ax.scatter(t[-1], d[-1], s=52, color=color, zorder=4)
    ax.text(1.4, 17.36, f"Opposite wrist turn     {distance[2,-1]:.1f} mm apart", color=ORANGE, weight="bold", fontsize=11.5)
    ax.text(1.28, 1.42, "Original tests, mean     < 0.001 mm apart", color=TEAL, weight="bold", fontsize=11.5)
    ax.annotate("14.2 mm", (2/15., distance[0, 1]), (.18, 17.15), color=INK, weight="bold",
                arrowprops=dict(arrowstyle="-", color=GRAY, lw=1.1), fontsize=11)
    fig.text(.019, .36, "How additional readings affect predictions in the wider test", fontsize=13.3, weight="bold")
    fig.text(.019, .31, "Mean position error over four kinds of calibration change (mm). Each row keeps the movements fixed.", fontsize=11.2, color=GRAY)
    axis = fig.add_axes([.34, .065, .62, .198])
    axis.set(xlim=(-.16, 5.55), ylim=(-.53, 2.64))
    axis.axis("off")
    pairs = [("One Praxis movement", "single", "full"),
             ("Praxis plus a fixed test", "anchor_fixed", "anchor_full"),
             ("Two fixed tests", "pair_fixed", "pair_full")]
    for idx, (name, a, b) in enumerate(pairs):
        y = 2-idx
        u, v = stats[a], stats[b]
        axis.text(-.27, y, name, ha="right", va="center", fontsize=11.6)
        axis.plot([v, u], [y, y], lw=2.1, color=GRID, zorder=1)
        axis.scatter(u, y, facecolor="white", edgecolor=BLUE, lw=1.9, s=68, zorder=3)
        axis.scatter(v, y, color=TEAL, s=65, zorder=3)
        axis.annotate(f"{u:.2f}", (u, y), xytext=(9, 0), textcoords="offset points", ha="left",
                      va="center", fontsize=11.4, weight="bold", color=BLUE)
        axis.annotate(f"{v:.2f}", (v, y), xytext=(-9, 0), textcoords="offset points", ha="right",
                      va="center", fontsize=11.4, weight="bold", color=TEAL)
    axis.scatter([], [], color=TEAL, s=55, label="All 36 readings")
    axis.scatter([], [], facecolor="white", edgecolor=BLUE, lw=1.8, s=59, label="Final reading only")
    axis.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.035, -.15), fontsize=10.7, handletextpad=.2)
    fig.text(.019, .002, "The top example isolates a measurement problem. The comparison below uses the 32 original evaluation settings.",
             color=GRAY, fontsize=10.6)
    write(fig, out, "praxis-calibration-history")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    explain(a.root, a.out)
