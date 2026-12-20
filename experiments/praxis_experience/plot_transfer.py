"""Recreate the calibration and temporal intervention figures from the saved trials."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from plot_results import INK, GRAY, GRID, BLUE, TEAL, ORANGE, MUTED, write

EXAMPLE = "peg_in_hole_6mm-2000"
SHA = "f6b01efa753011bf3ba5c4bfdd62234047de3160533f8bc70c9455dbc5934e85"


def extract(root, recordings):
    src = recordings / EXAMPLE / "call_000.npz"
    if hashlib.sha256(src.read_bytes()).hexdigest() != SHA:
        raise ValueError("Original H100 recording changed")
    folder = root / "timing-views"
    folder.mkdir(exist_ok=True)
    with np.load(src, allow_pickle=False) as f, np.load(root/"timing"/(EXAMPLE+".npz")) as t:
        np.testing.assert_array_equal(f["proposed_pose"], t["reference"][:, :12])
        np.testing.assert_array_equal(f["observed_pose"][:21], t["motion"])
        idx = np.array([0, 8, 10, 12])
        np.savez_compressed(folder/(EXAMPLE+".npz"), ticks=idx, exterior=f["observed_canvas"][idx, :, :416],
                            pose=f["observed_pose"][idx], record=t["source_job"], sha256=SHA)


def timing(root, out):
    case = np.load(root/"timing"/(EXAMPLE+".npz"), allow_pickle=False)
    views = np.load(root/"timing-views"/(EXAMPLE+".npz"), allow_pickle=False)
    assert str(views["sha256"]) == SHA and str(views["record"]) == "14322742"
    np.testing.assert_array_equal(case["phases"][:, 10], [12, 8])
    np.testing.assert_array_equal(case["conditions"],
        ["reference", "earlier", "later", "null_earlier", "null_later", "repeat"])
    z = case["commands"][:, :, 2]*1000.
    np.testing.assert_array_equal(z[1], z[-1])
    delta = z[2]-z[1]
    noise = z[4]-z[3]
    fig = plt.figure(figsize=(11.75, 7.7))
    fig.text(.016, .953, "An earlier reach in the video makes Praxis lower its target sooner",
             fontsize=17.5, weight="bold")
    fig.text(.018, .907, "Exterior camera detail    /    H100 job 14322742    /    Insertion, layout 2000    /    First command sequence",
             fontsize=11.5, color=GRAY)
    for i, (label, color) in enumerate(zip(
            ("Common start", "Delayed clip", "Original clip", "Advanced clip"), (INK, BLUE, GRAY, TEAL))):
        x = .018+i*.244
        ax = fig.add_axes([x, .614, .231, .201])
        ax.imshow(views["exterior"][i, 7:155, 98:372], interpolation="nearest")
        ax.set_axis_off()
        ax.set_title(label, fontsize=12.5, color=color, pad=7)
        tick = views["ticks"][i]
        line = "Frame 0" if not i else f"Frame {tick} at step 10"
        fig.text(x+.115, .59, line, fontsize=11, ha="center", color=color)
    fig.text(.018, .526, "Praxis runs on CPU with the same starting image, text, robot state and random draws.",
             fontsize=12, weight="bold")
    x = np.arange(21)
    for j in (0, 1):
        ax = fig.add_axes([.08+.505*j, .166, .384, .264])
        ax.grid(axis="y", color=GRID, lw=.8)
        ax.set_axisbelow(True)
        ax.set_xlim(-.4, 20.4)
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.set_xlabel("Command step  (15 per second)", labelpad=6)
        ax.axvline(10, color=GRID, lw=1.1)
        if j == 0:
            ax.set_title("Height of the arm target (mm)", loc="left")
            for cur, name, color, ls in [(2, "Delayed clip", BLUE, "--"), (1, "Advanced clip", TEAL, "-")]:
                ax.plot(x, z[cur], color=color, lw=2.6, label=name, ls=ls)
                ax.scatter(10, z[cur, 10], color=color, s=39, zorder=4)
            ax.set_ylim(270, 506)
            ax.set_yticks([300, 350, 400, 450, 500])
            ax.legend(fontsize=10.6, loc="lower left", frameon=False, handlelength=2)
        else:
            ax.set_title("Difference in height between clips (mm)", loc="left")
            ax.axhline(0, color=MUTED, lw=1)
            for h, name, color, style in [(delta, "Timing edit", TEAL, "-"), (noise, "Channel control", ORANGE, "--")]:
                ax.plot(x, h, color=color, lw=2.5, label=name, ls=style)
                ax.scatter(10, h[10], s=39, color=color, zorder=4)
                ax.annotate(f"{h[10]:+.1f}", (10, h[10]), xytext=(6, 7), textcoords="offset points",
                            color=color, fontsize=11, weight="bold")
            ax.set_ylim(-12, 49)
            ax.set_yticks([-10, 0, 10, 20, 30, 40])
            ax.legend(loc="upper right", frameon=False, fontsize=10.4, ncol=2, handlelength=1.75)
    fig.text(.018, .047, "A positive difference means the advanced clip produces a lower target. The control reverses half the channel changes.",
             color=GRAY, fontsize=10.8)
    fig.text(.018, .009, "Both clips use future frames from the recorded attempt. The test measures command sensitivity before execution.",
             color=GRAY, fontsize=10.8)
    write(fig, out, "praxis-recorded-timing")


def calibration(root, out):
    summary = json.loads((root/"cal-score-forecast"/"summary.json").read_text())
    r = summary["results"]["primary"]["usual"]
    assert (r["groups"], r["cases"]) == (32, 896)
    rows = [
        ("raw", "Original commands"),
        ("constant", "One movement, constant offset"),
        ("single", "One movement, fitted response"),
        ("repeat", "Repeat the first movement"),
        ("ordinary", "Second ordinary movement"),
        ("random", "Random test"),
        ("anchor_fixed", "Same test for every command"),
        ("context", "Choose from the command alone"),
        ("anchor_active", "Choose after observing the hand"),
        ("pair_fixed", "Two fixed diagnostic movements"),
    ]
    fig = plt.figure(figsize=(11.8, 7.6))
    fig.text(.018, .954, "Position errors after up to two calibration movements", weight="bold", fontsize=19)
    fig.text(.019, .902, "Average error at the command interface (mm)    /    32 calibration settings    /    16 H100 trajectories    /    Lower is better",
             color=GRAY, fontsize=11.25)
    n = len(rows)
    for j, (metric, heading, limit, ticks) in enumerate([
        ("position", "Position of each target", 10.1, [0, 2, 4, 6, 8]),
        ("effect24", "Change over 24 steps", 1.62, [0, .4, .8, 1.2])]):
        ax = fig.add_axes([.33+.346*j, .228, .299, .581])
        ax.set_title(heading, loc="left", fontsize=12.4)
        ax.set(xlim=(0, limit), ylim=(-.66, n-.33), xticks=ticks, yticks=[])
        ax.set_axisbelow(True)
        ax.xaxis.grid(True, color=GRID, lw=.75)
        ax.axvline(0, color=GRID)
        for y in (6.5, .5):
            ax.axhline(y, color=GRID, lw=1)
        for line, (key, label) in enumerate(rows):
            v = r["mean"][metric][key]
            color = {"pair_fixed": TEAL, "anchor_active": BLUE, "context": ORANGE}.get(key, GRAY)
            weight = "bold" if color != GRAY else "normal"
            level = n-line-1
            if j == 0:
                ax.text(-.29, level, label, va="center", ha="right", color=color,
                        fontsize=11.2, weight=weight, clip_on=False)
            ax.plot([0, v], [level, level], lw=2, color=color, alpha=.42)
            ax.scatter([v], [level], color=color, s=54, zorder=3)
            ax.annotate(f"{v:.3f}", (v, level), xytext=(8, 0), textcoords="offset points",
                        va="center", ha="left", color=color, weight=weight, size=10.8)
    fig.text(.019, .135, "The orange and blue methods both use two observations to estimate the correction.",
             fontsize=11.6, weight="bold")
    val = r["paired"]["position"]["context-to-anchor_active"]
    fig.text(.019, .087, f"Using the first observation to choose the test saves an estimated {val['estimate']:.3f} mm. "
             f"The paired 95% interval runs from {val['bounds'][0]:.3f} to {val['bounds'][1]:.3f} mm.".replace("-", "−"),
             color=GRAY, fontsize=10.9)
    fig.text(.019, .041, "The final method fixes both movements in advance. The other methods begin with a command from Praxis.",
             color=GRAY, fontsize=10.6)
    write(fig, out, "praxis-calibration-forecast")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--recordings", type=Path)
    a = p.parse_args()
    if a.recordings:
        extract(a.root, a.recordings)
    timing(a.root, a.output)
    calibration(a.root, a.output)
