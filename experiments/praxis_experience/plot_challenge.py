"""Illustrate the ambiguity and the matched test of broader calibration models."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from plot_results import INK, GRAY, GRID, BLUE, TEAL, ORANGE, write
from loop_plan import sha


def ambiguity(root, dest):
    f = root/"cal-ambiguity"
    meta = json.loads((f/"summary.json").read_text())
    assert meta["code"] == sha(Path(__file__).with_name("calibration_ambiguity.py"))
    with np.load(f/"counterexample.npz", allow_pickle=False) as test:
        hand = test["observed"]
        np.testing.assert_array_equal(hand[0, :3], hand[1, :3])
    fig = plt.figure(figsize=(11.3, 8.2))
    fig.text(.014, .956, "A forward reach can hide a sideways error", size=17.5, weight="bold")
    fig.text(.014, .914, "Both arms extend 5% too far forward. One travels 5% too far sideways and the other falls 5% short.",
             size=11.8, color=GRAY)
    for j, (index, title) in enumerate(((0, "Forward reach"), (3, "Sideways reach"))):
        ax = fig.add_axes([.078+.487*j, .594, .39, .235])
        ax.set_title(title, loc="left", pad=9)
        y = hand[:, index, :, j]*1000.
        y -= y[:, :1]
        for k, (color, stroke) in enumerate(((BLUE, "-"), (ORANGE, "--"))):
            ax.plot(np.arange(1, 37), y[k], lw=2.45, color=color, ls=stroke, zorder=3)
        ax.set_xlim(1, 39)
        ax.set_xticks([1, 6, 12, 18, 24, 30, 36])
        ax.set_ylim(-1, 238)
        ax.set_yticks([0, 50, 100, 150, 200])
        ax.set_ylabel("Travel (mm)", color=GRAY)
        ax.set_xlabel("Simulator step", labelpad=5)
        ax.grid(axis="y", color=GRID, lw=.8)
        if j:
            ax.text(25.5, 201, f"{y[0, -1]:.1f} mm", color=BLUE, weight="bold")
            ax.text(25.5, 139, f"{y[1, -1]:.1f} mm", color=ORANGE, weight="bold")
        else:
            ax.text(22., 176., f"Both {y[0, -1]:.1f} mm", color=INK, weight="bold")
    fig.text(.014, .477, "Prediction error under a directional stretch in 96 fresh settings", size=14.2, weight="bold")
    fig.text(.014, .439, "The first two movements are identical across the rows that add a third test.", size=11.2, color=GRAY)
    scores = json.loads((root/"challenge-eval"/"summary.json").read_text())["groups"]["anisotropic"]
    methods = ("raw", "two_small", "third_disagreement_small", "two", "third_compact",
               "third_geometry", "third_disagreement")
    labels = ("No correction", "Original model, two movements", "Original model, add disagreement test",
              "Broader model, two movements", "Broader model, add original test", "Broader model, add least tested direction",
              "Broader model, add disagreement test")
    ax = fig.add_axes([.408, .129, .555, .277])
    x = np.asarray([scores["mean"]["effect_rms"][m] for m in methods])
    y = np.arange(len(x))[::-1]
    colors = [GRAY, ORANGE, ORANGE, BLUE, BLUE, TEAL, TEAL]
    ax.barh(y, x, height=.57, color=colors, zorder=3)
    ax.set_xlim(0, 6.8)
    ax.set_xticks(range(7))
    ax.set_ylim(-.58, len(y)-.42)
    ax.set_yticks(y, labels, color=INK, size=10.9)
    ax.tick_params(axis="y", pad=6)
    ax.grid(axis="x", color=GRID, lw=.9)
    for i, v in enumerate(x):
        ax.text(v+.075, y[i], f"{v:.2f}", ha="left", va="center", color=colors[i], weight="bold", size=10.7)
    ax.set_xlabel("Error in the predicted difference between movements (mm)", labelpad=5)
    fig.text(.014, .02, "Top panels show one constructed example. The bars show root mean squared error on new movements across 16 tasks.",
             color=GRAY, size=10.35)
    write(fig, dest, "praxis-directional-test")


def paths(root, dest):
    groups = json.loads((root/"stream-results"/"summary.json").read_text())["groups"]
    alternative = json.loads((root/"stream-results07"/"summary.json").read_text())["groups"]
    assert groups["familiar"]["cases"] == 256
    fig = plt.figure(figsize=(11.3, 7.1))
    fig.text(.014, .95, "Prediction and action choice after one or two movements", size=16.8, weight="bold")
    fig.text(.014, .897, "Each comparison uses the same six unexecuted alternatives in 64 settings, each with four changes.",
             size=11.55, color=GRAY)
    order = ("raw", "offset", "single", "repeat", "ordinary", "uniform", "fixed", "precommit",
             "uncertain", "active", "pair")
    titles = ("No correction", "A constant offset", "One Praxis reach", "Repeat the same reach",
              "A second Praxis reach", "A random test", "A fixed wrist turn", "Choose before observing",
              "Choose by uncertainty", "Choose by expected error", "Design both tests in advance")
    values = groups["familiar"]["mean"]
    left = np.array([values["effect_rms"][m] for m in order])
    right = np.array([values["regret_mm"][m] for m in order])
    fig.text(.32, .818, "Error in path difference", weight="bold", size=12.35)
    fig.text(.69, .818, "Extra distance to target", weight="bold", size=12.35)
    for j, (vals, limit, ticks) in enumerate(((left, 4.75, np.arange(5)), (right, 2.54, np.arange(0, 2.1, .5)))):
        ax = fig.add_axes([.318+.37*j, .193, .312 if not j else .285, .591])
        y = np.arange(len(order))[::-1]
        ax.set_xlim(0., limit)
        ax.set_xticks(ticks)
        ax.set_ylim(-.5, len(y)-.5)
        if j:
            ax.set_yticks([])
        else:
            ax.set_yticks(y, titles, color=INK, size=11.)
            ax.tick_params(axis="y", pad=8)
        ax.grid(axis="x", color=GRID, lw=.9)
        ax.set_xlabel("Millimeters", labelpad=5)
        for k, v in enumerate(vals):
            shade = TEAL if order[k] == "active" else BLUE if order[k] in ("precommit", "pair") else GRAY
            ax.barh(y[k], v, color=shade, height=.49, zorder=3)
            ax.text(v+.025*limit, y[k], f"{v:.3f}", va="center", size=10.4, color=shade, weight="bold")
    fig.text(.014, .080, "The first measure scores how well the controller predicts the difference between two hand paths.",
             color=GRAY, size=10.6)
    fig.text(.014, .039, "The second measures distance lost by choosing a movement, relative to the best of seven for each of 121 targets.",
             color=GRAY, size=10.6)
    for r in (groups, alternative):
        assert abs(r["familiar"]["mean"]["effect_rms"]["raw"]-left[0]) < 1.e-8
    write(fig, dest, "praxis-paths-and-choice")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    ambiguity(a.root, a.dest)
    paths(a.root, a.dest)
