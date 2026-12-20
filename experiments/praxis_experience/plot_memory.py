"""Figures for the action-memory and video timing experiments."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plot_results import INK, GRAY, GRID, TEAL, BLUE, ORANGE, MUTED, DARK, write
from native_readout import uncertainty


def read(p):
    return json.loads(p.read_text())


def top(f, title, note):
    f.text(.015, .956, title, fontsize=18.3, weight="bold", va="top")
    f.text(.015, .879, note, fontsize=11.5, color=GRAY, va="top")


def memories(root, dest):
    a = read(root/"retrieval-controls"/"point-eval.json")["all"]
    b = read(root/"retrieval-controls"/"point-rotation.json")["all"]
    rows = [
        ("How we find experience", None),
        ("Add imagined motion to geometry", "geometry-geometry_video"),
        ("Add cameras to geometry", "geometry-current"),
        ("Add imagined motion to both", "current-forecast"),
        ("Add internal features to both", "current-taps"),
        ("What experience contributes", None),
        ("Replace the imagined outcome\nwith the measured outcome", "imagined_only-forecast"),
        ("Restore the correct measured\noutcome after reassignment", "wrong_experience-forecast"),
    ]
    ys = [8.2, 7.15, 6.1, 5.05, 4., 2.78, 1.52, .05]
    f = plt.figure(figsize=(11.3, 6.95))
    top(f, "What the robot sees and what it remembers",
        "Each comparison uses eight source episodes from the other task.")
    ax = f.add_axes([.34, .185, .55, .595])
    ax.set_xlim(-.36, 2.63)
    ax.set_xticks([0, .5, 1, 1.5, 2, 2.5])
    ax.set_ylim(-.72, 8.64)
    ax.set_yticks([])
    ax.set_xlabel("Reduction in error for untried movements (mm)", labelpad=7)
    ax.axvline(0., lw=1.35, color=DARK)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=.75)
    for j, ((name, key), y) in enumerate(zip(rows, ys)):
        if key is None:
            ax.text(-.58, y, name, va="center", weight="bold", fontsize=12.2,
                    transform=ax.get_yaxis_transform())
            continue
        ax.text(-.58, y, name, va="center", fontsize=10.95, transform=ax.get_yaxis_transform())
        for dataset, pos, hue, label, marker in [
            (a, y+.145, TEAL, "16 evaluation episodes", "o"),
            (b, y-.145, BLUE, "64 source episodes in four folds", "s")]:
            mean, lo, hi = dataset["intervals"][key]
            ax.plot([lo, hi], [pos, pos], lw=2.3, color=hue, solid_capstyle="round")
            ax.scatter(mean, pos, color=hue, s=44, marker=marker,
                       label=label if j == 1 else None, zorder=4)
        ax.text(1.045, y, f'{a["intervals"][key][0]:+.2f}', ha="left", va="center",
                fontsize=11.5, weight="bold", color=TEAL, transform=ax.get_yaxis_transform())
    ax.text(1.015, ys[0], "Gain (mm)", color=TEAL, weight="bold", fontsize=10.2,
            transform=ax.get_yaxis_transform(), va="center")
    ax.legend(loc="upper left", bbox_to_anchor=(.028, 1.133), ncols=2, frameon=False,
              handletextpad=.1, columnspacing=.6, fontsize=10.3)
    f.text(.015, .022, "The lines show 95% bootstrap intervals across scene IDs. Both tasks stay together in each draw.",
           color=GRAY, fontsize=10.6)
    write(f, dest, "praxis-memory-keys")


def examples(root, dest):
    from native_panel import load_data
    from replay import thumbnail
    p = load_data(root/"audit")
    bank = np.load(root/"retrieval-controls"/"point-eval.npz")
    f = plt.figure(figsize=(11.8, 7.35))
    top(f, "Two decisions in the same insertion episode",
        "The wrist view shows the imagined motion and its outcome. The memory search also uses the exterior camera.")
    left = [.018, .26, .502, .766]
    width = .233
    for x, t in zip(left, ("Starting view", "Praxis forecast", "Observed after 0.8 s", "Closest past outcome")):
        f.text(x, .785, t, weight="bold", fontsize=11.2, va="bottom")
    for j, call in enumerate((7, 8)):
        ii, = np.flatnonzero((bank["scene"] == 2202) & (bank["task"] == "peg_in_hole_6mm") & (bank["call"] == call))
        q = bank["rows"][ii]
        src = bank["indices_forecast"][ii, 0]
        assert p.seed[src] == 2112 and p["call"][src] == call+7
        def load(row, key, step):
            path = root/"retrieval-examples"/p.meta[p.group[row]]["name"]/f'call_{p["call"][row]:03d}.npz'
            with np.load(path) as z:
                assert int(z["seed"]) == p["seed"][row]
                img = z[key+"_canvas"][step]
                expected = p["start"][row] if not step else p[{"observed":"observed","predicted":"imagined"}[key]][row, 2]
                np.testing.assert_array_equal(thumbnail(img), expected)
                if key == "observed" and step and row == q:
                    assert bool(z["peg_released"][step]) == bool(j)
            return img[:, 416:]
        frames = (load(q, "observed", 0), load(q, "predicted", 12),
                  load(q, "observed", 12), load(src, "observed", 12))
        base = .562-.358*j
        for x, frame in zip(left, frames):
            ax = f.add_axes([x, base, width, width*(224/416)*11.8/7.35])
            ax.imshow(frame)
            ax.axis("off")
        a = bank["error_imagined_only"][ii].mean()
        b = bank["error_forecast"][ii].mean()
        state = ("Both fingers touch the peg.", "Both fingers lose contact with the peg.")[j]
        f.text(.018, base-.037, f'Tick {p["tick"][q]}    {state}', weight="bold", fontsize=11.3)
        f.text(.018, base-.08, f"Using past observations changes the error from {a:.2f} to {b:.2f} mm.",
               color=TEAL if b < a else ORANGE, fontsize=11.4, weight="bold")
        f.text(.766, base-.037, f'Stacking 2112, call {int(p["call"][src])}', fontsize=10.6)
        f.text(.766, base-.08, "Both fingers touch the block.", fontsize=10.05, color=GRAY)
    f.text(.018, .028, "H100 job 14325324   /   Insertion 2202   /   Each error averages four pairs of alternatives in the simulator.",
           color=GRAY, fontsize=10.55)
    write(f, dest, "praxis-memory-contact")

def timing(root, dest):
    f = plt.figure(figsize=(11.65, 6.75))
    top(f, "How a two-step delay changes a reach",
        "Each curve shows the mean 3D error relative to the same CPU policy on an ordinary arm. The test includes 16 reaches.")
    curves = [
        ("reference", "Uncorrected", GRAY, "-"),
        ("first_plus-native", "Internal video edit", BLUE, "-"),
        ("first_plus-mean", "Mean shift alone", ORANGE, "--"),
        ("advance", "Retimed commands", TEAL, "-"),
        ("full", "Full two-step advance", DARK, ":"),
    ]
    paths = {k: [] for k, *_ in curves}
    seed = []
    for file in sorted((root/"tempo-parts").glob("*-220?.npz")):
        with np.load(file, allow_pickle=False) as z:
            seed.append(int(file.stem.split("-")[-1]))
            for k, *_ in curves:
                j = list(z["labels"]).index(k)
                e = np.linalg.norm(z["response"][j]-z["desired"], axis=-1)*1.e3
                np.testing.assert_allclose(e.mean(), z["scores"][j, 0], atol=1.e-6)
                paths[k].append(e)
    assert len(seed) == 16
    ax = f.add_axes([.075, .182, .492, .505])
    ax.set_xlabel("Control step (15 per second)", labelpad=8)
    ax.set_ylabel("Mean hand error (mm)", labelpad=9)
    ax.set_xticks([1, 5, 9, 13, 17, 21])
    ax.set_xlim(1, 21)
    ax.grid(axis="y", color=GRID, lw=.9)
    for k, label, color, line in curves:
        d = np.stack(paths[k])
        ax.plot(np.arange(1, 22), d.mean(0), lw=2.7, color=color, ls=line, label=label)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, ncols=2, loc="lower left", bbox_to_anchor=(-.1, 1.01),
              fontsize=9.7, columnspacing=1., handlelength=1.8, borderpad=.05)
    ax = f.add_axes([.627, .185, .37, .57])
    ax.axis("off")
    ax.set(xlim=(0., 1.), ylim=(0., 1.))
    ax.text(0., 1.01, "Average over the full reach", fontsize=12.75, weight="bold")
    ax.text(0., .885, "Intervention", color=GRAY)
    ax.text(.979, .885, "Error (mm)", ha="right", color=GRAY)
    for j, (k, label, hue, _) in enumerate(curves):
        y = .777-.13*j
        ax.axhline(y+.073, color=GRID)
        ax.text(0., y, label, color=hue, va="center", fontsize=11.4)
        ax.text(.972, y, f"{np.mean(paths[k]):.2f}", ha="right", color=hue, va="center",
                fontsize=12.6, weight="bold")
    ax.axhline(.197, color=GRID)
    base = np.mean(paths["reference"], axis=1)
    intervention = np.mean(paths["first_plus-native"], axis=1)
    mean, lo, hi = uncertainty(np.array(seed), base-intervention)
    ax.text(.0, .078, f"The internal edit saves {mean:.2f} mm.", color=BLUE, fontsize=11.5, weight="bold")
    ax.text(.0, -.01, f"95% interval from {lo:.2f} to {hi:.2f} mm", color=GRAY, fontsize=10.8)
    f.text(.015, .016, "The mean shift applies a constant displacement to each command. The two-step advance compensates for the full delay.",
           color=GRAY, fontsize=10.3)
    write(f, dest, "praxis-delay-reach")


def decisions(root, dest):
    r = read(root/"retrieval-decisions"/"point-eval.json")
    m = read(root/"retrieval-matrix"/"eval-current.json")
    methods = [
        ("Use the commands directly", r, "nominal", GRAY),
        ("Remember imagined outcomes", r, "imagined_only", MUTED),
        ("Remember observed outcomes", r, "forecast", TEAL),
        ("Estimate a separate response\nfor each axis", m, "axes", BLUE),
        ("Estimate all nine responses", m, "matrix", BLUE),
        ("Use the median response\nacross eight memories", m, "median", BLUE),
    ]
    f = plt.figure(figsize=(11.6, 6.45))
    top(f, "Accurate predictions and useful decisions",
        "Both measures favor smaller values. The robot chooses among eight movements for a requested 6 mm shift.")
    for j, (x, label) in enumerate([(.325, "Prediction error (mm)"), (.683, "Distance lost to the best move (mm)")]):
        ax = f.add_axes([x, .182, .285, .535])
        ax.set_title(label, loc="left", fontsize=11.1, pad=13)
        ax.set(xlim=(0, 16.25 if j == 0 else 1.04), ylim=(-.57, 5.69))
        ax.set_xticks([0, 4, 8, 12, 16] if j == 0 else np.arange(6)/5.)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, lw=.7)
        ax.set_yticks([])
        for h, (caption, data, model, color) in enumerate(methods):
            y = 5-h
            if j == 0:
                ax.text(-1.075, y, caption, transform=ax.get_yaxis_transform(), va="center",
                        color=color if h != 1 else GRAY, fontsize=10.9, weight="bold" if h == 2 else "normal")
            key = "estimate" if not j else ("shift_6_commands" if data is r else "shift_6")
            v = data[key]["all"]["means" if data is r else "mean"][model]
            ax.barh(y, v, height=.38, color=color)
            ax.text(v+(.34 if not j else .024), y, f"{v:.{2 if not j else 3}f}", va="center",
                    color=INK, fontsize=10.95, weight="bold" if h == 2 else "normal")
        ax.axhline(2.5, color=GRID, lw=1.)
    f.text(.018, .056, "The first two memory methods use one previous movement per decision. The blue rows use seven, including six probes.",
           color=GRAY, fontsize=10.65)
    f.text(.018, .015, "Each score gives equal weight to 16 recorded episodes. The simulator restores the same state for every alternative.",
           color=GRAY, fontsize=10.65)
    write(f, dest, "praxis-memory-decisions")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    for plot in (memories, timing, examples, decisions):
        plot(a.root, a.dest)
