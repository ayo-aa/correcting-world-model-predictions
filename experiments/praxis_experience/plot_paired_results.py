"""Compare recorded observations and forecasts, then verify physical timing effects."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bend_components import inputs
from bend_score import ACTIONS
from plot_results import BLUE, DARK, GRAY, GRID, INK, ORANGE, TEAL, write


def lift(root, out):
    scene = root/"breadth-4012/s0/lift_cube-4012"
    report = json.loads((scene/"summary.json").read_text())
    assert report["success_tick"] == 114 and report["replayed_ticks"] == report["ticks"] == 129
    assert report["job_id"] == "14507557" and report["sampler_offset"] == 0
    with np.load(scene/"call_004.npz") as f:
        assert int(f["seed"]) == 4012004
        idx = np.array([3, 12, 21])
        ticks = f["observed_tick"][idx]
        np.testing.assert_array_equal(ticks, f["pre_step_tick"][idx])
        prediction = f["predicted_canvas"][idx]
        measured = f["observed_canvas"][idx]
        rises = (f["object_xyz"][idx, 0, 2]-f["object_xyz"][0, 0, 2])*1000.
    fig = plt.figure(figsize=(11.8, 8.65))
    fig.text(.01, .971, "What Praxis expected during the lift", fontsize=19, weight="bold")
    fig.text(.01, .929, "Two A6000s   /   Layout 4012   /   One forecast from step 93   /   15 control steps per second",
             fontsize=12, color=GRAY)
    left = .127
    width = .281
    height = width*(224/416)*(11.8/8.65)
    for j, (tick, rise) in enumerate(zip(ticks, rises, strict=True)):
        x = left+j*(width+.009)
        fig.text(x+width/2, .87, f"Step {tick}", size=13, ha="center", weight="bold")
        for i, (view, label, kind) in enumerate(((0, "Forecast", prediction), (0, "Observed", measured),
                                                (1, "Forecast", prediction), (1, "Observed", measured))):
            y = .852-(i+1)*height-.006*i-.046*view
            ax = fig.add_axes([x, y, width, height])
            ax.imshow(kind[j, :, 416*view:416*(view+1)])
            ax.set_axis_off()
            if not j:
                fig.text(left-.012, y+height*.58, ("Outside", "Wrist")[view],
                         ha="right", size=12, weight="bold")
                fig.text(left-.012, y+height*.43, label, ha="right", size=12,
                         color=BLUE if i % 2 == 0 else TEAL)
        fig.text(x+width/2, y-.046, f"Cube rise   {rise:+.1f} mm", ha="center", color=TEAL, size=12, weight="bold")
    write(fig, out, "praxis-a6000-lift")


def timing(root, out):
    groups = ("variable", "consistent")
    titles = ("Larger changes in direction", "Steadier movement")
    rows = list(inputs(root))
    names = ("sham", "first", "mean", "centered", "ordinary_shift", "direct", "inverse")
    labels = ("Scrambled video edit", "Video timing edit", "Mean position change alone",
              "Remainder after removing mean", "Mean shift from arm plan", "Smooth change to arm timing",
              "Advance the arm plan by two steps")
    y = np.arange(len(names))[::-1].astype(float)
    y[:4] += .5
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.65))
    fig.subplots_adjust(left=.30, right=.99, wspace=.15, bottom=.22, top=.71)
    fig.text(.006, .955, "How much each correction reduces arm path error", size=19, weight="bold")
    fig.text(.006, .88, "A two-step delay affects the arm. Positive values mean the hand moves closer to its intended path.",
             color=GRAY, size=12)
    for k, (category, title, ax) in enumerate(zip(groups, titles, axes, strict=True)):
        cases = [(record["key"], errors[0].mean(-1)) for record, _, _, _, errors in rows
                 if record["group"] == "held" and record["category"] == category]
        assert len(cases) == 16
        ids = np.array([int(x[0].rsplit("-", 1)[1]) for x in cases])
        errors = np.stack([x[1] for x in cases])
        effects = errors[:, :1]-errors[:, [ACTIONS.index(n) for n in names]]
        by_layout = np.stack([effects[ids == j].mean(0) for j in sorted(set(ids))])
        assert len(by_layout) == 8
        boot = np.random.default_rng(48172).integers(0, 8, (20000, 8))
        low, high = np.percentile(by_layout[boot].mean(1), [2.5, 97.5], axis=0)
        avg = effects.mean(0)
        ax.axvline(0, color=DARK, lw=1.1)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, linewidth=.75)
        ax.set(yticks=y, yticklabels=labels if k == 0 else [], xlim=(-1.7, 10.6),
               xticks=[0, 2, 4, 6, 8, 10], ylim=(-.55, 7.15))
        ax.tick_params(axis="y", colors=INK, labelsize=11.4)
        ax.set_xlabel("Error reduction (mm)", labelpad=9)
        for i, name in enumerate(names):
            color = GRAY if i == 0 else BLUE if i <= 3 else TEAL
            ax.plot([low[i], high[i]], [y[i]]*2, lw=2., color=color, solid_capstyle="round")
            ax.scatter(avg[i], y[i], marker="o" if i <= 3 else "D", color=color, s=47, zorder=4)
            ax.text(high[i]+.31, y[i], f"{avg[i]:+.2f}", va="center", fontsize=10.5, color=color)
        ax.set_title(title, color=INK, fontsize=12.5, pad=13)
    fig.text(.006, .035, "Each column covers 16 movements. Lines show 95% intervals from resampling eight paired layout IDs.",
             fontsize=11.5, color=GRAY)
    write(fig, out, "praxis-delay-comparison")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    lift(args.root, args.out)
    timing(args.root, args.out)
