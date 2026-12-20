"""Regenerate the paired information and trajectory diagnostics from saved trials."""
from pathlib import Path
import argparse
import json
import numpy as np
import matplotlib.pyplot as plt

from plot_results import INK, DARK, GRAY, GRID, ORANGE, MUTED, TEAL, BLUE, write
from response_trace import NAME


def comparison(root, out):
    trials = json.loads((root/"response-locked/source/results.json").read_text())
    other = json.loads((root/"response-information/results.json").read_text())["forecast"]
    assert trials["n"] == other["n"] == 252 and len(trials["scenes"]) == 8
    f = plt.figure(figsize=(11.8, 5.52))
    f.text(.01, .984, "Does the first surprise help choose the next experiment?",
           weight="bold", fontsize=18.1)
    f.text(.01, .915, "The chart shows how much the adaptive planner reduces prediction error "
           "against each comparison.", color=GRAY, fontsize=11.3)
    methods = ["fixed", "before", "uncertain", "expected"]
    labels = ["Fixed movement", "Plan from initial scene", "Seek widest uncertainty",
              "Assume the forecast is right"]
    for j, sensor in enumerate(["grip", "marker"]):
        ax = f.add_axes([.25+.390*j, .306, .335, .433])
        ax.set_title(["Gripper feedback", "Gripper and ideal 3D tracker"][j], fontsize=12.3, loc="left")
        ax.set(ylim=(-.58, 3.57), xlim=(-.275, 1.19), xticks=[-.2, 0, .2, .4, .6, .8, 1.])
        ax.set_yticks([3, 2, 1, 0], labels if j == 0 else [""]*4, fontsize=10.9)
        ax.tick_params(axis="y", pad=13, colors=INK)
        ax.tick_params(axis="x", labelsize=10, pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, lw=.8)
        ax.axvline(0., color=GRAY, lw=1.3)
        for i, k in enumerate(methods):
            v = (trials["differences"][f"effect/forecast-{sensor}/fixed-to-active"]
                 if i == 0 else other["differences"][f"effect/{sensor}-{k}-to-{sensor}-active"])
            x = v["mean"]
            lo, hi = v["interval"]
            y = 3-i
            c = TEAL if lo > 0 else ORANGE if hi < 0 else DARK
            ax.plot([lo, hi], [y, y], color=c, lw=2.5, solid_capstyle="round")
            ax.scatter([x], [y], color=c, s=70, marker="D" if i == 3 else "o", zorder=4)
            ax.text(hi+.052, y, f"{x:+.3f}".replace("-", "−"), fontsize=10.8,
                    va="center", color=c, weight="bold" if i == 3 else "normal")
    f.text(.617, .185, "Reduction in action effect error (mm)", ha="center", fontsize=11.4)
    f.text(.01, .085, "Each dot shows a paired difference over the same 252 decisions. "
           "Positive values favor the adaptive planner.", color=GRAY, fontsize=10.4)
    f.text(.01, .035, "The lines show 95% bootstrap intervals across eight scene IDs, with insertion "
           "and stacking paired.", color=GRAY, fontsize=10.4)
    write(f, out, "praxis-first-surprise")


def trace(root, out):
    sampling = json.loads((root/"response-impact/influence.json").read_text())
    with np.load(root/"trace"/NAME) as z:
        y = np.linalg.norm(z["traces"][:, :, :3]-z["start"], axis=2)*1000.
        job, tick = str(z["job"]), int(z["tick"])
    flag = sampling["fail_step"]
    np.testing.assert_allclose(y[3, flag-1], sampling["stop_distance"])
    np.testing.assert_allclose(y[3, -1], sampling["final_distance"])
    f = plt.figure(figsize=(11.8, 5.6))
    f.text(.01, .974, "One failed action accounts for most of the decision error", weight="bold", fontsize=18.1)
    f.text(.01, .91, f"Insertion layout 2200, starting at step {tick}. Every line begins at the same position.",
           color=GRAY, fontsize=11.4)
    a = f.add_axes([.08, .264, .388, .477])
    a.set_title("Object displacement (mm)", fontsize=12.2, loc="left")
    a.set(xlim=(-.15, 12.6), ylim=(-42, 1550), xticks=[0, 2, 4, 6, 8, 10, 12],
          yticks=[0, 300, 600, 900, 1200, 1500], xlabel="Steps since the command")
    a.grid(axis="y", color=GRID)
    a.set_axisbelow(True)
    for j, c in [(0, GRAY), (2, BLUE), (3, ORANGE)]:
        a.plot(np.arange(13), np.r_[0., y[j]], lw=2.4, color=c, marker="o", ms=3)
    np.testing.assert_allclose(y[0], y[1], atol=.01)
    a.scatter([flag], [y[3, flag-1]], marker="D", s=53, color=ORANGE, zorder=4)
    a.text(11.55, 1442, "Full closure + 12 mm lower", color=ORANGE,
           fontsize=10.4, weight="bold", ha="right")
    a.annotate("First failure", xy=(flag, y[3, flag-1]), xytext=(5., 807),
               ha="center", color=ORANGE, fontsize=10.4,
               arrowprops=dict(arrowstyle="-", color=ORANGE))
    a.text(11.96, 323, "Full closure", color=BLUE, ha="right", weight="bold", fontsize=10.1)
    a.text(.2, 77, "Original or 12 mm lower", color=GRAY, fontsize=10.1)
    b = f.add_axes([.668, .264, .302, .477])
    b.set_title("Extra distance to goal (mm)", loc="left", fontsize=12.2)
    b.set(xlim=(0., 6.3), ylim=(-.7, 2.8), xticks=[0, 1, 2, 3, 4, 5, 6])
    b.set_yticks([2, 1, 0], ["Both observations", "First observation only", "Simple hand rule"],
                 fontsize=10.4)
    b.tick_params(axis="y", pad=9, colors=INK)
    b.set_axisbelow(True)
    b.grid(axis="x", color=GRID)
    for i, label in enumerate(("forecast-grip-active", "forecast-grip-one", "direct")):
        row = sampling["methods"][label]
        left, right = row["stop"], row["raw"]
        h = 2-i
        b.plot([left, right], [h]*2, lw=2, color=MUTED)
        b.scatter([left], [h], marker="s", color=BLUE, s=55, zorder=4)
        b.scatter([right], [h], marker="o", color=ORANGE, s=58, zorder=4)
        b.text(left-.19, h, f"{left:.2f}", va="center", ha="right", fontsize=10.4, color=BLUE)
        b.text(right+.18, h, f"{right:.2f}", va="center", ha="left", fontsize=10.4, color=ORANGE)
    b.text(1.1, 2.5, "At failure", color=BLUE, fontsize=10.3, weight="bold")
    b.text(4.12, 2.5, "At step 12", color=ORANGE, fontsize=10.3, weight="bold")
    b.set_xlabel("Mean over 252 decisions")
    f.text(.01, .073, "The full score uses the position at step 12. The sensitivity check stops "
           "at the first failure flag.", color=GRAY, fontsize=10.3)
    f.text(.01, .026, f"CPU job {job} reproduces the failure. The controller sees only the gripper "
           "readings during both experiments.", color=GRAY, fontsize=10.3)
    write(f, out, "praxis-contact-failure")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    comparison(args.root, args.out)
    trace(args.root, args.out)
