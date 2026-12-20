"""Plot conditional behavior effects and regenerated camera views with provenance."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from plot_results import BLUE, GRAY, INK, GRID, TEAL, ORANGE, write
from calibration_rollout import sha, filename
from panel_views import EXAMPLES, validate_selection


def attribution(root, dest):
    record = json.loads((root/"cal-attribution"/"attribution.json").read_text())
    assert record["input_sha"] == sha(root/"cal-score-recorded"/"paired.npz")
    fig = plt.figure(figsize=(11.2, 8.5))
    fig.text(.02, .96, "Successes before and after correcting 16 H100 trajectories", weight="bold", size=17)
    fig.text(.02, .919, "Each row uses the same recorded commands in 56 trials with a hidden calibration error.",
             size=12, color=GRAY)
    ax = fig.add_axes([.202, .116, .456, .726])
    ax.set_xlim(-1, 57)
    ax.set_xticks([0, 14, 28, 42, 56])
    ax.set_ylim(18.85, -.5)
    ax.grid(axis="x", color=GRID, lw=.9)
    ax.set_xlabel("Successful replays out of 56", labelpad=7)
    ax.set_yticks([])
    for x, t in zip([.683, .791, .923], ["Before", "After", "Change"], strict=True):
        fig.text(x, .862, t, color=GRAY, weight="bold", ha="center", size=11)
    ax.scatter([], [], fc="white", ec=GRAY, s=60, lw=1.6, label="Uncorrected")
    ax.scatter([], [], c=BLUE, s=51, label="Corrected")
    ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(-.027, 1.), borderaxespad=0.,
              columnspacing=1.3, handletextpad=.25)
    offset = 0.
    for flag, label in ((1, "Originally successful"), (0, "Originally unsuccessful")):
        items = [r for r in record["tapes"] if r["original"] == flag]
        totals = record["shifted"]["anchor_active"]["original_success" if flag else "original_failure"]
        net = totals["after"]-totals["before"]
        fig.text(.02, .842-.726*((offset+.61)/19.35),
                 f"{label}   ·   {len(items)} trajectories   ·   {net:+d} successes across {totals['n']} replays",
                 size=11.55, color=INK, weight="bold", va="center")
        offset += 1.17
        for r in items:
            q = r["methods"]["anchor_active"]
            a, b = q["before"], q["after"]
            name = "Peg" if "peg" in r["task"] else "Stack"
            y = .842-.726*((offset+.5)/19.35)
            fig.text(.02, y, f"{name}  {r['scene']}", va="center", size=11)
            color = TEAL if b > a else (ORANGE if b < a else GRAY)
            ax.plot([a, b], [offset]*2, color=color, lw=2.4, zorder=2)
            ax.scatter(a, offset, fc="white", ec=GRAY, s=66, lw=1.6, zorder=3)
            ax.scatter(b, offset, c=BLUE, s=46 if a != b else 14, zorder=4)
            for x, txt, c in ((.683, a, GRAY), (.791, b, BLUE), (.923, f"{b-a:+d}" if b != a else "0", color)):
                fig.text(x, y, str(txt), va="center", ha="center", color=c, size=11, weight="normal")
            offset += 1.
        offset += .33
    fig.text(.02, .023, "Each trajectory ran under four changes in 14 settings. The controller used two earlier movements from the other task.",
             color=GRAY, size=10.55)
    write(fig, dest, "praxis-replay-recovery")


def breadth(root, dest):
    r = json.loads((root/"cal-score-scripted"/"summary.json").read_text())["results"]
    h = json.loads((root/"cal-score-recorded"/"summary.json").read_text())["results"]
    fig = plt.figure(figsize=(11., 7.9))
    fig.text(.015, .952, "Failures before and after correcting the same commands", size=16.5, weight="bold")
    fig.text(.015, .909, "Each row compares identical commands with and without an estimate from earlier movements.",
             size=11.5, color=GRAY)
    fields = ("base", "reach", "wrist", "mixed", "radial", "normal")
    labels = ("Constant offset", "Reach and turn", "Wrist angle", "Combination", "New curved error", "No error")
    for j, (data, title, subtitle, lim) in enumerate((
            (h, "Recorded H100 commands", "16 trajectories from 2 tasks, 224 replays per row", (0, 200)),
            (r, "Scripted commands", "512 trajectories from 16 other tasks per row", (0, 40)))):
        y = .758-.416*j
        fig.text(.015, y+.066, title, size=13.3, weight="bold")
        fig.text(.015, y+.035, subtitle, size=10.6, color=GRAY)
        ax = fig.add_axes([.22, y-.249, .494, .241])
        ax.set_xlim(-.045*lim[1], lim[1])
        ax.set_ylim(5.5, -.5)
        ax.set_yticks(np.arange(6), labels)
        ax.grid(axis="x", color=GRID, zorder=0)
        ax.set_xlabel("Failures", labelpad=5)
        ax.axhline(3.5, color=GRID, lw=1, linestyle=(0, (3, 4)))
        for x, t in zip([.765, .855, .955], ["Before", "After", "Net wins"], strict=True):
            fig.text(x, y+.003, t, color=GRAY, weight="bold", ha="center", size=10.2)
        for k, fam in enumerate(fields):
            row = data["primary"][fam]
            a, b = [int(row["changes"]["raw"][m]["success"]) for m in ("raw", "anchor_active")]
            delta = b-a
            a, b = row["cases"]-a, row["cases"]-b
            yy = y-.249+.241*(5.5-k)/6.
            color = TEAL if delta > 0 else ORANGE if delta < 0 else GRAY
            ax.plot([a, b], [k, k], color=color, lw=2.4, zorder=2)
            ax.scatter(a, k, ec=GRAY, fc="white", s=72, lw=1.5, zorder=3, clip_on=False)
            ax.scatter(b, k, c=BLUE, s=49 if a != b else 16, zorder=4, clip_on=False)
            for x, text, c in ((.765, a, GRAY), (.855, b, BLUE), (.955, f"{delta:+d}" if delta else 0, color)):
                fig.text(x, yy, str(text), color=c, size=10.7, va="center", ha="center")
    fig.text(.015, .003, "The last two rows test an unfamiliar change and an ordinary arm. Net wins count gains minus losses.",
             color=GRAY, size=10.45)
    write(fig, dest, "praxis-replay-shifts")


def views(root, dest, indices, name, title, ticks=None, cam=0):
    validate_selection(root)
    fig = plt.figure(figsize=(11.2, 1.42+2.8*len(indices)))
    fig.text(.014, .957, title, size=16., weight="bold")
    view = "Wrist camera" if cam else "Exterior camera, enlarged detail"
    fig.text(.014, .907, f"{view}. Each row shows the final step of the same command sequence under three conditions.",
             color=GRAY, size=10.85)
    for x, txt in ((.169, "Original calibration"), (.496, "Hidden error"), (.823, "With correction")):
        fig.text(x, .841, txt, ha="center", weight="bold", size=11.8)
    for j, i in enumerate(indices):
        mode, idx, task, scene, family, _ = EXAMPLES[i]
        file = filename(idx, task, scene)
        with np.load(root/"panel-views"/file, allow_pickle=False) as f:
            assert str(f["source"]) == sha(root/("cal-"+mode)/file)
            assert tuple(f["labels"]) == ("raw", "anchor_active", "oracle")
            assert str(f["family"]) == family and str(f["task"]) == task
            select = -1 if ticks is None else list(f["ticks"]).index(ticks[j])
            tick = int(f["ticks"][select])
            x = f["images"][:, select, cam]
            status = f["score"][:, 0]
            assert np.all(f["score"][status == 1, 1] <= tick)
        y = .538-.376*j
        for k, a in enumerate((2, 0, 1)):
            ax = fig.add_axes([.012+.327*k, y+.012, .316, .266])
            ax.imshow(x[a])
            if cam == 0:
                ax.set_xlim(197, 355)
                ax.set_ylim(201, 112)
            ax.axis("off")
            yes = bool(status[a])
            fig.text(.17+.327*k, y-.020, "Success" if yes else "Failure",
                     color=TEAL if yes else ORANGE, size=11, weight="bold", ha="center")
        label = {"stack_three_blocks":"Three blocks", "peg_in_hole_6mm":"Peg insertion",
                 "block_in_small_bowl":"Small bowl", "stack_small_block":"Small blocks"}[task]
        kind = {"base":"constant offset", "reach":"reach and turn", "mixed":"combined error"}[family]
        fig.text(.5, y-.055, f"{label}    /    layout {scene}    /    {kind}    /    step {tick}", ha="center",
                 color=GRAY, size=10.6)
    write(fig, dest, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--cameras", action="store_true")
    a = parser.parse_args()
    if a.cameras:
        views(a.root, a.dest, [0, 2], "praxis-replay-cameras", "The correction can recover a success or lose one", cam=1)
        views(a.root, a.dest, [3, 4], "praxis-scripted-cameras", "Two outcomes from the same scripted task")
    else:
        attribution(a.root, a.dest)
        breadth(a.root, a.dest)
