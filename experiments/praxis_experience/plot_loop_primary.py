"""Show task outcomes for each paired scene and the same-command comparison."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from loop_plan import NEW_TASKS, trials, sha
from plot_results import BLUE, DARK, GRAY, GRID, INK, TEAL, write

DISPLAY = ("Lift cube", "Cube on plate", "Block in bowl", "Block out of bowl", "Move block",
           "Stack two blocks", "Press button", "Cube in tray", "Cube on color", "Pick color block",
           "Color block in bowl", "Stack color blocks", "Block in small bowl", "Cube on small plate",
           "Stack small block", "Two blocks in bowl")
RED = "#aa3027"
STATUS = {(0, 0): ("Both fail", GRAY), (0, 1): ("Gain", TEAL),
          (1, 1): ("Both succeed", DARK), (1, 0): ("Loss", RED)}


def panel(root, out):
    cases = json.loads((root/"loop-score/matched.json").read_text())["episodes"]
    assert [c["task"] for c in cases] == list(NEW_TASKS)*2
    by_task = []
    for j, label in enumerate(DISPLAY):
        pair = sorted((cases[j], cases[j+16]), key=lambda z: z["calibration"])
        assert "peg" in pair[0]["calibration"] and "stack" in pair[1]["calibration"]
        values = [tuple(x["success"]) for x in pair]
        rates = np.array([[x["values"][k]["raw"] for k in ("raw", "anchor_active")] for x in pair])
        by_task.append((label, values, rates.mean(0)))
    by_task.sort(key=lambda z: (min([(0, 1), (1, 0), (1, 1), (0, 0)].index(v) for v in z[1]), z[0]))
    fig = plt.figure(figsize=(11.5, 7.9))
    fig.text(.012, .966, "Arm calibration across 16 tasks", fontsize=20, weight="bold")
    fig.text(.012, .912, "Each task uses two layouts. The arm has a simulated positioning error in every trial.",
             color=GRAY, size=12)
    ax = fig.add_axes([.012, .134, .525, .68])
    ax.set(xlim=(0., 1.), ylim=(-.55, 15.55))
    ax.set_axis_off()
    right = fig.add_axes([.59, .134, .39, .68])
    right.set(xlim=(0., 17.), ylim=ax.get_ylim(), yticks=[], xticks=[0, 4, 8, 12, 16])
    right.grid(axis="x", color=GRID, lw=.7)
    right.set_axisbelow(True)
    right.set_title("Mean error on the same commands (mm)", fontsize=12, pad=18)
    for u, title in ((0., "Task"), (.57, "From insertion"), (.866, "From stacking")):
        ax.text(u, 16.04, title, weight="bold", size=11.6, ha="left" if u == 0. else "center")
    for i, (label, states, values) in enumerate(by_task):
        y = 15-i
        ax.text(0., y, label, va="center", size=12)
        for j, result in enumerate(states):
            name, color = STATUS[result]
            ax.text((.57, .866)[j], y, name, ha="center", va="center", color=color,
                    weight="bold" if result[0] != result[1] else "normal", size=11.5)
        left, after = values
        if left > 17.:
            right.set_xlim(0., left+1.)
        right.plot([after, left], [y, y], lw=1.8, color="#9daebf", zorder=1)
        right.scatter(left, y, s=51, color="white", edgecolor=BLUE, lw=1.65, zorder=3)
        right.scatter(after, y, s=45, color=TEAL, zorder=4)
        if i in (3, 5, 11):
            for a in (ax, right):
                a.axhline(y-.5, color=GRID, lw=.8)
    fig.text(.012, .042, "Columns identify the earlier calibration task.", size=11.5, color=GRAY)
    fig.text(.60, .042, "○  Original", size=12, color=BLUE, weight="bold")
    fig.text(.80, .042, "●  Calibrated", size=12, color=TEAL, weight="bold")
    write(fig, out, "praxis-calibration-16-tasks")


def examples(root, out):
    cases = json.loads((root/"loop-score/matched.json").read_text())["episodes"]
    fig = plt.figure(figsize=(12.3, 7.6))
    fig.text(.01, .97, "Two cases where the outcome changed", size=19, weight="bold")
    fig.text(.01, .913, "The paired runs start in the same scene. Each robot receives fresh camera observations as it moves.",
             color=GRAY, size=12)
    for x, title in ((.305, "Original commands"), (.762, "After calibration")):
        fig.text(x, .853, title, ha="center", size=13, weight="bold")
    for line, (key, step, label) in enumerate(((0, 141, "Lift the red cube"), (19, 189, "Remove the red block from the bowl"))):
        c = trials()[key]
        y = .745-.395*line
        fig.text(.01, y+.048, f"{label}    /    Step {step}", size=12.6, color=INK, weight="bold")
        for j, kind in enumerate(("raw", "anchor_active")):
            src = root/"loop"/c.file(kind)
            assert cases[key]["digests"][j] == sha(src)
            with np.load(src) as f:
                frame = f["images"][np.flatnonzero(f["steps"][:, 0] == step).item()]
                success = json.loads(str(f["summary"]))["success"]
                assert bool(success) == bool(cases[key]["success"][j])
            for cam, view in enumerate(np.split(frame, 2, axis=1)):
                ax = fig.add_axes([.079+j*.457+cam*.223, y-.172, .217, .217*12.3/7.6*144/256])
                ax.imshow(view)
                ax.set_axis_off()
            x = .301+j*.457
            fig.text(x, y-.213, "Outside camera             Wrist camera", size=11.1, ha="center", color=GRAY)
            fig.text(x, y-.26, "Episode succeeded" if success else "Episode failed",
                     size=12, color=TEAL if success else RED, ha="center", weight="bold")
    write(fig, out, "praxis-calibration-outcomes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    panel(a.root, a.out)
    examples(a.root, a.out)
