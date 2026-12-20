"""Show the first complete paired transfer and uncertainty over contact history."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from loop_plan import trials, sha, SETTINGS_SHA
from plot_results import BLUE, GRAY, DARK, TEAL, MUTED, ORANGE, INK, GRID, write
from plot_memory import top, read


def first_result(root, dest):
    case = trials()[9]
    with np.load(root/"loop"/case.file("raw")) as r, np.load(root/"loop"/case.file("anchor_active")) as a:
        for k in ("poses", "images", "latent", "inputs", "qpos", "qvel"):
            width = 21 if k == "poses" else 1
            np.testing.assert_array_equal(r[k][:width], a[k][:width])
        assert str(a["inputs"][1]) != str(r["inputs"][1])
        f = plt.figure(figsize=(11.8, 6.9))
        top(f, "One paired trial with fresh camera feedback",
            "Praxis receives the instruction “Pick up the blue block.” Both trials begin with the same images and first proposal.")
        grid = f.add_gridspec(2, 4, left=.02, right=.987, top=.754, bottom=.23, wspace=.035, hspace=.48)
        titles = ("Wrist at 3.0 s", "Wrist at 4.6 s", "Wrist at 6.2 s", "Wrist at 7.8 s")
        for j, (record, label, hue) in enumerate([(r, "Original commands", DARK),
                                                (a, "Correction from stacking", TEAL)]):
            meta = json.loads(str(record["metadata"]))
            assert meta["prompt"] == "Pick up the blue block."
            assert set(record["jobs"].astype(str)) == {"14502590"}
            summary = json.loads(str(record["summary"]))
            np.testing.assert_array_equal(np.r_[record["steps"][:, 0], summary["ticks"]], [0, 21, 45, 69, 93, 117])
            e = np.linalg.norm(record["actual"][:, :3]-record["poses"][:, :3], axis=-1)*1000.
            h = 1000.*summary["max_lift_m"]
            pos = .77-.31*j
            f.text(.02, pos, label, fontsize=12.25, color=hue, weight="bold")
            f.text(.35, pos, f"Mean command error    {e.mean():.2f} mm", color=GRAY, fontsize=11.2)
            f.text(.727, pos, f"Peak lift    {h:.1f} mm", color=hue, fontsize=12.3, weight="bold")
            for k, index in enumerate([2, 3, 4, 5]):
                ax = f.add_subplot(grid[j, k])
                ax.imshow(record["images"][index, :, 256:])
                ax.set_xticks([])
                ax.set_yticks([])
                ax.spines["bottom"].set_visible(False)
                if j == 1:
                    ax.set_xlabel(titles[k], labelpad=8, weight="bold")
        f.text(.02, .1, "The simulator requires a 50 mm lift for 0.25 s. The corrected trial first meets the full condition at step 111.",
               fontsize=11.3, color=DARK)
        f.text(.02, .041, "CPU job 14502590   /   Layout 13009   /   Both trials use the same reach-dependent distortion and 117 control steps.",
               fontsize=10.7, color=GRAY)
        assert int(json.loads(str(a["summary"]))["success_tick"]) == 111
    assert sha(root/"settings.json") == SETTINGS_SHA
    cfg = read(root/"settings.json")["config"]["task"]
    assert cfg["hold_s"] == .25 and cfg["lift_height"] == .05
    write(f, dest, "praxis-blue-block")


def distribution(root, dest):
    q = read(root/"distributions"/"eval.json")["full"]
    f = plt.figure(figsize=(11.5, 6.5))
    top(f, "The same eight memories can support different decisions",
        "The robot chooses among 26 movements for new goals in random directions. Smaller distances indicate better choices.")
    items = [("all", "All decisions"), ("mixed", "Some memories"), ("held", "All eight memories"),
             ("free", "None of the eight")]
    ax = f.add_axes([.285, .195, .69, .548])
    ax.set_xlim(0, 3.55)
    ax.set_xticks(np.arange(0., 3.51, .5))
    ax.set_ylim(-.7, 3.58)
    ax.set_yticks([])
    ax.grid(axis="x", color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    for j, (k, name) in enumerate(items):
        d = q[k]
        y = 3-j
        ax.text(-.38, y+.11, name, transform=ax.get_yaxis_transform(), va="center",
                weight="bold", color=DARK, fontsize=11.7)
        ax.text(-.38, y-.16, f'{d["n"]} decisions', transform=ax.get_yaxis_transform(),
                va="center", color=GRAY, fontsize=10.6)
        for l, (key, lab, hue) in enumerate([("mean", "Average movement", BLUE),
                                             ("risk", "Average distance to goal", TEAL),
                                             ("command", "Commands alone", GRAY)]):
            v = d[key]["mean"]
            pos = y+.24-l*.24
            ax.barh(pos, v, height=.177, color=hue, label=lab if j == 0 else None)
            ax.text(v+.041, pos, f"{v:.2f}", va="center", fontsize=10.6, color=hue, weight="bold")
    ax.axhline(2.51, lw=1., color=GRID)
    ax.set_xlabel("Distance lost to the best movement (mm)", labelpad=8)
    ax.legend(loc="lower left", bbox_to_anchor=(-.01, 1.0), ncols=3, columnspacing=1.35,
              fontsize=10.6, handletextpad=.5, handlelength=1.4, frameon=False)
    f.text(.022, .775, "Two-finger contact", color=INK, fontsize=11.65, weight="bold")
    f.text(.022, .042, "The groups describe how often both fingers touched the selected object after 0.8 s in the eight earlier movements.",
           color=GRAY, fontsize=10.9)
    write(f, dest, "praxis-choice-uncertainty")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    first_result(a.root, a.dest)
    distribution(a.root, a.dest)
