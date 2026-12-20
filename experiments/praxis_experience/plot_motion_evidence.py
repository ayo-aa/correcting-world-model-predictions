"""Regenerate the two-view measurement and paired intervention comparisons."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from color_evidence import describe
from image_tracks import project
from motion_evaluation import early_inputs
from plot_results import GRAY, DARK, BLUE, ORANGE, GRID, TEAL, INK, write
from response_data import subset
from sensor_geometry import fingers

STEM = "stack_three_blocks-2003-4"


def example(root, out):
    f = np.load(root/"stereo-examples"/(STEM+".npz"), allow_pickle=False)
    p = dict(np.load(root/"feedback/recordings.npz", allow_pickle=False))
    who = (p["scene"] == 2003) & (p["step"] == 0) & (p["task"] == "stack_three_blocks") & (p["call"] == 4)
    x = subset(p, who)
    assert who.sum() == 1 and x["split"][0] == "pilot" and x["job"][0] == "14322742"
    assert f["tick"] == 93 and f["sampler"] == 2003004
    with np.load(root/"tapes/stack_three_blocks-2003.npz") as tape:
        np.testing.assert_allclose(tape["object_xyz"][105, :2], tape["object_xyz"][93, :2], atol=1.e-6)
        assert str(tape["prompt"]) == "Stack the blocks."
    images = f["observed"][[0, 4]]
    for img, k in zip(images, ("all_now", "all_after"), strict=True):
        np.testing.assert_array_equal(describe(img)[0], x[k][0])
    a, bad, old, valid = early_inputs(x, "screen")
    b, good, estimate, ok = early_inputs(x, "spatial")
    assert valid[0] and ok[0] and bad[0] == 1 and good[0] == 2
    hand = fingers(b["hand"])
    path = project(np.vstack((hand, hand+b["request"][0, 0]/1000.)))
    fig = plt.figure(figsize=(11.2, 7.45))
    fig.text(.015, .982, "The wrist view identifies the block between the fingers", weight="bold", fontsize=17.4, va="top")
    fig.text(.015, .901, "Only a small part of the green block appears in the exterior view at the start.",
             color=GRAY, fontsize=12.2)
    for i, (img, title) in enumerate(zip(images, ("Before the movement", "After 0.8 seconds"), strict=True)):
        left = .095+i*.455
        fig.text(left, .84, title, fontsize=12.3, weight="bold")
        for j, tag in enumerate(["Exterior", "Wrist"]):
            bottom = .481-j*.359
            ax = fig.add_axes([left, bottom, .447, .35])
            ax.set_axis_off()
            ax.imshow(img[:, 416*j:416*(j+1)], interpolation="nearest")
            if i == 0:
                fig.text(.065, bottom+.177, tag, rotation=90, weight="bold", va="center", ha="center",
                         fontsize=12.4, color=DARK)
            if j == 0:
                ax.set_xlim(140., 278.)
                ax.set_ylim(164., 89.7)
                if i == 0:
                    ax.plot(*path.T, color="white", lw=1.75, linestyle=(0, (2, 1)))
                    ax.scatter(*path[0], s=21, color="white")
                rows = x["all_now" if i == 0 else "all_after"][0, 0]
                for index, label, pos in ((1, "Green", (252, 120 if i == 0 else 143)),
                                          (2, "Blue", (165, 133 if i == 0 else 103))):
                    point = rows[index, 1:3]
                    ax.annotate(label, xy=point, xytext=pos, color=INK, fontsize=10.7, ha="center", va="center",
                                bbox=dict(facecolor="white", alpha=.96, edgecolor="none", pad=3.8),
                                arrowprops=dict(arrowstyle="-", lw=1.3, color="white", shrinkB=3.8))
    fig.text(.015, .065, "The white curve traces the proposed fingertip path. The exterior panels show the same crop.",
             fontsize=11, color=GRAY)
    fig.text(.015, .016, f"The blue block rose {x['truth'][0, 2]:.1f} mm. Using both views, the tracker estimated "
             f"{estimate[0, 2]:.1f} mm.", color=DARK, weight="bold", fontsize=11.8)
    write(fig, out, "praxis-stereo-motion")


def comparison(root, out, phase):
    folder = root/"feedback"
    series = [("early-camera", "Learn a 3D offset from ordinary motion"),
              ("one", "Learn a 3D offset"),
              ("one-gain", "Learn how closely the object follows"),
              ("change", "Assign weights to possible outcomes")]
    fig = plt.figure(figsize=(12.2, 5.6))
    fig.text(.012, .978, "Accuracy gains depend on the size of the intervention",
             fontsize=17.7, va="top", weight="bold")
    fig.text(.012, .859, "Positive values show lower error than the grasp and release rule. The bars give paired 95% intervals.",
             fontsize=12.2, color=GRAY)
    built = []
    for menu in ("large", "small"):
        path = folder if menu == "large" else folder/"small"
        control = json.loads((path/phase/"statistics.json").read_text())["effect"]
        fitted = json.loads((folder/"hypotheses"/menu/phase/"statistics.json").read_text())["effect"]
        rows = []
        for key, label in series:
            read = fitted if key == "change" else control
            value = read["fall__minus__"+key]
            assert abs(value["mean"]-(read["fall"]["mean"]-read[key]["mean"])) < 1.e-7
            rows.append([value["mean"], *value["combined"]])
        built.append(np.array(rows))
    low = min(-1., np.floor(np.min(built)))
    high = max(1., np.ceil(np.max(built)))
    width = high-low
    ys = (3.5, 2., 1., 0.)
    labels = ("Large command changes", "Small command changes")
    for j, (title, rows) in enumerate(zip(labels, built, strict=True)):
        ax = fig.add_axes([.36+.33*j, .266, .285, .467])
        ax.set(yticks=[], xlim=(low-.05*width, high+.08*width), ylim=(-.55, 4.05))
        ax.set_title(title, fontsize=12.2, loc="left", pad=13)
        ax.set_xticks(np.arange(low, high+.01, max(1, int(np.ceil(width/6.)))))
        ax.grid(axis="x", color=GRID, lw=.7)
        ax.axvline(0., color=DARK, lw=1.2)
        for y, (mid, lo, hi), (_, label) in zip(ys, rows, series, strict=True):
            ink = TEAL if lo > 0. else ORANGE if hi < 0. else GRAY
            ax.plot([lo, hi], [y, y], lw=3., color=ink, solid_capstyle="round")
            ax.scatter(mid, y, color=ink, s=65, zorder=5)
            ax.annotate(f"{mid:+.2f}", (mid, y), xytext=(0, 9), textcoords="offset points",
                        ha="center", va="bottom", color=ink, weight="bold", fontsize=10.7)
            if j == 0:
                ax.text(-.06, y, label, va="center", ha="right", fontsize=11.2, transform=ax.get_yaxis_transform())
        ax.axhline(2.76, lw=.7, color=GRID)
        ax.set_xlabel("Reduction in error (mm)", labelpad=6)
    fig.text(.012, .775, "What the predictor learns", weight="bold", fontsize=12.2)
    fig.text(.012, .585, "Training on one change per state", color=DARK, fontsize=10.8, weight="bold")
    count = "251 decisions" if phase == "source" else "384 proposals"
    groups = "scene IDs" if phase == "source" else "tasks"
    fig.text(.012, .073, f"We resampled training runs and {groups} independently. Each panel covers the same {count}.",
             color=GRAY, fontsize=10.8)
    fig.text(.012, .022, "Arm and grip errors receive equal weight. The arm shifts 12 mm in the first test and 6 mm in the second.",
             color=GRAY, fontsize=10.8)
    write(fig, out, "praxis-intervention-size-"+phase)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("phase", choices=("source", "held"))
    a = ap.parse_args()
    if a.phase == "source":
        example(a.root, a.output)
    comparison(a.root, a.output, a.phase)
