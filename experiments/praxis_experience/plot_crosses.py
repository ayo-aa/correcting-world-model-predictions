"""Illustrate independent action and video draws with the corresponding physics."""
from pathlib import Path
import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
from plot_results import INK, GRAY, GRID, TEAL, BLUE, ORANGE, MUTED, DARK, write


def crosses(root, out):
    key = "peg_in_hole_6mm-4012-3.npz"
    with np.load(root/"cross"/key, allow_pickle=False) as h:
        rows, video, cams = h["positions"][:, :, 0], h["imagined"], h["observed"]
        meta = json.loads(str(h["metadata"]))
        np.testing.assert_array_equal(video[0], video[2])
        np.testing.assert_array_equal(video[1], video[3])
        np.testing.assert_array_equal(h["latent_hash"][:2], h["latent_hash"][2:4])
        np.testing.assert_array_equal(h["positions"][0], h["positions"][4])
        assert h["frames"][3] == h["readings"][6] == 21
    q = 1000.*(rows[:4]-rows[0, 0])
    f = plt.figure(figsize=(10.6, 7.65))
    f.text(.01, .992, "One imagined video can accompany two different movements",
           va="top", fontsize=17.5, weight="bold")
    f.text(.01, .932, "Wrist camera at step 21 of 24. Both executions start from the same state.",
           color=GRAY, fontsize=11.8)
    for j, (pic, lab) in enumerate(zip([video[0, 3], cams[0, 6], cams[2, 6]],
                 ["Shared prediction", "Execution A", "Execution B"], strict=True)):
        x = .01+.333*j
        ax = f.add_axes([x, .61, .316, .246])
        ax.imshow(pic[:, 416:], interpolation="nearest")
        ax.set_axis_off()
        f.text(x, .867, lab, color=[INK, BLUE, ORANGE][j], fontsize=12.2, weight="bold")

    ax = f.add_axes([.061, .138, .395, .363])
    ax.set_title("Separation during the movement", fontsize=12.2, loc="left")
    sep = np.linalg.norm(q[0]-q[2], axis=1)
    ax.axvline(21, ymax=.80, lw=1, color=MUTED, ls="--")
    ax.plot(np.arange(25), sep, lw=2.0, color=TEAL)
    ax.scatter([21, 24], sep[[21, 24]], color=TEAL, s=42, zorder=3)
    for t, dx, dy in [(21, -1.6, -3.4), (24, -1.3, -.1)]:
        ax.text(t+dx, sep[t]+dy, f"{sep[t]:.1f} mm", ha="right", color=TEAL, fontsize=10.8, weight="bold")
    ax.set(xlim=(0, 25.3), ylim=(-.25, 21.4), xticks=[0, 6, 12, 18, 21, 24], yticks=[0, 5, 10, 15, 20],
           xlabel="Control step", ylabel="3D gap between positions (mm)")
    ax.tick_params(axis="both", labelsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID)
    ax2 = f.add_axes([.584, .138, .397, .363])
    ax2.set_title("Final peg position in four executions", fontsize=12.2, loc="left")
    pts = q[:, -1][:, [0, 2]]
    for a, b in ((0, 1), (2, 3)):
        ax2.plot(*pts[[a, b]].T, color="#93a4b0", ls="--", lw=1.2)
    for a, b in ((0, 2), (1, 3)):
        ax2.plot(*pts[[a, b]].T, color="#93a4b0", lw=1.2)
    labels = ["A", "A", "B", "B"]
    for j, (x, y) in enumerate(pts):
        color = BLUE if j < 2 else ORANGE
        ax2.scatter(x, y, marker="o" if j%2 == 0 else "s", s=72, color=color, zorder=3)
        ax2.text(x if j != 1 else x+.6, y+(2. if j < 2 else -3.5),
                 f"{labels[j]} · video {1+j%2}", ha="center", fontsize=10.1, color=color, weight="bold")
    ax2.set(xlim=(79, 116), ylim=(73, 104), xticks=[80, 90, 100, 110], yticks=[75, 85, 95, 100],
            xlabel="Change along x (mm)", ylabel="Change in height (mm)")
    ax2.tick_params(axis="both", labelsize=10)
    ax2.set_axisbelow(True)
    ax2.grid(axis="y", color=GRID)
    f.text(.01, .02, "A and B identify action seeds. Circles and squares identify video seeds. "
           "The right panel omits sideways travel.", fontsize=10.1, color=GRAY)
    f.text(.01, -.012, f"CPU job {meta['job']}   •   Insertion layout {meta['scene']}   •   "
           f"After {meta['offset']} commands   •   The repeat reproduced all 24 steps.", fontsize=9.7, color=GRAY)
    write(f, out, "praxis-video-action-draws")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    crosses(args.root, args.out)
