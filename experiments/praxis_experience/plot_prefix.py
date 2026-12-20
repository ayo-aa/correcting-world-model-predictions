"""Show measured motion and the prior for a single development example."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from plot_results import INK, GRID, GRAY, TEAL, ORANGE, BLUE, DARK, write
from partial_execution import GRID as MENU, sha
from response_data import hand_position, PINCH


def plot(root, out):
    key = "stack_three_blocks-2001"
    with np.load(root/"continuation-views"/(key+"-14.npz"), allow_pickle=False) as f:
        images = dict(f)
    tape = root/"tapes"/(key+".npz")
    archive = root/"continuation-archive"/(key+".npz")
    assert sha(archive) == str(images["result"]) and sha(tape) == str(images["original_source"])
    np.testing.assert_array_equal(images["actions"], MENU)
    assert np.max(images["drift"]) < .1
    with np.load(archive, allow_pickle=False) as test, np.load(tape, allow_pickle=False) as base:
        i = np.flatnonzero(test["call"] == 14).item()
        obj = list(test["objects"]).index("green_block")
        t = int(test["tick"][i])
        assert t == 342
        h = hand_position(np.r_[base["hand"][t], base["finger"][t]])
        assert json.loads(str(base["info"]))["split"] == "pilot"
        xyz = test["positions"][i, :, :, obj]
        contact = test["contacts"][i, :, :, obj]
    op, cl = MENU.index((2, 5)), MENU.index((3, 5))
    np.testing.assert_array_equal(images["pose"][op], images["pose"][cl])
    assert np.all(contact[cl] == 3) and not np.any(contact[op, 1:] & 3)
    height = (xyz[:, :, 2]-xyz[:, :1, 2])*1000.
    arm = images["pose"][cl]
    rule = (arm[:, 2]+PINCH*arm[:, 11]-h[2])*1000.
    steps = np.arange(9, 22)
    f = plt.figure(figsize=(10.65, 7))
    f.text(.01, .982, "The command rule misses a 78.5 mm drop after release", weight="bold",
           fontsize=18., va="top")
    f.text(.01, .909, "Both continuations raise the requested path by 12 mm. Only the finger command changes.",
           color=GRAY, fontsize=11.5)
    frames = [images["original"][2], images["after"][cl, 1], images["after"][op, 1]]
    for j, (name, camera, c) in enumerate(zip(("Step 9   ·   Before the choice", "Step 21   ·   Close the fingers",
                       "Step 21   ·   Open the fingers"), frames, (INK, TEAL, ORANGE), strict=True)):
        left = .01+.337*j
        f.text(left, .837, name, color=c, weight="bold", fontsize=11.4)
        ax = f.add_axes([left, .55, .319, .274])
        ax.imshow(camera[:, 416:], interpolation="nearest")
        ax.axis("off")
    ax = f.add_axes([.086, .153, .61, .314])
    ax.set_title("Change in the green block’s height", loc="left", fontsize=12.2, pad=11)
    ax.grid(axis="y", lw=.7, color=GRID)
    ax.set(xlim=(8.8, 21.45), ylim=(-95., 82.), xticks=[9, 12, 15, 18, 21],
           yticks=[-80, -40, 0, 40, 80], ylabel="Height change (mm)", xlabel="Control step")
    for k, c in ((cl, TEAL), (op, ORANGE)):
        ax.plot(steps, height[k], c=c, lw=2.1, marker="o", ms=3.4, zorder=3)
    for curve in (np.r_[0., rule], np.zeros(len(steps))):
        ax.plot(steps, curve, c=DARK, lw=1.4, ls=(0, (4, 2.6)), zorder=4)
    f.text(.735, .465, "At step 21", weight="bold", fontsize=11.4, color=INK)
    f.text(.735, .397, f"Closed    {height[cl, -1]:+.1f} mm", color=TEAL, weight="bold", fontsize=11.6)
    f.text(.735, .349, f"Rule          {rule[-1]:+.1f} mm", color=DARK, fontsize=10.8)
    f.text(.735, .262, f"Open       {height[op, -1]:+.1f} mm".replace("-", "−"), color=ORANGE,
           weight="bold", fontsize=11.6)
    f.text(.735, .214, "Rule               0.0 mm", color=DARK, fontsize=10.8)
    f.text(.01, .017, "Solid lines show simulated motion. Dashed lines show the command rule. Wrist camera, development layout 2001.",
           fontsize=10.3, color=GRAY)
    write(f, out, "praxis-finger-choice")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("root", type=Path)
    a.add_argument("output", type=Path)
    v = a.parse_args()
    plot(v.root, v.output)
