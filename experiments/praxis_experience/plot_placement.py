"""Plot recorded camera frames from one matched closed-loop transfer comparison."""
import argparse
import json
from pathlib import Path
import os

import numpy as np
import matplotlib.pyplot as plt

from loop_plan import trials, sha, SETTINGS_SHA
from plot_results import GRAY, GRID, DARK, TEAL, write


def goal(root, case):
    from praxis_sim.config import from_dict, SimConfig
    from praxis_sim.env import SimEnv
    settings = root/"settings.json"
    assert sha(settings) == SETTINGS_SHA
    cfg = from_dict(SimConfig, json.loads(settings.read_text())["config"])
    cfg.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    cfg.task.name = case.task
    c = cfg.env_config()
    c.render = False
    with SimEnv(c) as env:
        env.reset(case.scene)
        start = env.data.qpos.copy()
        key = env.model.body("red_cube").jntadr[0]
        k = env.model.jnt_qposadr[key]
        xyz = env.task.place_target()
        assert env.task.inside == .08
        return start, k, xyz


def placement(root, out):
    case = trials()[23]
    assert case.task == "cube_in_tray" and case.scene == 13023
    start, k, xyz = goal(root, case)
    f = plt.figure(figsize=(11.8, 7.75))
    f.text(.01, .981, "Both runs lift the cube. One finishes the placement.", weight="bold", fontsize=18.2)
    f.text(.01, .928, "CPU job 14502591, layout 13023. The simulator requires the cube to rest "
           "inside the tray after release.", fontsize=11.4, color=GRAY)
    grid = f.add_gridspec(2, 4, left=.01, right=.984, bottom=.492, top=.858, wspace=.025, hspace=.41)
    plot = f.add_axes([.08, .146, .898, .237])
    plot.grid(axis="y", color=GRID)
    plot.set_axisbelow(True)
    plot.axhline(0., ls="--", color=GRAY, lw=.9)
    colors = (DARK, TEAL)
    labels = ["Original commands", "Calibrated commands"]
    reaches = []
    for j, name in enumerate(("raw", "anchor_active")):
        with np.load(root/"loop"/case.file(name), allow_pickle=False) as x:
            data = json.loads(str(x["summary"]))
            meta = json.loads(str(x["metadata"]))
            assert meta["prompt"] == "Put the red cube in the tray."
            assert bool(data["success"]) == bool(j)
            assert data["ticks"] == [213, 195][j]
            assert set(x["jobs"].astype(str)) == {"14502591"}
            times = np.r_[x["steps"][:, 0], data["ticks"]]
            np.testing.assert_array_equal(times[[4, 6, 8]], [93, 141, 189])
            np.testing.assert_allclose(x["qpos"][0], start, atol=1.e-6, rtol=0.)
            offset = (x["qpos"][:, k:k+3]-xyz)*1000.
            h = offset[:, 2]
            reaches.append(int(np.flatnonzero(h-h[0] >= 50.)[0]))
            if j == 0:
                a = [x[t][0].copy() for t in ("qpos", "inputs", "images", "latent")]
            else:
                for q, old in zip(("qpos", "inputs", "images", "latent"), a):
                    np.testing.assert_array_equal(x[q][0], old)
            txt = "Timed out at step 213" if not j else "Success at step 180"
            f.text(.01, [.869, .655][j], labels[j], fontsize=11.9, weight="bold", color=colors[j])
            f.text(.452, [.869, .655][j], txt, fontsize=11.4, weight="bold", color=colors[j])
            for u, frame in enumerate([4, 6, 8, 9]):
                ax = f.add_subplot(grid[j, u])
                ax.imshow(x["images"][frame, :, 256:])
                ax.set_xticks([])
                ax.set_yticks([])
                ax.spines["bottom"].set_visible(False)
                if j:
                    ax.set_xlabel(f"Step {times[frame]}" if u < 3 else "Final frame",
                                  fontsize=10.7, labelpad=6)
            plot.plot(np.arange(len(h)), h, color=colors[j], lw=2.1, ls="-" if j else "--")
            plot.scatter([times[-1]], h[-1], marker="s" if j else "o", zorder=4, color=colors[j], s=44)
            plot.text(218., h[-1]+(7. if j else 0.), f"{h[-1]:+.1f} mm".replace("-", "−"), color=colors[j],
                      weight="bold", va="center", fontsize=10.5)
            plot.text([129, 79][j], [73, 63][j], labels[j], color=colors[j], weight="bold", fontsize=10.6)
    assert reaches == [137, 77]
    plot.set(xlim=(0, 240), ylim=(-9, 81), yticks=[0, 20, 40, 60, 80],
             xticks=[0, 21, 45, 69, 93, 117, 141, 165, 189, 213], xlabel="Control step")
    plot.set_title("Cube height relative to its resting position in the tray (mm)", loc="left",
                   fontsize=11.6, pad=9)
    f.text(.01, .04, "The calibrated arm reaches a 50 mm lift four seconds earlier. "
           "The two trials end at steps 195 and 213.", fontsize=10.5, color=GRAY)
    f.text(.01, .007, "The frames show the wrist camera at matched times. The last pair shows each "
           "run at its own stopping point.", fontsize=10.5, color=GRAY)
    write(f, out, "praxis-tray-placement")


def bowl(root, out):
    case = trials()[26]
    f = plt.figure(figsize=(11.8, 5.6))
    f.text(.01, .985, "A more accurate arm still loses the placement", fontsize=18.2, weight="bold")
    f.text(.01, .918, "Both runs lift the blue block. The original run succeeds at step 160. "
           "The calibrated run reaches the time limit at step 165.", fontsize=10.6, color=GRAY)
    grid = f.add_gridspec(2, 4, left=.01, right=.984, bottom=.205, top=.79, wspace=.028, hspace=.42)
    for j, name in enumerate(("raw", "anchor_active")):
        with np.load(root/"loop"/case.file(name), allow_pickle=False) as x:
            data = json.loads(str(x["summary"]))
            meta = json.loads(str(x["metadata"]))
            assert meta["prompt"] == "Put the blue block in the bowl."
            assert data["success_tick"] == (160 if not j else None)
            assert set(x["jobs"].astype(str)) == {"14502725"}
            times = np.r_[x["steps"][:, 0], data["ticks"]]
            np.testing.assert_array_equal(times[-4:], [93, 117, 141, 165])
            error = 1000.*np.linalg.norm(x["poses"][:, :2]-x["actual"][:, :2], axis=-1).mean()
            y = [.81, .466][j]
            f.text(.01, y, ["Original commands", "Calibrated commands"][j], weight="bold", fontsize=12.)
            f.text(.345, y, f"Mean command error   {error:.2f} mm", color=GRAY, fontsize=11.)
            f.text(.745, y, f"Peak lift   {data['max_lift_m']*1000.:.1f} mm", color=GRAY, fontsize=11.)
            for i, idx in enumerate(range(-4, 0)):
                ax = f.add_subplot(grid[j, i])
                ax.imshow(x["images"][idx, :, 256:])
                ax.set_xticks([])
                ax.set_yticks([])
                ax.spines["bottom"].set_visible(False)
                if j:
                    ax.set_xlabel(f"Step {times[idx]}", fontsize=10.6, labelpad=8)
    f.text(.01, .04, "The wrist camera shows the same four steps in each run. CPU job 14502725 used "
           "the same initial proposal for both runs.", fontsize=10.4, color=GRAY)
    write(f, out, "praxis-bowl-miss")


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("root", type=Path)
    q.add_argument("dest", type=Path)
    o = q.parse_args()
    placement(o.root, o.dest)
    bowl(o.root, o.dest)
