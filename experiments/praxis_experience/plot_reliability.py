"""Scientific figures for the tests of video calibration and action choice."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from plot_results import INK, GRAY, GRID, TEAL, BLUE, ORANGE, MUTED, write
from reliability_capture import TIMES, metrics


def frame(root, out):
    directory = root/"reliability-analysis"
    with np.load(directory/"adjust-eval.npz",allow_pickle=False) as f:
        key = (f["task"]=="peg_in_hole_6mm") & (f["scene"]==2201)
        coefficients = f["combined"][key]
        calls = f["call"][key]
    with np.load(root/"reliability/peg_in_hole_6mm-2201.npz",allow_pickle=False) as f:
        np.testing.assert_array_equal(calls, f["call"])
        audit = {k:f[k] for k in ("loss","movement","persistence","post")}
        reference = json.loads(str(f["info"]))
        assert reference["job"] == "14322742"
    j = TIMES.index(9)
    fig = plt.figure(figsize=(12.,7.25))
    fig.text(.01,.962,"When the correction keeps the current wrist image",size=19,weight="bold")
    fig.text(.01,.91,"H100   /   Insertion, layout 2201   /   Each forecast looks 0.6 seconds ahead",
             color=GRAY,size=12)
    w = .319
    h = w*(224/416)*12./7.25
    cols = [.01,.34,.67]
    for x,label in zip(cols,("Current image selected","Praxis forecast","Actual observation"),strict=True):
        fig.text(x+w/2,.836,label,weight="bold",size=13,ha="center")
    for i,c in enumerate((14,3)):
        with np.load(root/"h100-2201"/f"call_{c:03d}.npz",allow_pickle=False) as f:
            real, forecast = f["observed_canvas"], f["predicted_canvas"]
            tick = f["observed_tick"]
            pred = metrics(real[0],forecast[list(TIMES)],real[list(TIMES)],real[np.array(TIMES)+1])
            for k,v in audit.items():
                np.testing.assert_array_equal(v[c],pred[k])
            move = 1000.*np.linalg.norm(f["object_xyz"][9,0]-f["object_xyz"][0,0])
        assert coefficients[c,j,1] <= .5
        y = .815-h-.423*i
        values = [audit[k][c,j,1] for k in ("persistence","loss")]
        for l,(x,img) in enumerate(zip(cols,(real[0],forecast[9],real[9]),strict=True)):
            ax = fig.add_axes([x,y,w,h])
            ax.imshow(img[:,416:])
            ax.set_axis_off()
            label = f"Error   {values[l]:,.1f}" if l < 2 else f"Peg displacement   {move:.1f} mm"
            fig.text(x+w/2,y-.036,label,size=12,ha="center",color=INK,weight="bold")
        improved = values[0] < values[1]
        label = "lower" if improved else "higher"
        fig.text(.5,y-.086,f"Steps {tick[0]} to {tick[9]}    /    The selected image has {label} pixel error by "
                 f"{abs(values[1]-values[0]):,.1f}.", color=TEAL if improved else ORANGE, ha="center",
                 size=12.6,weight="bold")
    fig.text(.01,y-.158,"Error measures mean squared RGB intensity differences. The peg moves in three dimensions.",
             color=GRAY,size=11)
    write(fig,out,"praxis-wrist-correction")


def selection(root, out):
    folder = root/"feedback/risk/n64/source"
    with np.load(folder/"order-original.npz",allow_pickle=False) as f:
        index = tuple(f["thresholds"]).index(1.)
        groups = f["groups"][:,:,index]
        fields = list(f["fields"])
        x = 100.*groups.mean((0,1))
    original = json.loads((folder/"order-original.json").read_text())
    obs = x[:,fields.index("observed")]
    prob = x[:,fields.index("predicted")]
    ranks = np.arange(1,23)
    fig = plt.figure(figsize=(11.6,6.45))
    fig.text(.01,.946,"Risk depends on which change the robot chooses",weight="bold",size=19)
    fig.text(.01,.885,"251 decisions from insertion and stacking   /   Harm means more than 1 mm of additional goal error",
             size=11.9,color=GRAY)
    ax = fig.add_axes([.072,.205,.866,.48])
    ax.axhline(0,color=GRAY,linewidth=1)
    bias = obs-prob
    ax.bar(ranks,bias,color=np.where(bias>0,ORANGE,BLUE),width=.78)
    ax.grid(axis="y",color=GRID,lw=.8)
    ax.set_axisbelow(True)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlim(.2,22.8)
    ax.set_ylim(-5.7,5.7)
    ax.set_yticks([-4,-2,0,2,4],["−4", "−2", "0", "+2", "+4"])
    ax.set_xticks([1,2,4,6,8,10,12,14,16,18,20,22])
    ax.set_xlabel("Rank by predicted distance to goal   /   1 is the best proposed change",labelpad=11)
    ax.text(.0,1.045,"Observed harm minus predicted harm, percentage points",size=12.4,
            weight="bold",transform=ax.transAxes)
    for x0,label,kind in ((.015,"All 22 changes","all"),(.505,"First choice","win")):
        row=original["stats"][kind]["means"][index]
        fig.text(x0,.802,label+"   ",weight="bold",color=INK,size=12.8)
        fig.text(x0+.171,.802,f"{100*row[1]:.2f}% predicted   /   {100*row[0]:.2f}% observed",
                 color=GRAY,size=11.8)
    for x0,c,label in ((.018,ORANGE,"The model underestimates harm."),(.511,BLUE,"The model overestimates harm.")):
        fig.add_artist(Line2D([x0,x0+.021],[.048,.048],color=c,lw=7,solid_capstyle="butt",transform=fig.transFigure))
        fig.text(x0+.032,.048,label,va="center",size=11.8,color=INK)
    write(fig,out,"praxis-risk-by-rank")


def motion(root, out):
    folder = root/"reliability-analysis"
    stats = [json.loads((folder/f"objects-eval-{i}.json").read_text())["all"]["metrics"] for i in range(2)]
    rows = (("stationary","Predict no object motion"),("praxis","Read motion from Praxis video"),
            ("pixel","Scale by image reliability"),("object","Scale each object separately"),
            ("direct_no_video","Predict from state and commands"),("direct","Add the imagined object tracks"))
    y = np.arange(len(rows))[::-1].astype(float)
    y[:4]+=.6
    fig = plt.figure(figsize=(12.,6.04))
    fig.text(.012,.953,"How accurately the model predicts object motion",weight="bold",size=19)
    fig.text(.012,.893,"252 H100 decisions   /   16 evaluation episodes   /   Mean error in the exterior view, in pixels",
             color=GRAY,size=12)
    ax = fig.add_axes([.36,.211,.473,.565])
    for j,((key,label),p) in enumerate(zip(rows,y,strict=True)):
        row = stats[0][key]["euclidean"]
        alt = stats[1][key]["euclidean"][0]
        c = TEAL if j==5 else BLUE if j in (3,4) else GRAY
        ax.plot([row[1],row[2]],[p,p],lw=2.1,color=c,solid_capstyle="round")
        ax.plot(row[0],p,"o",color=c,ms=9)
        ax.plot(alt,p-.2,"D",mec=INK,mfc="white",ms=5.5,mew=1.2)
        ax.text(-.038,p,label,va="center",ha="right",transform=ax.get_yaxis_transform(),size=12.7,
                weight="bold" if j==5 else "normal",color=c if j==5 else INK)
        ax.text(1.04,p,f"{row[0]:.2f}",color=c,va="center",ha="left",size=13.4,
                transform=ax.get_yaxis_transform(),weight="bold")
        ax.text(1.21,p,f"{alt:.2f}",color=GRAY,va="center",ha="left",size=12.4,
                transform=ax.get_yaxis_transform())
    ax.text(1.075,1.05,"Main",ha="center",size=11,color=GRAY,transform=ax.transAxes)
    ax.text(1.252,1.05,"Stricter",ha="center",size=11,color=GRAY,transform=ax.transAxes)
    ax.axhline(1.8,color=GRID,lw=1)
    ax.set_xlim(.68,2.07)
    ax.set_ylim(-.56,6.09)
    ax.set_xticks(np.arange(.8,2.01,.2))
    ax.set_yticks([])
    ax.set_xlabel("Mean displacement error in pixels",size=11.6,labelpad=10)
    ax.grid(axis="x",color=GRID,lw=.82)
    ax.set_axisbelow(True)
    fig.text(.012,.047,"Circles show the main color detector with 95% intervals over paired layouts. "
             "Diamonds show a stricter detector.",size=11.05,color=GRAY)
    write(fig,out,"praxis-object-motion")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("output",type=Path)
    args = ap.parse_args()
    for draw in (frame,motion,selection):
        draw(args.root,args.output)
