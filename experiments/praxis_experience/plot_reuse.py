"""Show measured trajectories and the independent forecast and control outcomes."""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from plot_results import INK, GRAY, GRID, TEAL, BLUE, ORANGE, write
from loop_plan import sha


def compare(root,out):
    j=json.loads((root/"reuse/source-8.json").read_text())
    assert j["units"]==["peg_in_hole_6mm","stack_three_blocks"]
    results=j["stats"]["action"]
    rows=[("prior","Plan without a reading",ORANGE),
          ("borrowed","Use an earlier case",GRAY),
          ("copy","Repeat the first outcome",INK),
          ("measured","Use the whole reading",BLUE),
          ("learned","Learn how much to use",TEAL),
          ("learned-no-video","Omit imagined motion",GRAY),
          ("measured-gate","Simple grip rule",INK),
          ("exact","Exact position supplied",GRAY)]
    fig=plt.figure(figsize=(11.8,6.4))
    fig.text(.013,.946,"Forecasting a new action and generating one for a goal",size=18,weight="bold")
    fig.text(.013,.88,"Sixteen reachable goals from eight decisions   /   Two tasks with equal weight   /   Lower is better",size=12,color=GRAY)
    gs=fig.add_gridspec(1,3,left=.275,right=.992,top=.68,bottom=.226,wspace=.16)
    for j,(label,metric,xmax,ticks,unit) in enumerate([
            ("Forecast error","forecast",3.94,[0,1,2,3],"Supplied action, pixels"),
            ("Goal error","pixel",4.33,[0,1,2,3],"New action, pixels"),
            ("Physical distance","physical",18.8,[0,5,10,15],"New action, mm")]):
        ax=fig.add_subplot(gs[0,j])
        ax.set_title(label,loc="left",size=13.2,pad=29)
        ax.text(0,1.045,unit,transform=ax.transAxes,color=GRAY,size=10.5)
        ax.set_xlim(0,xmax)
        ax.set_ylim(7.65,-.65)
        ax.set_yticks(range(len(rows)),[x[1] for x in rows] if not j else [""]*len(rows))
        ax.tick_params(axis="y",pad=14)
        ax.set_xticks(ticks)
        ax.grid(axis="x",color=GRID,lw=.8)
        ax.set_axisbelow(True)
        for y,(key,label,col) in enumerate(rows):
            z=results[key][metric]["mean"]
            ax.barh(y,z,height=.36,color=col)
            ax.text(z+.038*xmax,y,f"{z:.2f}",va="center",ha="left",color=col,
                    weight="bold" if key in ("measured-gate","learned","prior") else "normal",size=10.65)
    fig.text(.013,.121,"The first column scores a forecast for a supplied command. The other columns score commands the planner generates.",color=GRAY,size=10.85)
    fig.text(.013,.058,"The last row gives the planner the exact projected position after the first attempt. Other methods use sensors.",color=GRAY,size=10.75)
    write(fig,out,"praxis-feedback-actions")


def grasp(root,out):
    name="stack_three_blocks-4012-4.npz"
    view=root/"view-goals"/name
    original=root/"cross"/name
    request=root/"reuse/source"/name
    result=root/"tested-source"/name
    with np.load(view,allow_pickle=False) as f, np.load(result,allow_pickle=False) as a:
        if str(f["source"])!=sha(original) or str(f["requested"])!=sha(request) or str(f["simulation"])!=sha(result):
            raise ValueError("Wrong render")
        frames=f["frames"][0]
        names=list(f["methods"])
        positions=a["positions"][0]
        np.testing.assert_array_equal(f["times"],[3,9,15])
    with np.load(original,allow_pickle=False) as g, np.load(request,allow_pickle=False) as b:
        ref, target=b["pair"][0]
        reference=g["observed"][target,[0,2,4]]
        np.testing.assert_array_equal(frames[0],g["observed"][ref,[0,2,4]])
        records=list(b["methods"])
        index=list(g["objects"]).index("green_block")
        desired=g["positions"][target,15,index]
        commands=b["paths"][0,:,-1,12]
        distances=1000.*np.linalg.norm(positions[:,-1,index]-desired,axis=-1)
    fig=plt.figure(figsize=(12.2,9.6))
    fig.text(.014,.962,"The green block falls when the planner loosens its grip",weight="bold",size=19.5)
    fig.text(.014,.918,"Wrist camera   /   Stacking, layout 4012   /   Five replays of one second from the same starting state",
             color=GRAY,size=12.1)
    gs=fig.add_gridspec(5,3,top=.837,bottom=.115,left=.195,right=.813,wspace=.038,hspace=.071)
    labels=[(None,"Target","Reference",GRAY),("repeat","First attempt","Praxis",INK),
            ("prior","Planner","No reading",ORANGE),("learned","Planner","Learned update",TEAL),
            ("measured-gate","Planner","Simple rule",INK)]
    for j,(k,title,sub,col) in enumerate(labels):
        z=reference if k is None else frames[names.index(k)]
        for c,t in enumerate((.2,.6,1.)):
            ax=fig.add_subplot(gs[j,c])
            ax.imshow(z[c,:,416:],interpolation="nearest")
            ax.axis("off")
            if not j:
                ax.set_title(f"{t:.1f} seconds",size=12.5,pad=9)
            if c==1:
                y=np.mean([ax.get_position().ymin,ax.get_position().ymax])
        fig.text(.016,y+.014,title,va="center",weight="bold",color=col,size=12.6)
        fig.text(.016,y-.016,sub,va="center",size=11.6,color=col)
        if k is not None:
            i=records.index(k)
            fig.text(.843,y+.016,f"{distances[i]:.2f} mm",weight="bold",color=col,size=12.8,va="center")
            fig.text(.843,y-.014,f"Grip {commands[i]:.3f}",color=col,size=11,va="center")
        else:
            fig.text(.843,y,"Target",color=GRAY,size=11.6,va="center")
    fig.text(.843,.851,"Final error",weight="bold",size=12.3)
    fig.text(.014,.067,"The last column reports the distance from the green block to its target after one second.",size=11.1,color=GRAY)
    fig.text(.014,.031,"Grip gives the final commanded closure on a scale from 0 (open) to 1 (closed).",size=11.1,color=GRAY)
    write(fig,out,"praxis-green-block-goal")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("root","out"):
        ap.add_argument(key,type=Path)
    a=ap.parse_args()
    for f in (compare,grasp):
        f(a.root,a.out)
