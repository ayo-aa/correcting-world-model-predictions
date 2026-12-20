"""Reproduce images of native forecasts and the controlled synthesis comparison."""
from pathlib import Path
import argparse
import json
import matplotlib.pyplot as plt
import numpy as np

from plot_results import INK,GRAY,TEAL,BLUE,GRID,write
from image_tracks import project


def native_frames(root,out):
    """Two training examples chosen to show tracking agreement and disagreement."""
    fig=plt.figure(figsize=(11.1,7.2))
    fig.text(.03,.957,"Object motion in two Praxis forecasts",fontsize=20,fontweight="bold")
    fig.text(.03,.915,"Exterior camera  /  Original H100 recordings  /  Scene 2100  /  0.8 seconds per forecast",
             color=GRAY,fontsize=11)
    examples=[("peg_in_hole_6mm",4,2,"Blue peg",225,122),
              ("stack_three_blocks",6,0,"Red cube",195,140)]
    starts=[.57,.172]
    for row,(task,i,k,label,cx,cy) in enumerate(examples):
        name=f"{task}-2100"
        x=np.load(root/"colors"/"illustrations"/f"{name}-{i}.npz")
        c=np.load(root/"colors"/f"{name}.npz")
        panels=x["observed"][0],x["imagined"][2],x["observed"][2]
        actual=x["object_xyz"][[0,2],0]
        observed=project(actual)
        pred=c["pred"][i,[0,4],0,0,k,1:3]
        dp,dt=(b[1]-b[0] for b in (pred,observed))
        motion=np.linalg.norm(actual[1]-actual[0])*1000
        for n,(image,title) in enumerate(zip(panels,("Observed start","Forecast at 0.8 s","Observed at 0.8 s"))):
            ax=fig.add_axes([.03+.318*n,starts[row],.306,.253])
            ax.imshow(image[:,:416],interpolation="nearest")
            ax.set(xlim=(cx-56,cx+56),ylim=(cy+33,cy-33))
            ax.set_axis_off()
            ax.set_title(title,loc="left",fontsize=11.7,pad=6,color=BLUE if n==1 else INK)
        fig.text(.045,starts[row]-.034,f"{label}   |   Tick {int(x['tick'])}   |   3D movement of {motion:.1f} mm",
                 fontsize=10.5,fontweight="bold")
        fig.text(.476,starts[row]-.034,
                 f"Vertical image shift of {dp[1]:+.1f} px forecast and {dt[1]:+.1f} px measured",fontsize=10.5)
    fig.text(.03,.066,"Positive values mean downward motion in the image. The forecast uses the center of the visible color region.",
             color=GRAY,fontsize=10.3)
    fig.text(.03,.039,"The measured shift uses the projected object center. These training examples illustrate agreement and a missed movement.",
             color=GRAY,fontsize=10.3)
    write(fig,out,"praxis-forecast-pairs")


def continuous(root,out):
    res=json.loads((root/"continuous"/"score"/"results.json").read_text())
    rows=[("prior","Initial layout"),("routine","One routine push"),
          ("adaptive","Routine + chosen push"),("fixed","Routine + fixed push"),
          ("swapped","History from a different surface")]
    n=res["cases"]
    fig=plt.figure(figsize=(11.2,5.6))
    fig.text(.026,.935,"First attempts that reached both new targets",fontsize=18.5,fontweight="bold")
    fig.text(.026,.868,"384 simulated cases  /  64 new layouts  /  Both goals revealed after the robot explored the surface",
             fontsize=11,color=GRAY)
    ax=fig.add_axes([.355,.25,.596,.475])
    y=np.arange(len(rows))[::-1]
    ax.set_xlim(0,1.015)
    ax.set_ylim(-.45,4.45)
    ax.set_yticks(y,[k[1] for k in rows],fontsize=11.5)
    ax.set_xticks(np.linspace(0,1,6),[f"{n}%" for n in range(0,101,20)])
    ax.xaxis.grid(True,color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y",pad=17,colors=INK)
    ax.tick_params(axis="x",pad=7)
    for j,((k,label),pos) in enumerate(zip(rows,y)):
        a,b=[res["performance"][k+s]["joint"] for s in ["_grid","_free"]]
        pf,pg=b/n,a/n
        ax.plot([pg,pf],[pos,pos],c=GRID,linewidth=4,zorder=1)
        ax.scatter(pg,pos,s=83,color=BLUE,marker="s",zorder=3)
        ax.scatter(pf,pos,s=100,color=TEAL,zorder=3)
        ax.text(pg-.023,pos,str(a),color=BLUE,fontsize=11,ha="right",va="center",weight="bold")
        ax.text(pf+.023,pos,str(b),color=TEAL,fontsize=11,ha="left",va="center",weight="bold")
    ax.scatter([],[],s=83,c=BLUE,marker="s",label="Select one of 13 movements")
    ax.scatter([],[],s=100,c=TEAL,label="Allow a new push length")
    ax.legend(loc="lower center",bbox_to_anchor=(.42,1.03),frameon=False,ncol=2,
              columnspacing=2,handletextpad=.45,fontsize=11)
    fig.text(.026,.096,"Labels count cases out of 384. Each goal has a separate first attempt from the same reset state. Success requires",
             fontsize=10.4,color=GRAY)
    fig.text(.026,.055,"an endpoint within 8 mm for 0.25 s and a valid calibration. The predictor observes hand and cube motion in simulation.",
             fontsize=10.4,color=GRAY)
    write(fig,out,"continuous-pushes")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    native_frames(a.root,a.output)
    continuous(a.root,a.output)
