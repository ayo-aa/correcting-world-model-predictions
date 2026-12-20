"""Plot how image-space gripper geometry changes the incremental value of video."""
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
from plot_results import INK, GRAY, GRID, BLUE, TEAL, write


def render(root,out):
    scores=[json.loads((root/f"reliability-analysis/contents-eval-{i}.json").read_text())["scores"]["all"]
            for i in (0,1)]
    fig=plt.figure(figsize=(11.5,5.65))
    fig.text(.015,.961,"The value of imagined motion depends on the baseline",fontsize=19,weight="bold")
    fig.text(.015,.894,"252 H100 decisions    /    16 episodes    /    Mean object displacement error in the exterior view",color=GRAY,fontsize=12)
    a=fig.add_axes([.372,.215,.445,.582])
    a.set(xlim=(.45,1.50),ylim=(-.6,6.6),yticks=[],xticks=[.5,.7,.9,1.1,1.3,1.5],
          xlabel="Mean displacement error (pixels)")
    a.grid(axis="x",color=GRID,lw=.9)
    a.set_axisbelow(True)
    a.xaxis.labelpad=9
    fig.text(.876,.815,"Main",ha="right",color=GRAY)
    fig.text(.982,.815,"Stricter",ha="right",color=GRAY)
    for x,y,z in (("basic",6,"Current observations and commands"),
                  ("original",5,"Add imagined object tracks"),
                  ("geometry",3.1,"Add projected gripper path to baseline"),
                  ("object",2.1,"Path and imagined object tracks"),
                  ("amount",1.1,"Path and imagined motion size"),
                  ("vector",.1,"Path, motion size and direction")):
        val,lo,hi=scores[0][x]["mean"]
        strict=scores[1][x]["mean"][0]
        color=BLUE if y>=5 else TEAL
        emphasis=x in ("geometry","basic")
        h=.215+.582*(y+.6)/7.2
        fig.text(.346,h,z,ha="right",va="center",fontsize=11.65,weight="bold" if emphasis else "normal",color=INK)
        a.plot([lo,hi],[y+.085]*2,color=color,lw=2)
        a.plot(val,y+.085,"o",color=color,ms=9,mec="white")
        a.plot(strict,y-.16,"D",color=INK,mfc="white",ms=5.1,mew=1.2)
        fig.text(.876,h,f"{val:.3f}",ha="right",va="center",fontsize=12.4,color=color,weight="bold")
        fig.text(.982,h,f"{strict:.3f}",ha="right",va="center",fontsize=12.4,color=GRAY)
    fig.text(.015,.016,"Lines show 95% intervals from resampling eight layouts with both tasks together. Diamonds use a stricter color detector.",fontsize=10.8,color=GRAY)
    write(fig,out,"praxis-motion-geometry")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    render(args.root,args.out)
