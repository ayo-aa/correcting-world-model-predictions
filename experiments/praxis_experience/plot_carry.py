"""Plot the replay and continuous history comparisons and early reliability."""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from plot_results import INK, GRAY, GRID, TEAL, BLUE, ORANGE, MUTED, write


def axes(ax, title, ticks, xlim):
    ax.set_title(title, loc="left", fontsize=13, pad=16)
    ax.set_xlim(*xlim)
    ax.grid(axis="x", color=GRID, lw=.9)
    ax.set_axisbelow(True)
    ax.set_xticks(ticks)


def history(root, out):
    data=json.loads((root/"carry/matched.json").read_text())
    later=json.loads((root/"carry/eval.json").read_text())
    if data["protocol"]!=later["protocol"] or data["camera"]["saved"]["use"]!=957 or later["n"]!=236:
        raise ValueError("Unverified selection of decisions")
    fig=plt.figure(figsize=(11.55,7.05))
    fig.text(.015,.95,"The first error helps after a reset and hurts at the next decision",size=17.8,weight="bold")
    fig.text(.015,.889,"Error in predicted object centers at one second   /   Exterior camera, pixels   /   Lower is better",
             size=11.9,color=GRAY)
    fig.text(.015,.806,"A    Applying the same correction to another movement",size=13.4,weight="bold")
    ax=fig.add_axes([.262,.565,.695,.182])
    ax.set_xlim(0,2.31)
    ax.set_xticks(np.arange(0,2.1,.5))
    ax.set_ylim(-.65,1.65)
    ax.set_yticks([1,0],["Same starting state","Next decision"])
    ax.tick_params(axis="y",pad=15)
    ax.grid(axis="x",color=GRID,lw=.9)
    ax.set_axisbelow(True)
    for j,i in enumerate([0,2]):
        x,y=data["body"]["none"][i],data["body"]["same"][i]
        c=TEAL if x>y else ORANGE
        ax.plot([x,y],[1-j]*2,lw=2.85,color=c)
        ax.plot(x,1-j,"o",mfc="white",mec=INK,mew=1.9,ms=9)
        ax.plot(y,1-j,"o",color=c,ms=10)
        for s,label,color,sign in ((x,f"{x:.3f}",INK,1 if x>y else -1),
                                   (y,f"{y:.3f}",c,-1 if x>y else 1)):
            ax.text(s+sign*.054,1-j,label,ha="left" if sign==1 else "right",va="center",
                    color=color,weight="bold",fontsize=11.8)
    fig.text(.015,.473,"Open circles show the original forecast. Filled circles include the earlier error. Both rows use the same 957 pairs.",size=10.65,color=GRAY)
    fig.text(.015,.394,"B    Effect of using history at the next decision in 16 separate episodes",size=13.4,weight="bold")
    ax=fig.add_axes([.262,.092,.695,.254])
    r=later["metrics"]
    ax.set_xlim(-.137,.676)
    ax.set_ylim(-.62,4.62)
    ax.set_xticks([-.1,0,.1,.2,.3,.4,.5,.6],["−0.1","0","+0.1","+0.2","+0.3","+0.4","+0.5","+0.6"])
    ax.grid(axis="x",color=GRID,lw=.9)
    ax.set_axisbelow(True)
    ax.axvline(0,color=INK,lw=1.4)
    labels=["Same correction","Fit a new multiplier","Use the new hand path","Previous motion alone","Previous forecast alone"]
    ax.set_yticks([4,3,2,1,0],labels)
    ax.tick_params(axis="y",pad=15)
    for j,key in enumerate(["fixed","fitted","residual","motion","forecast"]):
        x,a,b=r[key+"__minus__prior"]["error"]
        y=4-j
        col=TEAL if b<0 else (ORANGE if a>0 else BLUE)
        ax.plot([a,b],[y,y],color=col,lw=2.6)
        ax.plot(x,y,"o",color=col,ms=8)
        ax.text(b+.014,y,f"{x:+.3f}".replace("-","−"),va="center",color=col,weight="bold",fontsize=10.6)
    fig.text(.015,.0,"Lines show 95% intervals from resampling eight layouts, keeping the two tasks together. Negative changes favor using history.",size=10.4,color=GRAY)
    write(fig,out,"praxis-correction-timing")


def video(root,out):
    d=json.loads((root/"reliability-analysis/latent.json").read_text())["statistics"]
    fig=plt.figure(figsize=(11.3,5.95))
    fig.text(.015,.94,"Early video error and eventual failure across 88 Praxis runs",size=18,weight="bold")
    fig.text(.015,.868,"Each group contains 11 episodes per task, ordered by the error in the first three predictions.",size=11.8,color=GRAY)
    grid=fig.add_gridspec(1,2,left=.076,right=.98,bottom=.217,top=.688,wspace=.3)
    for j,key in enumerate(("rgb","loss_both")):
        ax=fig.add_subplot(grid[0,j])
        ax.set_title(("Image pixels","Re-encoded video")[j],loc="left",fontsize=13.8,pad=22)
        x,a,b=d[key]["auc"],*d[key]["interval"]
        ax.text(0,1.026,f"Failure ranking   {x:.2f}    (95% interval {a:.2f} to {b:.2f})",
                transform=ax.transAxes,size=10.9,color=GRAY)
        z=np.array(d[key]["quartiles"])
        assert z.shape==(2,4) and np.array_equal(z.sum(1),[20,36])
        ax.set_axisbelow(True)
        ax.grid(axis="y",color=GRID,lw=.9)
        ax.set_ylim(0,12.3)
        ax.set_xlim(-.55,3.55)
        ax.set_yticks([0,3,6,9,11])
        ax.set_xticks(range(4),["Lowest","Second","Third","Highest"])
        ax.tick_params(pad=8)
        if not j:
            ax.set_ylabel("Failures among 11 episodes",labelpad=10)
        for i,(color,label) in enumerate(((BLUE,"Insertion"),(TEAL,"Stacking"))):
            x=np.arange(4)+(-.194 if not i else .194)
            bars=ax.bar(x,z[i],width=.34,color=color,label=label)
            ax.bar_label(bars,padding=3,fontsize=11.3,color=color,weight="bold")
        if j:
            ax.legend(ncol=2,loc="upper right",bbox_to_anchor=(1.03,1.37),frameon=False,columnspacing=1.)
    fig.text(.015,.101,"A ranking score of 0.50 means failures and successes are equally likely to receive the larger error within a task.",size=10.8,color=GRAY)
    fig.text(.015,.044,"The intervals come from resampling 44 layouts, keeping both tasks together.",size=10.8,color=GRAY)
    write(fig,out,"praxis-early-forecast")


def coverage(root,out):
    fig=plt.figure(figsize=(11.45,5.8))
    fig.text(.015,.95,"Increasing the share of targeted practice can hurt later forecasts",size=17.8,weight="bold")
    fig.text(.015,.88,"Change in probability error from random practice   /   A higher score means a less accurate probability.",
             color=GRAY,size=11.55)
    grid=fig.add_gridspec(1,3,left=.089,right=.985,bottom=.27,top=.708,wspace=.125)
    for i,key in enumerate((25,50,100)):
        d=json.loads((root/f"feedback/coverage/source-{key}.json").read_text())
        if len(d["seeds"])!=96:
            raise ValueError("Expected all training orders")
        z=d["results"]
        ax=fig.add_subplot(grid[0,i])
        ax.set_title(f"Movement over {key/10:g} mm",fontsize=13,loc="left",pad=17)
        ax.set_xlim(-.37,4.37)
        ax.set_ylim(-.01,.032)
        ax.set_yticks([-.01,0,.01,.02,.03])
        if i:
            ax.set_yticklabels([])
        ax.tick_params(pad=7)
        ax.set_xticks(range(5),["0%","25%","50%","75%","100%"],fontsize=10.3)
        ax.grid(axis="y",color=GRID,lw=.9)
        ax.set_axisbelow(True)
        ax.axhline(0,color=GRAY,lw=1.25)
        x=[0.]
        ax.plot([0],[0],"s",color=INK,ms=7)
        for j,part in enumerate((25,50,75,100)):
            m=z[f"camera{part}__minus__camera0"]["brier"]
            q=m["mean"]
            a,b=m["interval"]
            color=ORANGE if a>0 else TEAL if b<0 else BLUE
            ax.plot([j+1,j+1],[a,b],color=color,lw=2.35)
            ax.plot(j+1,q,"o",color=color,ms=8.)
            x.append(q)
        ax.plot(range(5),x,lw=1.15,color=MUTED,zorder=1)
    fig.text(.532,.16,"Probability of using the fixed grip rule during the final 48 choices",ha="center",size=11.3,weight="bold")
    fig.text(.015,.051,"Lines show 95% intervals across eight layouts and 96 assignments. The first 16 of 64 choices are uniform throughout.",
             size=10.7,color=GRAY)
    write(fig,out,"praxis-practice-mixtures")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("root","out"):
        ap.add_argument(key,type=Path)
    args=ap.parse_args()
    for f in (history,video,coverage):
        f(args.root,args.out)
