"""Regenerate the scientific figures from the committed analysis specifications."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

INK="#14293b"
GRAY="#51647a"
GRID="#dbE3e9"
TEAL="#00796e"
BLUE="#2857a4"
ORANGE="#bf5126"
MUTED="#7890a4"
DARK="#23465f"

plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,
    "text.color":INK,"axes.labelcolor":INK,"xtick.color":GRAY,"ytick.color":GRAY,
    "axes.spines.right":False,"axes.spines.top":False,"axes.spines.left":False,
    "axes.edgecolor":GRID,"xtick.major.size":0,"ytick.major.size":0,
    "axes.titleweight":"bold","axes.titlesize":12,"axes.titlepad":14,
    "figure.facecolor":"white","savefig.facecolor":"white","pdf.fonttype":42})


def write(fig,out,stem):
    out.mkdir(exist_ok=True,parents=True)
    fig.savefig(out/(stem+".png"),dpi=160,bbox_inches="tight",pad_inches=.29)
    plt.close(fig)


def mechanism(root,out):
    from surface_analysis import load_panel,truth,Q0,GOALS
    test=load_panel(root/"surf-test","test")
    pred=np.load(root/"surf-test-result"/"predictions.npz")
    d,_,ok,_=truth(test)
    cases=np.flatnonzero((test.seed==7200)&np.isin(test.world,[10,12]))
    assert len(cases)==2 and np.all(pred["chosen_probe"][cases]==1)
    np.testing.assert_array_equal(test.trace[cases[0],0],test.trace[cases[1],0])
    colors=[TEAL,BLUE]
    labels=["Lower friction","Higher friction"]
    alpha=[1.,1.]
    fig=plt.figure(figsize=(11.1,6.7))
    fig.text(.02,.962,"The first push leaves the surface ambiguous",fontsize=19,weight="bold")
    fig.text(.02,.905,"Simulated cube travel along the push direction  /  held-out layout 7200",fontsize=11.7,color=GRAY)
    grid=fig.add_gridspec(2,2,height_ratios=[1.6,.85],left=.09,right=.98,
                         bottom=.065,top=.785,hspace=.68,wspace=.19)
    for k in range(2):
        ax=fig.add_subplot(grid[0,k])
        ax.set_title(["Routine push","Faster probe"][k],loc="left")
        ax.set(xlim=(-.01,.96),ylim=(-3,186),xticks=[0,.2,.4,.6,.8],yticks=[0,50,100,150])
        ax.set_xlabel("Elapsed time (s)",labelpad=7)
        if k==0:ax.set_ylabel("Cube travel (mm)",labelpad=8)
        ax.grid(axis="y",color=GRID,lw=.7,zorder=0)
        ax.axhline(101,ls="--",lw=1.1,color=GRAY)
        ax.text(.922,95,"Friction changes at 101 mm",color=GRAY,fontsize=9.3,
                ha="right",va="top")
        for j,i in enumerate(cases):
            seq=np.r_[0.,test.trace[i,k,:13,0]]
            t=np.arange(len(seq))/15
            if k==0 and j==1:continue
            line=colors[j] if k else DARK
            ax.plot(t,seq,marker="o",markersize=3.5,color=line,lw=2.6,
                    alpha=alpha[j],ls="-" if j==0 else "--")
            text=f"{test.endpoint[i,k,0]:.1f} mm"
            if k==0:text+=" on both surfaces"
            ax.text(.94,seq[-1]+(7 if k else -12),text,ha="right",
                    va="bottom" if k else "top",color=line,weight="bold",fontsize=10.2)
    ax=fig.add_subplot(grid[1,:])
    ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis("off")
    ax.text(0,1.04,"Two possible pushes for a new 115 mm target",weight="bold",fontsize=13)
    headers=["Surface after 101 mm","Probe travel","104 mm push","126 mm push"]
    pos=[0.,.37,.61,.87]
    for j,(x,title) in enumerate(zip(pos,headers)):
        ax.text(x,.78,title,ha="center" if j else "left",color=GRAY,fontsize=10.5)
    for y in [.72,.385,.05]:ax.axhline(y,color=GRID,lw=.8)
    for j,i in enumerate(cases):
        y=.557-.335*j
        ax.text(0,y,labels[j],ha="left",va="center",color=colors[j],weight="bold")
        ax.text(pos[1],y,f"{test.endpoint[i,1,0]:.1f} mm",va="center",ha="center")
        choice=np.argmin(np.linalg.norm(pred["active"][i]-GOALS[1],axis=1))
        for col,q in enumerate([7,11],2):
            assert test.moves[Q0+q,1]==5
            success=bool(ok[i,1,q])
            assert success==(choice==q)
            word="Hit" if success else "Miss"
            ax.text(pos[col],y,f"{word}  ·  {d[i,1,q]:.1f} mm",ha="center",va="center",
                    color=TEAL if success else GRAY,weight="bold" if success else "normal")
    ax.text(0,-.17,"The last two columns show distance from the target center. The tolerance is 8 mm.",
            color=GRAY,fontsize=10)
    write(fig,out,"surface-example")


def comparison(root,out):
    base=root/"surf-test-result"
    rows=json.loads((base/"diagnostics.json").read_text())
    counts=rows["scores"];n=rows["cases"]
    methods=[("prior","Starting layout"),("routine","One routine push"),
             ("random","Random second push"),("fixed","Fixed push from development"),
             ("active","Uncertainty reduction"),("probe_1","Always use the fast push"),
             ("trees_distance","Trees using travel distances"),("trees","Trees using motion traces")]
    fig=plt.figure(figsize=(11.5,6.4))
    fig.text(.018,.954,"Reaching both targets from the same experience",fontsize=18,weight="bold")
    fig.text(.018,.896,"624 held-out cases  /  48 layouts  /  independent attempts at 85 mm and 115 mm",
             color=GRAY,fontsize=11.2)
    ax=fig.add_axes([.329,.165,.575,.66])
    ax.set_xlim(0,85)
    ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.set_xticks([0,20,40,60,80])
    ax.grid(axis="x",color=GRID,lw=.7,zorder=0)
    ax.set_ylim(-.6,len(methods)-.4)
    ax.set_yticks(range(len(methods)),[label for m,label in methods],fontsize=11.1)
    for i,(m,label) in enumerate(methods):
        k=counts[m]["joint"]
        c=BLUE if m in ("active","probe_1") else TEAL if m.startswith("trees") else MUTED
        ax.barh(i,100*k/n,color=c,height=.54,zorder=2)
        ax.text(100*k/n+1.1,i,f"{100*k/n:.1f}%  ({k:.0f})",ha="left",va="center",fontsize=10.9,
                color=INK,weight="bold" if m in ("active","trees") else "normal")
    ax.invert_yaxis()
    ax.tick_params(axis="y",pad=12)
    ax.tick_params(axis="x",pad=8)
    fig.text(.018,.039,"The selector chose the fast push in 623 cases. Both tree predictors received the same selected probes.",
             color=GRAY,fontsize=10.6)
    write(fig,out,"surface-joint-success")


def forecast(root,out):
    hs=[3,6,12,18]
    results=[json.loads((root/f"native-{h}-eval-matched"/"results.json").read_text())["all"] for h in hs]
    fig=plt.figure(figsize=(11.25,6.55))
    fig.text(.01,.952,"Predicting how far an object will move",weight="bold",fontsize=18.5)
    fig.text(.01,.898,"Frozen Praxis proposals  /  16 held-out episodes  /  252 forecast windows",fontsize=11.5,color=GRAY)
    ax=fig.add_axes([.08,.252,.43,.515])
    rows=[("CSH","Commands, views and history",GRAY,"o","--"),
          ("CSHFTE","Same inputs plus Praxis forecasts",BLUE,"o","-"),
          ("trees_H","Trees with ordinary observations",TEAL,"s","-")]
    ax.set_title("Mean absolute error",loc="left")
    ax.set_xticks(np.array(hs)/15)
    ax.set(xlim=(.145,1.265),ylim=(2.2,7))
    ax.set_ylabel("Error (mm)")
    ax.set_xlabel("Forecast horizon (s)")
    ax.grid(axis="y",lw=.7,color=GRID)
    for method,label,c,marker,ls in rows:
        vals=[r["by_method"][method]["mae_mm"] for r in results]
        ax.plot(np.array(hs)/15,vals,color=c,marker=marker,markersize=6,ls=ls,lw=2.2,label=label)
    ax.legend(frameon=False,loc="upper left",bbox_to_anchor=(-.02,-.235),fontsize=9.9,
              handlelength=2.3,borderaxespad=0)
    ax=fig.add_axes([.61,.252,.36,.515])
    ax.set_title("Change after adding forecasts",loc="left")
    ax.set(xlim=(-.76,.36),ylim=(-.55,3.5))
    ax.axvline(0,color=GRAY,lw=1.1,ls="--")
    ax.set_xticks([-.6,-.3,0,.3])
    ax.set_yticks(np.arange(4),[f"{h/15:.1f} s" for h in hs])
    ax.set_xlabel("Change in error (mm)")
    ax.invert_yaxis()
    for i,(h,r) in enumerate(zip(hs,results)):
        est,a,b=r["paired"]["CSHFTE-CSH"]["mae_mm"]
        ax.plot([a,b],[i,i],lw=2.1,c=BLUE)
        ax.scatter([est],[i],s=62,marker="D" if h==12 else "o",color=BLUE,zorder=3)
        ax.text(.334,i,f"{est:+.2f}",va="center",ha="right",weight="bold" if h==12 else "normal")
    ax.tick_params(axis="y",pad=4)
    fig.text(.565,.100,"Negative values mean lower error.",fontsize=10.2,color=GRAY)
    fig.text(.565,.062,"Intervals resample eight paired scene IDs.",fontsize=10.2,color=GRAY)
    fig.text(.565,.024,"The diamond marks the primary horizon.",fontsize=10.2,color=GRAY)
    write(fig,out,"praxis-motion-forecast")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("panel",choices=["all","mechanism","comparison","forecast"])
    a=p.parse_args()
    for plot in (mechanism,comparison,forecast):
        if a.panel in ("all",plot.__name__):
            plot(a.root,a.out)
