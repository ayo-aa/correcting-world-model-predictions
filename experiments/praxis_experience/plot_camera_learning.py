"""Compare the consequences of ordinary and altered practice in source scenes."""
import argparse
import json
from pathlib import Path
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from plot_results import BLUE,GRAY,GRID,INK,TEAL,ORANGE,write


def plot(root,out):
    fig=plt.figure(figsize=(11.5,6.55))
    fig.text(.015,.956,"How practice changes the prediction of action effects",fontsize=18,weight="bold")
    fig.text(.015,.900,"Lower error means a closer prediction of the difference between two movements.",color=GRAY,fontsize=12)
    rows=(("Ordinary practice","native-gain",GRAY,"o"),
          ("Varied practice","one-gain",TEAL,"o"),
          ("Varied, exact positions","one-gain-exact",TEAL,"D"),
          ("Ordinary practice","native-mix",GRAY,"o"),
          ("Varied practice","one-mix",BLUE,"o"),
          ("Varied, exact positions","one-mix-exact",BLUE,"D"),
          ("Grasp and fall","fall",INK,"s"),
          ("Follow while closing","gate",INK,"s"))
    levels=[8.25,7.25,6.25,4.75,3.75,2.75,1.25,.25]
    grid=fig.add_gridspec(1,2,left=.271,right=.994,top=.765,bottom=.211,wspace=.09)
    for j,k in enumerate(("large","small")):
        d=json.loads((root/"feedback/camera/source"/k/"statistics.json").read_text())["effect"]
        ax=fig.add_subplot(grid[0,j])
        xmax=(30,6)[j]
        ax.set_xlim(0,xmax*1.14)
        ax.set_ylim(-.32,8.92)
        ax.set_xticks([0,6,12,18,24,30] if j==0 else list(range(7)))
        ax.grid(axis="x",color=GRID,lw=.8)
        ax.set_axisbelow(True)
        ax.set_yticks(levels,[r[0] for r in rows] if not j else [""]*len(rows))
        ax.tick_params(axis="y",pad=13,labelsize=11.2,labelcolor=INK)
        ax.set_title(["Large changes","Small changes"][j],loc="left",fontsize=13.4)
        for y in (5.5,2.):
            ax.axhline(y,color=GRID)
        for (_,key,col,mark),y in zip(rows,levels,strict=True):
            mu=d[key]["mean"]
            a,b=d[key]["combined"]
            ax.plot([a,b],[y,y],lw=2.1,color=col)
            ax.plot(mu,y,marker=mark,ms=7,color=col)
            ax.text(b+xmax*.032,y,f"{mu:.2f}",color=col,va="center",fontsize=10.7,
                    weight="bold" if key in ("one-mix","one-gain","gate") else "normal")
        ax.set_xlabel("Prediction error (mm)",labelpad=7.5,fontsize=11)
        if not j:
            for title,y in zip(("Motion fraction and offset","Five physical rules","Fixed rules"),(8.91,5.41,1.95),strict=True):
                ax.text(-.682,y,title,transform=ax.get_yaxis_transform(),color=INK,
                        fontsize=11.65,va="center",weight="bold")
    fig.text(.015,.071,"Circles use camera measurements. Diamonds use exact positions for the same training cases. Squares use fixed rules.",fontsize=10.65,color=GRAY)
    fig.text(.015,.020,"Intervals show 95% bootstrap ranges across eight paired layouts and eight practice assignments. Both tasks are familiar.",fontsize=10.65,color=GRAY)
    write(fig,out,"praxis-camera-practice")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    plot(a.root,a.out)
