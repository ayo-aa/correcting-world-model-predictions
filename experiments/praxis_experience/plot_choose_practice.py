"""Display selected practice outcomes next to accuracy on untried actions."""
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from plot_results import GRAY,GRID,INK,TEAL,ORANGE,BLUE,write


def plot(root,out):
    x=json.loads((root/"feedback/choose/low/source-control.json").read_text())
    fig=plt.figure(figsize=(11.65,6.1))
    fig.text(.016,.952,"Finding a larger response can lead to worse predictions",weight="bold",fontsize=18)
    fig.text(.016,.889,"Each strategy tried two grips at one point in each of 64 episodes. All shared the first 16 choices.",fontsize=11.9,color=GRAY)
    rows=[("fixed","Fixed closure rule",ORANGE),("likely","Largest predicted chance",GRAY),
          ("uncertain","Most disagreement",GRAY),("transfer","Predicted benefit elsewhere",TEAL),
          ("video","Benefit with imagined video",BLUE),("random","Random choice",INK)]
    grid=fig.add_gridspec(1,2,left=.278,right=.985,top=.716,bottom=.235,wspace=.21,width_ratios=[1.,1.27])
    for j in range(2):
        ax=fig.add_subplot(grid[0,j])
        ax.set_ylim(-.48,len(rows)-.45)
        ax.set_yticks(np.arange(len(rows))[::-1],[v[1] for v in rows] if not j else [""]*len(rows))
        ax.tick_params(axis="y",labelcolor=INK,pad=12,labelsize=11.1)
        ax.set_title(["Later practice","New movements"][j],loc="left",fontsize=13.6,pad=28)
        ax.text(0,1.057,["Camera readings over 5 mm","Probability error relative to random choice"][j],
                transform=ax.transAxes,color=GRAY,fontsize=10.75)
        if not j:
            ax.set_xlim(0,66)
            ax.set_xticks([0,20,40,60],["0%","20%","40%","60%"])
        else:
            ax.axvline(0,lw=1.3,color=INK)
            ax.set_xlim(-.019,.053)
            ax.set_xticks([-.01,0,.01,.02,.03,.04],["−.01","0","+.01","+.02","+.03","+.04"])
        ax.grid(axis="x",color=GRID,lw=.7)
        ax.set_axisbelow(True)
        for i,(key,name,col) in enumerate(rows):
            y=len(rows)-1-i
            if not j:
                tab=np.asarray(x["practice"][key])
                amount=100.*np.mean(tab[:,1]/tab[:,0])
                ax.barh(y,amount,color=col,height=.36)
                ax.text(amount+2,y,f"{amount:.1f}%",color=col,va="center",fontsize=10.7,weight="bold")
            elif key=="random":
                ax.plot(0,y,marker="s",color=INK,ms=7.)
                ax.text(.0025,y,"Reference",color=INK,va="center",fontsize=10.6)
            else:
                record=x["scores"][key+"-camera__minus__random-camera"]["brier"]
                a,b=record["interval"]
                mu=record["mean"]
                ax.plot([a,b],[y,y],color=col,lw=2.15)
                ax.plot(mu,y,marker="o",color=col,ms=7.2)
                ax.text(b+.0022,y,f"{mu:+.4f}".replace("-","−"),color=col,va="center",fontsize=10.4)
    fig.text(.016,.112,"The left panel averages the final 48 choices across twelve practice assignments. The right panel scores all new pairs.",color=GRAY,fontsize=10.7)
    fig.text(.016,.054,"Positive differences mean worse forecasts. Lines show 95% bootstrap intervals over paired layouts and practice assignments.",color=GRAY,fontsize=10.55)
    write(fig,out,"praxis-chosen-practice")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    plot(args.root,args.out)
