"""Show the opportunity to find informative grip pairs in the stored episodes."""
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
from plot_results import GRAY,GRID,INK,BLUE,TEAL,write


def plot(root,out):
    source=root/"feedback/pair-response/source/small-rank.json"
    data=json.loads(source.read_text())
    d=data["scores"]
    fig=plt.figure(figsize=(11.3,5.85))
    fig.text(.015,.949,"Where the predictor finds consequential grip changes",fontsize=18,weight="bold")
    fig.text(.015,.883,"The outcome is a separation over 5 mm when the robot tries both grips on the same arm path.",fontsize=11.6,color=GRAY)
    rows=[("random","Random choice",GRAY,"o"),("geometry","Learned from cameras",TEAL,"o"),
          ("video","With imagined movement",BLUE,"o"),("gate","Fixed rule",INK,"s"),
          ("truth","Known outcomes",GRAY,"D")]
    grid=fig.add_gridspec(1,2,left=.258,right=.985,top=.684,bottom=.258,wspace=.17)
    for j,key in enumerate(("start","direction")):
        ax=fig.add_subplot(grid[0,j])
        ax.set_title(("Choose the starting point","Choose the arm direction")[j],loc="left",fontsize=13.2,pad=28)
        ax.text(0,1.058,("Average over all six directions","Average over all starting points")[j],
                transform=ax.transAxes,color=GRAY,fontsize=10.8)
        ax.set_xlim(-1,124)
        ax.set_ylim(-.51,4.52)
        ax.set_xticks([0,25,50,75,100],["0%","25%","50%","75%","100%"])
        ax.set_yticks(range(4,-1,-1),[name for _,name,_,_ in rows] if j==0 else [""]*5)
        ax.tick_params(axis="y",labelcolor=INK,pad=9,labelsize=11.3)
        ax.tick_params(axis="x",labelsize=10.1)
        for r,(k,label,c,m) in enumerate(rows):
            y=4-r
            v=d[k][key]
            x=v["mean"]*100.
            a,b=[h*100. for h in v["interval"]]
            ax.plot([0.,100.],[y,y],lw=.75,color=GRID,zorder=0)
            ax.plot([a,b],[y,y],lw=2.2,color=c)
            ax.plot([x],[y],marker=m,color=c,ms=7.8,mfc="white" if k=="truth" else c)
            ax.text(b+3.9,y,f"{x:.2f}%",va="center",color=c,fontsize=10.6,weight="bold" if r==1 else "normal")
        ax.axhline(.5,lw=.8,color=GRID)
    fig.text(.015,.127,"The fixed rule predicts that the object moves with the fingers whenever the requested closure reaches halfway.",fontsize=10.75,color=GRAY)
    fig.text(.015,.068,"Bars show 95% bootstrap intervals across eight layout pairs and twelve practice assignments. The last row uses future results.",fontsize=10.45,color=GRAY)
    write(fig,out,"praxis-grip-ranking")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    plot(args.root,args.out)
