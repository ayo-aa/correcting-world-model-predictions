"""Draw the comparisons between object forecasts, action effects and choices."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from plot_results import INK,GRAY,TEAL,BLUE,GRID,ORANGE,write
from grip_transfer import TEST,TASKS
from grip_replay import WORLDS,NOMINAL,UNCHANGED


def read(file):
    return json.loads(file.read_text())


def example(root,out):
    cases=np.load(root/"local-score"/"h12"/"scores.npz")
    fig=plt.figure(figsize=(11.7,7.45))
    fig.text(.018,.955,"How grip strength changes the outcome of one Praxis movement",
             fontsize=18.1,weight="bold")
    fig.text(.02,.91,"The images show the original H100 run. The graphs use CPU simulations that start at the same instant.",
             fontsize=11.9,color=GRAY)
    labels=("Starting frame","Praxis forecast","Recorded outcome")
    for r,task in enumerate(TASKS):
        ix=np.where(cases["task"]==task)[0]
        spread=cases["spread"][ix]
        u,w=np.unravel_index(np.argmax(spread),spread.shape)
        i=ix[u]
        tag=f"{task}-{cases['scene'][i]}"
        assert WORLDS[TEST[w]]==(1.25,.88)
        count=np.flatnonzero(cases["task"][:i]==task)
        call=np.sum(cases["scene"][count]==cases["scene"][i])
        branch=np.load(root/"local"/(tag+".npz"))
        clip=np.load(root/"fork-images"/tag/f"call_{call:03d}.npz")
        np.testing.assert_array_equal(clip["seed"],branch["sampler"][call])
        j=0 if r==0 else 2
        name,center=("Peg",(223,120)) if r==0 else ("Blue block",(199,128))
        nominal=branch["positions"][call,NOMINAL,UNCHANGED,2,j]*1000.
        actual=branch["positions"][call,TEST[w],:,2,j]*1000.
        np.testing.assert_allclose(nominal,clip["object_xyz"][12,j]*1000.,atol=.0001)
        assert abs(np.linalg.norm(actual[:,None]-actual[None],axis=-1).max()-spread[u,w])<.001
        y=.55-.365*r
        for n,t in enumerate((clip["observed_canvas"][0],clip["predicted_canvas"][12],
                              clip["observed_canvas"][12])):
            ax=fig.add_axes([.02+n*.207,y,.196,.242])
            ax.imshow(t[:,:416],interpolation="nearest")
            x0,y0=center
            ax.set(xlim=(x0-57,x0+57),ylim=(y0+45,y0-45))
            if r==0:ax.set_title(labels[n],pad=11)
            ax.set_axis_off()
        tick=int(clip["pre_step_tick"][0])
        fig.text(.022,y-.034,f"{name}    /    Scene {cases['scene'][i]}    /    Control step {tick}    /    0.8 s after the starting frame",
                 weight="bold",color=INK,fontsize=10.8)
        ax=fig.add_axes([.704,y+.006,.275,.226])
        if r==0:ax.set_title("Final object height (mm)",pad=13)
        ax.axhline(nominal[2],color=GRAY,linewidth=1.6,ls="--",zorder=1)
        ax.set_xticks(np.arange(5),["80%","90%","100%","110%","125%"],fontsize=10)
        ax.set(xlim=(-.48,4.48),ylim=(0,184 if r==0 else 98))
        ax.set_yticks([0,50,100,150] if r==0 else [0,25,50,75])
        ax.yaxis.grid(True,color=GRID,zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x",pad=7)
        ax.scatter(np.arange(5),actual[:,2],s=72,c=[ORANGE if z<nominal[2]-20 else TEAL
                for z in actual[:,2]],zorder=3)
        for k,z in enumerate(actual[:,2]):
            ax.annotate(f"{z:.0f}",(k,z),xytext=(0,8),textcoords="offset points",ha="center",weight="bold")
        if r==1:ax.set_xlabel("Grip command multiplier",fontsize=10.8,labelpad=7)
    fig.text(.02,.073,"Each row shows the decision with the largest separation between two grips in that task. The dashed line marks the recorded height.",
             fontsize=10.5,color=GRAY)
    fig.text(.02,.035,"The CPU tests reduce gripper response to 88% and increase pad friction by 25%. Each dot shows one simulation.",
             fontsize=10.5,color=GRAY)
    write(fig,out,"praxis-grip-examples")


def errors(root,out):
    fig=plt.figure(figsize=(11.7,6.7))
    fig.text(.024,.944,"Predicting object motion and predicting the effect of a grip change",
             weight="bold",fontsize=18.1)
    fig.text(.025,.89,"Mean 3D error in millimetres    /    16 held-out episodes    /    Each model learns from the other task",
             color=GRAY,fontsize=11.6)
    h=np.array([3,6,12,18])
    data=[read(root/"local-score"/f"h{i}"/"results.json")["sections"]["all"]["all"]["performance"] for i in h]
    legend=[]
    for j,(met,title) in enumerate([("forecast","A   Motion of one object"),("effects","B   Difference between two grip settings")]):
        ax=fig.add_axes([.068+.49*j,.224,.399,.481])
        ax.set_title(title,loc="left",fontsize=13.4,pad=12)
        for name,caption,color,marker in [("zero","Zero baseline",GRAY,"s"),
                   ("history","Commands, sensors and history",BLUE,"^"),
                   ("video","Same inputs plus imagined video",TEAL,"o")]:
            y=[z[name+"_"+met] for z in data]
            art=ax.plot(h/15,y,marker=marker,ms=8 if name!="video" else 6.5,lw=2.35,color=color,
                        label=caption,linestyle="--" if name=="zero" else "-")[0]
            if j==0:legend.append(art)
        ax.tick_params(pad=7)
        ax.set_xticks(h/15,["0.2","0.4","0.8","1.2"])
        ax.set(xlim=(.14,1.26),ylim=(0,19 if j==0 else 6.5))
        ax.set_xlabel("Time after the command begins (seconds)",fontsize=11,labelpad=8)
        ax.set_ylabel("Mean error (mm)",fontsize=11,labelpad=7)
        ax.set_yticks([0,4,8,12,16] if j==0 else [0,1,2,3,4,5,6])
        ax.yaxis.grid(True,color=GRID)
        ax.set_axisbelow(True)
    fig.legend(handles=legend,loc="upper center",bbox_to_anchor=(.507,.851),
               columnspacing=2.,ncol=3,fontsize=11.2,frameon=False)
    fig.text(.023,.064,"The zero baseline predicts stationary objects in A and identical outcomes for both grip settings in B.",
             fontsize=11,color=GRAY)
    fig.text(.023,.021,"Each point averages all objects, all test conditions and then all decisions within each episode. Each episode gets equal weight.",
             fontsize=10.6,color=GRAY)
    write(fig,out,"praxis-action-effects")


def braking(root,out):
    data=read(root/"tray-challenge"/"results.json")
    rows=data["means"]
    fig=plt.figure(figsize=(11.65,6.45))
    fig.text(.02,.946,"The stopping requirement changes which experiment works best",
             weight="bold",fontsize=18)
    fig.text(.021,.895,"Both goals must succeed in each simulated setting. The controller makes two exploratory stops before receiving the goals.",
            fontsize=11.25,color=GRAY)
    choices=[("fixed_pair","Fixed pair",GRAY,"s"),("predictive","Predictive rule",TEAL,"o"),
             ("entropy","Response entropy",BLUE,"^"),("mid_10","Physics rule",ORANGE,"D")]
    order=[.60,.70,.75,.80,.85,.90,.95]
    ax=fig.add_axes([.075,.222,.51,.48])
    ax.set(xlim=(.586,.965),ylim=(0,1.04))
    ax.set_title("A   Brake near the limit for safe transport",loc="left",fontsize=13)
    bx=fig.add_axes([.685,.222,.266,.48])
    bx.set_title("B   Stop before a line",loc="left",fontsize=13)
    bx.set(xlim=(0,.52),ylim=(-.65,3.65))
    bx.set_yticks([])
    bx.spines["bottom"].set_visible(False)
    line=[]
    for i,(k,label,color,mark) in enumerate(choices):
        ys=[rows[k][f"joint_{v:.2f}"] for v in order]
        art=ax.plot(order,ys,label=label,color=color,ms=7,lw=2,marker=mark)[0]
        line.append(art)
        p=rows[k]["line_joint"]
        bx.barh(3-i,p,height=.35,color=color)
        bx.text(p+.012,3-i,f"{p:.1%}",va="center",fontsize=11.2,weight="bold")
        bx.text(0.,3-i+.31,label,fontsize=10.8,va="center")
    ax.yaxis.grid(True,color=GRID)
    ax.set_axisbelow(True)
    ax.set_xticks(order)
    ax.xaxis.set_major_formatter(PercentFormatter(1.,decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.,decimals=0))
    bx.set_xticks([0.,.1,.2,.3,.4,.5])
    bx.xaxis.set_major_formatter(PercentFormatter(1.,decimals=0))
    ax.set_ylabel("Both goals succeed",labelpad=7)
    ax.set_xlabel("Required fraction of the fastest safe braking rate",labelpad=8)
    bx.set_xlabel("Both goals succeed",labelpad=8)
    fig.legend(handles=line,loc="upper center",bbox_to_anchor=(.493,.852),ncol=4,frameon=False,fontsize=11.3)
    fig.text(.022,.077,"We evaluate 4,096 fresh settings. Goal two requires sliding a parcel to a target within 5 mm. Each goal starts from a reset.",
             color=GRAY,fontsize=10.8)
    fig.text(.022,.033,"Panel B sets the stopping line independently of the hidden friction. In 2,068 settings the parcel can stop at that line without slipping.",
             color=GRAY,fontsize=10.4)
    write(fig,out,"tray-objective-sensitivity")


if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("root",type=Path)
    q.add_argument("output",type=Path)
    a=q.parse_args()
    example(a.root,a.output)
    errors(a.root,a.output)
    braking(a.root,a.output)
