"""Relate local responses to measurements on the recorded Praxis trajectories."""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from arm_branches import BASE,perturb
from arm_coupling import measured,tool,coefficient
from image_tracks import project
from plot_results import INK,TEAL,BLUE,ORANGE,GRID,GRAY,write


def local(root,out):
    name="peg_in_hole_6mm-2000"
    fig=plt.figure(figsize=(12.2,7.65))
    fig.text(.021,.95,"The same arm adjustment can move a peg in opposite directions",size=19.5,weight="bold")
    fig.text(.023,.906,"Two consecutive decisions from the same H100 pilot episode    /    Exterior camera    /    0.8 seconds per comparison",
             color=GRAY,size=11.6)
    tape=np.load(root/"tapes"/(name+".npz"))
    arms=np.load(root/"arm"/(name+".npz"))
    for row,k in enumerate((3,4)):
        frame=np.load(root/"colors"/"illustrations"/f"{name}-{k}.npz")
        track=np.load(root/"tracker"/f"{name}-{k:03d}.npz")
        t=int(tape["start"][k])
        assert int(frame["tick"])==t==int(arms["tick"][k])
        assert int(track["sampler"])==int(arms["sampler"][k])
        observed=tape["object_xyz"][t+12,0]
        np.testing.assert_array_equal(frame["object_xyz"][2,0],observed)
        np.testing.assert_allclose(arms["positions"][k,BASE,0,2,0],observed,atol=1.e-7)
        p0,p1=measured(tape["hand"][[t,t+12]])
        u=track["observed"][12,2,:2]-track["observed"][0,2,:2]
        scale=coefficient(u[None,None],(project(p1)-project(p0))[None])[0,0]
        pos=arms["positions"][k,BASE,3:9,2,0].astype(float)
        cmd=tool(perturb(tape["pose"][t:t+21])[3:9,11])
        x=np.diag(pos[::2]-pos[1::2])*1000.
        v=scale*np.diag(cmd[::2]-cmd[1::2])*1000.
        label="The gripper closes" if row==0 else "The gripper carries the peg"
        y=.545-row*.347
        for j,img in enumerate((frame["observed"][0],frame["imagined"][2],frame["observed"][2])):
            ax=fig.add_axes([.022+j*.194,y,.187,.222])
            ax.imshow(img[:,:416],interpolation="nearest")
            ax.set(xlim=(167,275),ylim=(170,85))
            if row==0:ax.set_title(["Start","Praxis forecast","Recorded outcome"][j],size=11.8,pad=12)
            ax.set_axis_off()
        fig.text(.024,y-.038,f"Step {t}     {label}.",weight="bold",size=12)
        fig.text(.024,y-.071,f"Estimated share of the hand’s motion that the peg follows     {scale:.0%}",color=GRAY,size=10.8)
        ax=fig.add_axes([.667,y+.018,.307,.195])
        if row==0:ax.set_title("Signed effect on the peg (mm)",size=12,pad=20)
        ax.set(xlim=(-21,32),ylim=(-.52,2.52))
        ax.set_yticks([2,1,0],["X","Y","Z"],weight="bold",color=INK)
        ax.set_xticks([-20,-10,0,10,20,30])
        ax.tick_params(pad=5)
        ax.xaxis.grid(True,color=GRID)
        ax.set_axisbelow(True)
        ax.axvline(0,color=GRAY,lw=1.)
        for i,(obs,guess) in enumerate(zip(x,v)):
            yi=2-i
            ax.plot([obs,guess],[yi,yi],"o-",color=GRID,lw=3,zorder=2)
            ax.scatter([guess],[yi],facecolor="white",edgecolor=BLUE,linewidth=2.1,s=129,zorder=3,marker="s")
            ax.scatter([obs],[yi],s=49,color=TEAL if obs>0 else ORANGE,zorder=4)
            ax.annotate(f"{obs:+.1f}",(obs,yi),xytext=(10,0),textcoords="offset points",ha="left",
                     va="center",color=INK,weight="bold",fontsize=10.1)
    fig.legend(handles=[Line2D([],[],marker="s",mfc="white",mec=BLUE,mew=2,ms=8,ls="",label="Camera estimate"),
                Line2D([],[],marker="o",color=TEAL,ms=7,ls="",label="Measured"),
                Line2D([],[],marker="o",color=ORANGE,ms=7,ls="",label="Reversed")],
                loc="upper right",bbox_to_anchor=(1.015,.89),ncol=3,handletextpad=.25,columnspacing=.73,
                frameon=False,fontsize=10.2)
    fig.text(.023,.067,"For each axis, the simulator moves the arm target 12 mm each way. The graph shows the peg’s position under the positive command",
            color=GRAY,fontsize=10.7)
    fig.text(.023,.032,"minus its position under the negative command. Each pair starts from the same state. Full transfer gives +24 mm on that axis.",
            color=GRAY,fontsize=10.7)
    write(fig,out,"praxis-arm-motion")


def score(root,out):
    stats=json.loads((root/"arm-score"/"results.json").read_text())
    fig=plt.figure(figsize=(11.7,6.9))
    fig.text(.021,.947,"What one trial teaches us about eight alternative movements",
             weight="bold",fontsize=18)
    fig.text(.022,.897,"16 held-out episodes    /    252 decisions    /    Four unseen combinations of arm delay and friction    /    Lower values are better",
             color=GRAY,fontsize=10.7)
    labs=[("zero","Zero effect or random choice"),("prior","Commands and recorded history"),
          ("prior_video","History and Praxis video"),("experience","History and one trial"),
          ("experience_video","History, one trial and video"),("residual","Also supply the forecast error"),
          ("unchanged","Direct estimate from one trial")]
    positions=np.array([7.7,6.35,5.35,3.97,2.97,1.97,.45])
    colors=[GRAY,BLUE,BLUE,TEAL,TEAL,TEAL,ORANGE]
    for j,(key,title) in enumerate((("effects","Action effect error (mm)"),("regret","Loss from action choice (mm)"))):
        x0=.307+.354*j
        ax=fig.add_axes([x0,.235,.306,.53])
        d=stats[key]["all"]["mean"]
        ax.set(xlim=(0,9.6 if j==0 else 7.7),ylim=(-.24,8.35))
        ticks=[0,2,4,6,8] if j==0 else [0,2,4,6]
        ax.set_xticks(ticks)
        ax.xaxis.grid(color=GRID,linewidth=.85)
        ax.set_axisbelow(True)
        ax.set_yticks(positions,[label for _,label in labs] if j==0 else [""]*len(labs),
                      color=INK,fontsize=10.9)
        ax.tick_params(axis="y",pad=14)
        ax.tick_params(axis="x",pad=6)
        ax.set_title(title,size=12.1,pad=14)
        for y,(k,_),color in zip(positions,labs,colors,strict=True):
            ax.barh([y],[d[k]],height=.57,color=color)
            ax.annotate(f"{d[k]:.2f}",(d[k],y),textcoords="offset points",xytext=(6,0),ha="left",va="center",weight="bold",size=10.4)
    fig.text(.022,.117,"The first predictor estimates the difference in 3D object position between opposite commands. The second predicts object travel",
             color=GRAY,fontsize=10.4)
    fig.text(.022,.079,"for each option. We score how much distance the selected action loses against the best option for increasing or reducing travel.",
             color=GRAY,fontsize=10.4)
    fig.text(.022,.041,"Each trial provides hand measurements and ideal object markers. The direct rule estimates how closely each object follows the hand.",
             color=GRAY,fontsize=10.4)
    write(fig,out,"praxis-arm-effects")


def recorder(root,out):
    d=json.loads((root/"coupling"/"point-12"/"summary.json").read_text())
    c=json.loads((root/"coupling"/"color-12"/"summary.json").read_text())
    fig=plt.figure(figsize=(11.7,6.7))
    fig.text(.022,.946,"Action effect error using the recorded H100 camera images",
             weight="bold",fontsize=18)
    fig.text(.023,.89,"80 episodes    /    1,273 decisions    /    Original simulator settings    /    Each learned model trains on the other task",
             color=GRAY,fontsize=11)
    labels=[("zero","Assume no difference"),("geometric","Hand proximity and grip"),
            ("raw_video","Follow the imagined motion"),("raw_observed","Follow the observed motion"),
            ("free_video","Predict every difference directly"),
            ("prior","Estimate a fraction from history"),
            ("prior_video","History and imagined motion"),
            ("experience","Use history and one trial"),
            ("experience_video","History, trial and imagined motion")]
    y=np.array([9.,7.65,6.65,5.65,4.25,3.,2.,.75,-.25])
    for j,(source,heading) in enumerate(((c,"Color tracking"),(d,"Point tracking"))):
        ax=fig.add_axes([.335+j*.329,.218,.297,.545])
        value=source["all"]["all"]["mean"]
        ax.set(xlim=(0,9.35),ylim=(-1,9.65))
        ax.set_xticks([0,2,4,6,8])
        ax.set_yticks(y,[z[1] for z in labels] if j==0 else [""]*len(y),fontsize=10.5,color=INK)
        ax.tick_params(axis="y",pad=11)
        ax.tick_params(axis="x",pad=6)
        ax.set_title(heading+" (mm)",size=12.2,pad=14)
        ax.set_axisbelow(True)
        ax.xaxis.grid(color=GRID)
        for i,(k,_) in enumerate(labels):
            col=[GRAY,GRAY,ORANGE,ORANGE,GRAY,BLUE,BLUE,TEAL,TEAL][i]
            ax.barh([y[i]],[value[k]],height=.6,color=col)
            ax.annotate(f"{value[k]:.2f}",(value[k],y[i]),xytext=(6,0),
                        textcoords="offset points",va="center",weight="bold",size=10.5)
    fig.text(.023,.103,"Orange bars show a direct calculation. The estimated fraction of hand motion that transfers to the object scales each new command.",
             color=GRAY,size=10.6)
    fig.text(.023,.059,"Blue and green bars use a learned estimate of that fraction before and after a trial. Each tracker starts from the same color detections.",
             color=GRAY,size=10.4)
    write(fig,out,"praxis-recorded-motion")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    local(args.root,args.out)
    score(args.root,args.out)
    recorder(args.root,args.out)
