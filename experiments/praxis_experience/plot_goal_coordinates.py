"""Draw the verified views, depth errors and physical choice limits."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from goal_coordinates import EYE, dot, normal
from image_tracks import project
from loop_plan import sha
from plot_results import INK,GRAY,GRID,TEAL,BLUE,ORANGE,MUTED,write


def record(root):
    name = "stack_three_blocks-2002"
    sources = [root/k/(name+".npz") for k in ("tapes","continuation-archive","small-archive")]
    file = root/"depth"/(name+"-11.npz")
    with np.load(file,allow_pickle=False) as z:
        assert bool(z["verified"]) and str(z["code"])==sha(Path(__file__).with_name("depth_views.py"))
        assert z["drift"].max()<.1 and int(z["call"])==11
        for k,p in zip(("original","large_sha","small_sha"),sources,strict=True):
            assert str(z[k])==sha(p)
        small,large = z["small"],z["large"]
    points = []
    for p in sources[1:]:
        with np.load(p,allow_pickle=False) as f:
            i, = np.flatnonzero(f["call"]==11)
            c = list(f["objects"]).index("green_block")
            assert f["tick"][i]==270
            points.append(f["positions"][i,:,6,c])
    choices,targets = points
    target = targets[14]
    pixel = np.linalg.norm(project(choices)-project(target),axis=1)
    mm = np.linalg.norm(choices-target,axis=1)*1000.
    j,k = pixel.argmin(),mm.argmin()
    assert j==4 and k==8
    ids = [0,j,k]
    depth = dot((choices-target)*1000.,normal(target-EYE))
    gap = np.sqrt(np.maximum(mm**2-depth**2,0.))
    return ([small[14]]+[large[i] for i in ids],project(target),pixel[ids],mm[ids],depth[ids],gap[ids])


def illustration(root,out):
    views,xy,pixel,mm,depth,gap = record(root)
    fig = plt.figure(figsize=(12.5,8.55))
    fig.text(.016,.954,"The closest image match leaves the green block 16 mm from the goal",
             fontsize=17.2,weight="bold")
    fig.text(.016,.906,"Stacking layout 2002   /   All four movements start at step 270 and end at step 276.",
             fontsize=12,color=GRAY)
    labels = ["Requested outcome","Original Praxis","Best image match","Best physical match"]
    colors = [BLUE,INK,ORANGE,TEAL]
    for i,(view,name,col) in enumerate(zip(views,labels,colors,strict=True)):
        left = .101+i*.225
        fig.text(left+.108,.835,name,ha="center",fontsize=12.4,weight="bold",color=col)
        ax = fig.add_axes([left,.628,.217,.181])
        ax.imshow(view[:,:416],interpolation="nearest")
        ax.set_xlim(xy[0]-87,xy[0]+87)
        ax.set_ylim(xy[1]+49,xy[1]-49)
        ax.axis("off")
        ax = fig.add_axes([left,.446,.217,.176])
        ax.imshow(view[:,416:])
        ax.axis("off")
        if i==0:
            fig.text(left+.108,.398,"Target position",ha="center",color=col,weight="bold",size=11.8)
            fig.text(left+.108,.352,"Reference",ha="center",color=col,size=11.5)
        else:
            fig.text(left+.108,.398,f"{pixel[i-1]:.2f} px",ha="center",color=col,weight="bold",size=12.3)
            fig.text(left+.108,.352,f"{mm[i-1]:.2f} mm",ha="center",color=col,weight="bold",size=12.3)
    for y,title in ((.72,"Exterior\ncrop"),(.535,"Wrist"),(.403,"Image"),(.357,"Physical")):
        fig.text(.011,y,title,color=GRAY,fontsize=11.1,va="center")
    fig.text(.016,.274,"Distance along the line of sight",size=13.2,weight="bold")
    ax = fig.add_axes([.241,.106,.701,.134])
    ax.set_xlim(-5.,19.)
    ax.set_ylim(-.56,2.52)
    ax.set_yticks([2,1,0],labels[1:])
    ax.tick_params(axis="y",pad=13,labelsize=11.7)
    ax.set_xticks([-4,0,4,8,12,16])
    ax.grid(axis="x",color=GRID,lw=.8)
    ax.axvline(0,color=BLUE,lw=1.2)
    for i,(v,c) in enumerate(zip(depth,colors[1:],strict=True)):
        ax.plot([0,v],[2-i]*2,color=c,lw=3.1)
        ax.plot(v,2-i,"o",color=c,ms=8.7)
        align = 1 if v>=0 else -1
        ax.text(v+align*.4,2-i,f"{v:+.2f}".replace("-","−"),ha="left" if v>=0 else "right",
                weight="bold",va="center",size=11.6,color=c)
    fig.text(.015,.026,"Negative values put the block closer to the camera than the target. Positive values put it farther away. Units are millimeters.",
             size=10.4,color=GRAY)
    write(fig,out,"praxis-depth-example")


def limits(root,out):
    path = root/"midpoint-results/limits-eval.json"
    data = json.loads(path.read_text())
    for k in ("large","small"):
        assert data[k]["n"]==251 and len(data[k]["units"])==8
    fig = plt.figure(figsize=(11.85,6.6))
    fig.text(.015,.94,"Physical accuracy when the controller knows each outcome",size=17.5,weight="bold")
    fig.text(.015,.873,"Distance from the requested object position   /   251 decisions in 16 episodes   /   Lower is better",
             size=11.9,color=GRAY)
    labels = ["Keep Praxis’s command","Choose by image position","Choose by 3D position"]
    for i,(k,title,limit) in enumerate([("large","Small changes define the goal",9.05),
                                        ("small","Large changes define the goal",9.05)]):
        values = data[k]["scores"]
        ax = fig.add_axes([.282+i*.374,.363,.329,.333])
        ax.set_title(title,size=12.1,pad=40)
        alt = "Choose from the 25-command set" if not i else "Choose from the 23-command set"
        ax.text(.5,1.091,alt,ha="center",transform=ax.transAxes,color=GRAY,size=10.8)
        ax.set_xlim(0,limit)
        ax.set_xticks([0,2,4,6,8])
        ax.set_yticks([2,1,0],labels if not i else [""]*3)
        ax.tick_params(axis="y",labelsize=11.6,pad=12)
        ax.set_ylim(-.5,2.5)
        ax.set_xlabel("Physical distance (mm)",size=11.3,labelpad=10,color=GRAY)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color=GRID,lw=.8)
        for h,(method,col) in enumerate([("original",INK),("pixel",ORANGE if not i else TEAL),("physical",BLUE)]):
            mu,lo,hi = values[method]
            ax.plot([0,mu],[2-h]*2,color=GRID,lw=2)
            ax.plot([lo,hi],[2-h]*2,color=col,lw=2.9)
            ax.plot(mu,2-h,"o",color=col,ms=9.)
            ax.text(hi+.036*limit,2-h,f"{mu:.2f}",color=col,size=12,va="center",weight="bold")
        val,lo,hi = values["cost"]
        msg = f"{val:+.2f} mm    [{lo:+.2f}, {hi:+.2f}]".replace("-","−")
        fig.text(.446+i*.374,.172,msg,color=ORANGE if not i else TEAL,size=12.8,ha="center",weight="bold")
    fig.text(.016,.172,"Image choice vs. Praxis",size=11.6,weight="bold")
    fig.text(.016,.084,"Both selectors know every possible outcome in their own coordinates. Each set includes the original command.",size=10.6,color=GRAY)
    fig.text(.016,.028,"Lines and brackets show 95% intervals from resampling eight paired layouts. Brackets use paired differences.",size=10.6,color=GRAY)
    write(fig,out,"praxis-choice-limits")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    illustration(a.root,a.out)
    limits(a.root,a.out)
