"""Draw paired estimates for action learning and goal-dependent choice."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

from plot_results import INK,GRAY,GRID,TEAL,BLUE,ORANGE,MUTED,write


def read(path):
    return json.loads(path.read_text())


def signed(x):
    return f"{x:+.2f}".replace("-","−")


def point(ax,y,v,c,marker="o"):
    a,low,high = v
    ax.plot([low,high],[y,y],color=c,lw=2.8,solid_capstyle="round")
    ax.plot([low,high],[y,y],"|",color=c,ms=7.,mew=1.25)
    ax.plot(a,y,marker,color=c,ms=8.2)


def practice(root,out):
    vals = {k:read(root/"stereo"/("eval-"+k+"-0.json")) for k in ("native","random","exact")}
    changes = read(root/"stereo"/"practice-eval.json")["spatial"]
    methods = [("native","history","Original commands and history",GRAY),
               ("random","current","Varied commands, current images",BLUE),
               ("random","history","Varied commands and history",TEAL),
               ("random","local","Varied commands, direct update",ORANGE),
               ("exact","history","Varied commands, exact training data",GRAY)]
    fig = plt.figure(figsize=(12.8,6.25))
    fig.text(.014,.947,"How well the model predicts the effect of changing a command",fontsize=18,weight="bold")
    fig.text(.014,.884,"Mean error in 3D object displacement differences   /   251 decisions in 16 episodes   /   Lower is better",
             size=11.9,color=GRAY)
    for col,(level,label,xlim,ticks) in enumerate([
            ("large","Larger command changes",(3.1,7.12),[3.5,4.5,5.5,6.5]),
            ("small","Finer command changes",(.76,1.68),[.8,1.,1.2,1.4])]):
        left = .335+col*.342
        ax = fig.add_axes([left,.304,.301,.436])
        ax.set_xlim(xlim)
        ax.set_ylim(-.6,4.6)
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.set_title(label,loc="left",fontsize=13.4)
        ax.set_yticks([])
        ax.grid(axis="x",color=GRID,linewidth=.85)
        ax.set_xlabel("Prediction error (mm)",labelpad=7)
        for j,(fit,k,title,c) in enumerate(methods):
            y = 4-j
            v = vals[fit][level][k]["effect"]
            if col==0:
                fig.text(.014,.304+.436*(y+.6)/5.2,title,size=11.1,va="center",color=c,
                         weight="bold" if j==2 else "normal")
            point(ax,y,v,c,"D" if j==4 else "o")
            ax.text(v[2]+.035*(xlim[1]-xlim[0]),y,f"{v[0]:.2f}",va="center",weight="bold",size=11.5,color=c)
        avg,lo,hi = changes["native-0"][level]["history"]["estimate"]["effect"]
        text = f"{avg:+.3f} mm   [{lo:+.3f}, {hi:+.3f}]".replace("-","−")
        fig.text(left,.134,text,weight="bold",size=11.4,color=TEAL)
    fig.text(.014,.134,"Effect of varying practice with history",weight="bold",size=11.2)
    fig.text(.014,.066,"The last row replaces the measured training displacement with its exact simulator value for each usable observation.",
             size=10.7,color=GRAY)
    fig.text(.014,.016,"Lines show 95% bootstrap intervals for each mean. Brackets use paired differences across eight layouts.",
             size=10.7,color=GRAY)
    write(fig,out,"praxis-practice-response")


def choice(root,out):
    r = read(root/"stereo"/"reference-eval-0.json")["results"]
    fig = plt.figure(figsize=(12.2,7.2))
    fig.text(.016,.95,"How the goal changes the value of adjusting the grip",fontsize=18.9,weight="bold")
    fig.text(.016,.886,"Goal error with 47 choices minus error with 13 arm choices and the original grip   /   251 decisions",
             size=11.8,color=GRAY)
    ax = fig.add_axes([.295,.211,.523,.542])
    ax.set_xlim(-1.62,1.12)
    ax.set_xticks([-1.5,-1.,-.5,0.,.5,1.])
    ax.set_ylim(-.7,7.9)
    ax.set_yticks([])
    ax.set_xlabel("Change in physical goal error (mm)",labelpad=6.5)
    ax.grid(axis="x",color=GRID,lw=.8)
    ax.axvline(0.,color=INK,lw=1.2)
    ax.axhline(1.67,color=GRID,lw=1.3)
    fig.text(.298,.778,"Grip options help",color=TEAL,weight="bold",size=12)
    fig.text(.814,.778,"Grip options hurt",color=ORANGE,weight="bold",size=12,ha="right")
    fig.text(.989,.778,"Mean change",weight="bold",ha="right",size=11.2)
    pairs = [(5,"estimated",7.33),(15,"estimated",5.44),(30,"estimated",3.55),(5,"known",.90)]
    for dist,reference,top in pairs:
        for idx,key in enumerate(["absolute","relative"]):
            label = f"{dist} mm from "+("current position" if idx==0 else "Praxis endpoint")
            z = r[f"history_{key}_{dist}_{reference}"]["change"]
            y = top-.70*idx
            h = .211+.542*(y+.7)/8.6
            color = TEAL if z[2]<0. else ORANGE if z[1]>0. else GRAY
            point(ax,y,z,color,"o" if idx==0 else "D")
            fig.text(.016,h,label,va="center",color=INK,size=11.45)
            fig.text(.979,h,signed(z[0])+" mm",va="center",ha="right",weight="bold",color=color,size=11.85)
    fig.text(.016,.211+.542*2.22/8.6,"Exact endpoint control",weight="bold",size=11.6,color=BLUE)
    fig.text(.016,.066,"The first six rows use the model’s endpoint forecast. The last two give it the exact endpoint of the unchanged movement.",
             fontsize=10.45,color=GRAY)
    fig.text(.016,.017,"Points average six directions per target. Lines show paired 95% intervals from resampling eight layouts.",
             fontsize=10.45,color=GRAY)
    write(fig,out,"praxis-grip-targets")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    practice(a.root,a.out)
    choice(a.root,a.out)
