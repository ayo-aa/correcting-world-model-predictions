"""Show a verified pair and the gripper-motion diagnostic for each source task."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from finger_response import integrate
from finger_study import data,records,gentle_data,audit
from motion_sensitivity import vector
from partial_execution import sha
from plot_results import INK,GRAY,GRID,TEAL,BLUE,ORANGE,write

CASES=(("stack_three_blocks-2206-5-4","red_cube",[9,11,12],"block"),
       ("peg_in_hole_6mm-2205-8-5","blue_peg",[0,2,12],"peg"))


def draw(root,out,q,tr,prob,case,body,frames,label):
    task,scene,call,axis=case.split("-")
    name=task+"-"+scene+".npz"
    pos,=np.flatnonzero((q["task"]==task)&(q["scene"]==int(scene))&(q["call"]==int(call)))
    with np.load(root/"grip-views"/(case+".npz"),allow_pickle=False) as f:
        assert str(f["case"])==case and str(f["source"])==sha(root/"tapes"/name)
        assert str(f["reference"])==sha(root/"small-archive"/name)
        assert str(f["code"])==sha(Path(__file__).with_name("finger_views.py"))
        views=f["views"]
        choice=np.array([7+int(axis),13+int(axis)])
        np.testing.assert_array_equal(f["rows"],choice)
        np.testing.assert_array_equal(f["arm"][0],f["arm"][1])
        np.testing.assert_array_equal(f["grip"],q["finger"][pos,choice])
    assert q["body"][pos]==body
    np.testing.assert_array_equal(views[0,0],views[1,0])
    held=(tr.pads&3)==3
    xyz=tr.movement[pos,choice]
    contrast=np.linalg.norm(xyz[1]-xyz[0],axis=1)
    h=held[pos,choice]
    inputs=audit.proposal(q)
    exact=integrate(inputs,held[:,:,1:],held[:,:,:1])
    computed=np.linalg.norm(vector(exact)[pos,int(axis)])
    predicted=prob[:,pos].mean(0)[choice]
    fig=plt.figure(figsize=(11.65,8.55))
    fig.text(.018,.965,f"Changing the grip shifts the {label}’s final position by {contrast[-1]:.1f} mm",fontsize=18,weight="bold")
    fig.text(.018,.918,f"Layout {scene}, call {call}   /   Wrist camera   /   Each column shows one instant in both replays.",fontsize=11.9,color=GRAY)
    spec=fig.add_gridspec(2,3,left=.153,right=.992,top=.833,bottom=.413,wspace=.025,hspace=.055)
    for j,t in enumerate(frames):
        for i in [0,1]:
            ax=fig.add_subplot(spec[i,j])
            ax.imshow(views[i,t,1],interpolation="nearest")
            ax.set_axis_off()
            if not i:
                ax.set_title(f"Step {t}    /    {t/15:.2f} s",fontsize=11.8,pad=9)
            if not j:
                ax.text(-.063,.6,["Looser","Tighter"][i],transform=ax.transAxes,ha="right",va="center",
                        weight="bold",color=[BLUE,TEAL][i],fontsize=13)
                ax.text(-.063,.405,["−0.10","+0.10"][i],transform=ax.transAxes,ha="right",va="center",fontsize=12.6)
    ax=fig.add_axes([.066,.100,.414,.205])
    for i,color in enumerate((BLUE,TEAL)):
        ax.plot(np.arange(1,13),predicted[i],color=color,lw=2.25,marker=("o","s")[i],ms=4.5,
                ls=("-","--")[i],label=("Looser","Tighter")[i])
    ax.legend(frameon=False,loc=("lower left" if label=="block" else "upper right"),fontsize=9.9,handlelength=2.)
    ax.set(xticks=[1,3,6,9,12],yticks=[0,.5,1],ylim=(-.04,1.075),xlim=(.7,12.3))
    ax.grid(axis="y",color=GRID)
    ax.set_title("Predicted probability of two-pad contact",loc="left",fontsize=11.8,pad=9)
    ax.set_xlabel("Control step",labelpad=5)
    last=(h*np.arange(13)).max(-1)
    ax.text(-.03,-.38,f"Last two-pad contact   •   Looser {last[0]}    Tighter {last[1]}",fontsize=10.25,
            transform=ax.transAxes,color=GRAY)
    ax=fig.add_axes([.567,.100,.414,.205])
    x=np.arange(13)
    ax.plot(x,contrast,color=INK,marker="o",ms=4.6,lw=2.45)
    ax.grid(axis="y",color=GRID)
    ax.set_xticks([0,3,6,9,12])
    ax.set_xlim(-.16,12.45)
    ax.set_ylim(0,contrast.max()*1.14)
    ax.set_title(f"Distance between the two {label} positions (mm)",loc="left",fontsize=11.8,pad=9)
    ax.set_xlabel("Control step",labelpad=5)
    ax.text(-.03,-.38,f"Using all 13 measured contact states gives {computed:.2f} mm.",fontsize=10.25,
            transform=ax.transAxes,color=GRAY)
    write(fig,out,"praxis-grip-"+label)


def main(root,out):
    _,_,q=data(root,"source")
    x=gentle_data.dataset(root,"source",q)
    tr=records.load(root,x,"small")
    with np.load(root/"feedback/timing/source/small.npz",allow_pickle=False) as f:
        for k in ("task","scene","call","cell"):
            np.testing.assert_array_equal(f[k],x[k])
        prob=f["mix-model"]
    for case in CASES:
        draw(root,out,x,tr,prob,*case)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    main(args.root,args.out)
