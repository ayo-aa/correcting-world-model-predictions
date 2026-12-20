"""Distinguish errors in forecast, goal representation and candidate coverage.

The primary experiment specifies displacement in one camera and evaluates
physical distance. Here an added comparison supplies a target displacement
in millimeters. A calibrated image Jacobian determines two components of
a possible displacement. The third follows a proposed gripper path when
the observable grasp rule triggers. All physical body poses stay inside
the evaluator. Added 3D goals supply extra information.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

import midpoint_data as data
import midpoint_score as assess
import midpoint_update as learner
from midpoint_update import dot, length
from midpoint_score import probability, reduce_body, physical_cost, select
from image_tracks import project
from reliability_ranking import group_matrix, summarize
from reliability_contrast import bodies
from loop_plan import sha

EYE = np.array([.15,.68,.48])
SPREAD = (5.,15.,30.)
METHODS = ("current","local","camera","observed","surprise","visual","video","matched","gate")
GOALS = ("teacher","hold","axis5","axis15","axis30")


def normal(x):
    size = length(x)
    if np.any(size<1.e-8):
        raise ValueError("View direction undefined")
    return x/size[...,None]


def calibration(start):
    """Local linear transformation of millimetres to pixels at the hand."""
    if start.shape!=(len(start),3) or not np.isfinite(start).all():
        raise ValueError("Supply one finite arm position per decision")
    eps = .005
    xy = np.eye(3)[None]*(eps/1000.)
    jac = (project(start[:,None]+xy)-project(start[:,None]-xy))/(2.*eps)
    j = jac.swapaxes(1,2)
    inv = np.linalg.pinv(j,rcond=1.e-10)
    ray = normal(start-EYE)
    check = np.einsum("nij,njk->nik",j,inv)
    np.testing.assert_allclose(check,np.broadcast_to(np.eye(2),check.shape),atol=1.e-9)
    np.testing.assert_allclose(np.einsum("nij,nj->ni",j,ray),0.,atol=1.e-8)
    return j,inv,ray


def transform(matrix,x):
    return np.einsum("nij,n...j->n...i",matrix,x)


def axial(x,ray):
    return dot(x,ray[:,None,None])


def lift(pixel,prior,inv,ray):
    """Fill only the dimension omitted by the camera with a physical prior."""
    if prior.ndim!=4 or pixel.shape!=(*prior.shape[:-1],2) or prior.shape[2:]!=(3,3):
        raise ValueError("Require matched object forecasts")
    return transform(inv,pixel)+axial(prior,ray)[...,None]*ray[:,None,None]


def auxiliary(root,phase,d,x,q):
    """Obtain 3D command paths and the original decision points for evaluation."""
    from unittest.mock import patch
    mode,paths = data.files(root,phase)
    poses,commands,key = [],[],[]
    for src in paths:
        name = root/("continuation-"+mode)/src.name
        with np.load(name,allow_pickle=False) as f:
            group = str(f["task"])
            seed = int(f["scene"])
            ids = np.maximum(0,bodies(f["objects"]))
            poses.extend(f["positions"][:,0,0][:,ids])
            calls = f["call"]
            key.extend([(group,seed,i,c) for i,c in zip(calls,f["cell"],strict=True)])
        with np.load(src,allow_pickle=False) as f:
            if mode=="archive":
                full = np.column_stack((f["pose"],f["grip"]))
                commands.extend(full[f["start"][calls,None]+np.arange(data.END)])
            else:
                commands.extend(f["commands"][:4,:data.END])
    assert key==list(zip(d["task"],d["scene"],d["call"],d["cell"],strict=True))
    # Intercept only the final projection of the already specified motion.
    planned = {}
    for k in ("large","small"):
        with patch.object(data,"project",lambda z:z):
            path = data.actions(np.stack(commands),k)
        np.testing.assert_array_equal(project(path["tip"]),q[k]["tip"])
        np.testing.assert_array_equal(path["grip"],q[k]["grip"])
        planned[k] = path["tip"]
    pose = x["hand"][:,-1]
    start = pose[:,:3]+data.PINCH*Rotation.from_quat(pose[:,3:7],scalar_first=True).as_matrix()[:,:,2]
    np.testing.assert_allclose(project(start),x["past"][:,-1],atol=1.e-9)
    return start,planned,np.stack(poses)


def observable_gate(x,q,start,planned):
    """Use the identical finger and proximity rule in the two coordinate systems."""
    geom = learner.geometry(x,q)
    width = np.clip(2.*length(x["seen"][:,2,0,:,4:6]),4.,21.)
    close = (geom["distance"]<=width[:,None]+5.) & geom["valid"]
    acquired = close & (x["hand"][:,None,-1,7,None]>.32)
    step = np.diff(planned,axis=2,prepend=np.broadcast_to(start[:,None,None],planned[:,:,:1].shape))
    motion = (step*(q["grip"]>=.5)[...,None]).sum(2)*1000.
    return motion[:,:,None]*acquired[...,None]


def average(z,mask):
    return reduce_body(z.mean(1),mask)


def bounds(actual,teacher,position):
    """Use privileged information to distinguish the two limits of goal choice."""
    mm,px,desired = physical_cost(actual,teacher)
    match = select(actual["truth"],desired)
    mask = actual["mask"]
    initial,best = mm[:,0],mm.min(1)
    rel = actual["physical"][:,:,None]-teacher["physical"][:,None,1:]
    sight = normal(position[:,None]+.001*teacher["physical"][:,1:]-EYE)
    projected = dot(rel,sight[:,None])
    other = length(rel-projected[...,None]*sight[:,None])
    np.testing.assert_allclose(mm**2,other**2+projected**2,atol=1.e-9)
    picking = (mm*match).sum(1)
    future = mm-initial[:,None]
    harm = future>5.
    def pool(x):
        return average(x,mask)
    def chosen(x):
        return pool((match*x).sum(1))
    scores = dict(original=pool(initial),physical=pool(best),pixel=pool(picking),random=pool(mm.mean(1)),
                  perfect=pool(initial<1.e-6),gain1=pool(initial-best>=1.),gain5=pool(initial-best>=5.),
                  harm5=chosen(harm),opportunity=pool(initial-best),cost=pool(picking-initial),
                  lost=pool(picking-best),within=pool((picking-best)<1.e-5),
                  tie=pool((match>0.).sum(1)>1),exact=pool(best<1.e-6),
                  sight=chosen(np.abs(projected)*harm),parallel=chosen(projected**2*harm),
                  total=chosen(mm**2*harm),image=chosen(px),image_start=pool(px[:,0]))
    cases = ((match*harm).sum(1)*mask[:,None]).max((1,2))>0.
    return scores,cases


def oracle(root,phase):
    d,x,q,y = data.load(root,phase)
    key,w = group_matrix(d["task"],d["scene"],d["task"] if phase=="held" else d["scene"])
    _,_,position = auxiliary(root,phase,d,x,q)
    out = {}
    for k,other in (("large","small"),("small","large")):
        z,cases = bounds(y[k],y[other],position)
        result = summarize({"scores":z},w,phase in ("held","eval"))["scores"]
        out[k] = dict(scores=result,units=key.tolist(),cases=int(cases.sum()),n=len(cases),
                      visibility=result["parallel"][0]/max(1.e-12,result["total"][0]))
        print(phase,k,int(cases.sum()),out[k]["visibility"],[round(result[t][0],5)
              for t in ("original","physical","pixel","random","harm5","tie","within","exact")])
    return out


def design(root):
    directory = root/"midpoint-results"
    parent = assess.plan(root)
    current = dict(parent=parent,code=sha(__file__),source="Exploratory extension following the pixel-choice test.",
                   controls=METHODS,goals=GOALS,distances=SPREAD,eye=EYE.tolist(),
                   knowledge="Give the chooser a requested three-dimensional displacement in millimetres. "
                             "Estimate the local image projection at the measured finger position. "
                             "Compare using the projected target with adding a depth estimate from the arm.",
                   hand="For a nearby object and closure above .32, add the component of each proposed "
                        "hand displacement along the viewing ray during steps with closure at least .5.",
                   limits="Report the exact camera-coordinate and the physical best choices separately. "
                          "Supply all commands with the same initial measurement. Preserve the unchanged "
                          "command on a tie and average any other tied choices.",
                   grouping="Use complete paired layouts for source estimates and whole tasks for transfer. "
                            "Every source call, assigned color, goal, and individual fitted model remains "
                            "inside its original group for resampling.")
    p = directory/"depth-plan.json"
    content = json.dumps(current,indent=2,sort_keys=True)+"\n"
    if not p.exists():
        p.write_text(content)
    if p.read_text()!=content:
        raise ValueError("Changed physical comparisons")
    return sha(p)


def goals(teacher):
    n = len(teacher)
    out = dict(teacher=teacher[:,1:],hold=np.zeros((n,1,3,3)))
    axes = np.concatenate((np.eye(3),-np.eye(3)))
    for mm in SPREAD:
        out["axis"+str(int(mm))] = np.broadcast_to(axes[None,:,None]*mm,(n,6,3,3))
    return out


def costs(actual,targets):
    return {k:length(actual[:,:,None]-v[:,None]) for k,v in targets.items()}


def choose(estimated,targets,mm,mask):
    """Read the target vector, forecast the outcome, then reveal physical costs."""
    if estimated.shape[:3]!=(len(mask),mm.shape[1],3) or estimated.shape[-1]!=targets.shape[-1]:
        raise ValueError("Expected one vector for each movement and color")
    p = probability(length(estimated[:,:,None]-targets[:,None]))
    return average((p*mm).sum(1),mask)


def decision(x,q,projected,goal,cost,mask,start,path,cal):
    j,inv,ray = cal
    hand = observable_gate(x,q,start,path)
    plane = transform(inv,projected)
    spatial = lift(projected,hand,inv,ray)
    np.testing.assert_allclose(transform(j,spatial),projected,atol=1.e-6)
    out = {}
    for tag in GOALS:
        target,mm = goal[tag],cost[tag]
        planar = choose(projected,transform(j,target),mm,mask)
        out[tag] = np.stack((planar,choose(plane,target,mm,mask),choose(spatial,target,mm,mask)),axis=1)
    return np.stack(list(out.values()),axis=1)


def compare(root,phase,profile,practice,spec):
    d,x,actions,y = data.load(root,phase,profile)
    units,w = group_matrix(d["task"],d["scene"],d["task"] if phase=="held" else d["scene"])
    start,plans,positions = auxiliary(root,phase,d,x,actions)
    cal = calibration(start)
    tag = phase+"-"+str(len(start)//4) if phase=="source" else phase
    folder = root/"midpoint-results"
    file = folder/(tag+"-"+practice+"-"+str(profile)+".npz")
    summary = dict(parent=sha(file),protocol=spec,units=units.tolist(),count=len(start))
    saved = dict(protocol=spec,parent=sha(file),**d,methods=METHODS,goals=GOALS,
                 coordinates=("planar","flat","spatial"))
    with np.load(file,allow_pickle=False) as f:
        for k,v in d.items():
            np.testing.assert_array_equal(f[k],v)
        names = list(f["methods"])
        for k,other in (("large","small"),("small","large")):
            bank = f[k+"pred"].astype(float)
            truth = y[k]
            goal = goals(y[other]["physical"])
            mask = truth["mask"]
            cost = costs(truth["physical"],goal)
            baseline = observable_gate(x,actions[k],start,plans[k])
            table = {}
            for t,mm in cost.items():
                table[t] = dict(original=average(mm[:,0],mask),
                                grip=choose(baseline,goal[t],mm,mask),best=average(mm.min(1),mask))
            vals = []
            for name in METHODS:
                estimates = [decision(x,actions[k],pred,goal,cost,mask,start,plans[k],cal)
                             for pred in bank[:,names.index(name)]]
                vals.append(np.stack(estimates))
                avg = np.mean(vals[-1],axis=0)
                for j,t in enumerate(GOALS):
                    z = table[t]
                    z[name+"_planar"],z[name+"_flat"],z[name+"_spatial"] = avg[:,j].T
                    z[name+"_depth_effect"] = z[name+"_spatial"]-z[name+"_flat"]
                    z[name+"_difference"] = z[name+"_spatial"]-z["original"]
                    z[name+"_grip_change"] = z[name+"_spatial"]-z["grip"]
                    z[name+"_gap"] = z[name+"_spatial"]-z["best"]
            for t,z in table.items():
                z["effect_of_history"] = z["observed_spatial"]-z["current_spatial"]
                z["effect_of_update"] = z["local_spatial"]-z["current_spatial"]
                z["effect_of_video"] = z["surprise_spatial"]-z["observed_spatial"]
                z["error_vs_raw"] = z["surprise_spatial"]-z["visual_spatial"]
            saved[k] = np.stack(vals)
            summary[k] = summarize(table,w,phase in ("eval","held"))
            for t in GOALS:
                row = summary[k][t]
                print(k,t,[round(row[v][0],4) for v in ("original","best","grip","current_planar",
                        "current_flat","current_spatial","local_spatial","observed_spatial","surprise_spatial")],
                      flush=True)
    name = folder/("depth-"+tag+"-"+practice+"-"+str(profile))
    np.savez_compressed(name.with_suffix(".npz"),**saved)
    name.with_suffix(".json").write_text(json.dumps(summary,allow_nan=False,indent=1)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("phases",nargs="+",choices=("plan","eval","held","pilot","source"))
    p.add_argument("--limits",action="store_true")
    p.add_argument("--design",choices=("random","native"),default="random")
    p.add_argument("--profile",choices=(0,1),type=int,default=0)
    a = p.parse_args()
    spec = design(a.root)
    for phase in a.phases:
        if phase=="plan":
            continue
        if a.limits:
            result = oracle(a.root,phase)
            label = phase if phase!="source" else phase+"-"+str(result["large"]["n"]//4)
            out = a.root/"midpoint-results"/("limits-"+label+".json")
            out.write_text(json.dumps(dict(protocol=spec,**result),allow_nan=False,indent=1)+"\n")
        else:
            compare(a.root,phase,a.profile,a.design,spec)
