"""Collect paired *practice* movements from 64 H100 training episodes.

Fork each saved simulator state before executing one command from the
proposal. The learner observes colors and hand readings only for selected
movements. A separate audit checks all original physical states. Every
experimental movement is fixed before accessing an outcome.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np

from arm_branches import verify_frame
from color_evidence import PROFILES, FIELDS
from continuation_sensors import compress
from continuation_views import observe
from local_branches import snap, restore
from partial_execution import SETTINGS_SHA, sha
from software_views import prepare, simulation

STEPS = (3,9,15)
END = max(STEPS)
ELIGIBLE = 19
SEED = 352065
TASKS = ("peg_in_hole_6mm","stack_three_blocks")
MODES = ("proposal","plus","minus","advance","delay","open","close","mixed","curved")
CODES = ("contrast_practice.py","arm_branches.py","local_branches.py","color_evidence.py",
         "continuation_sensors.py","continuation_views.py","software_views.py","response_views.py")


def design():
    return dict(seed=SEED, times=STEPS, minimum=ELIGIBLE, modes=MODES, color=PROFILES, fields=FIELDS,
        settings=SETTINGS_SHA, code={k:sha(Path(__file__).with_name(k)) for k in CODES},
        tasks=TASKS, layouts=list(range(2100,2132)),
        sequence="At the initial command, test a signed spatial change, a timing change, a finger change "
                 "or a combination. Use only measured motion from chosen movements for learning.",
        verification="Restore the exact simulator state. Check all original positions and velocities. "
                     "Retain 3D positions only for verification and explicit ideal-sensor comparisons.",
        evaluation="Estimate how two untried Praxis samples differ, including actions with the same video.",
        controls="Restrict learners to equal observation counts, either paired at one state or from different states.")


def freeze(folder):
    folder.mkdir(parents=True,exist_ok=True)
    p = folder/"protocol.json"
    msg = json.dumps(design(),indent=2,sort_keys=True)+"\n"
    if not p.exists():
        tmp = p.with_suffix("."+os.getenv("SLURM_JOB_ID","local")+".tmp")
        tmp.write_text(msg)
        tmp.replace(p)
    if p.read_text()!=msg:
        raise ValueError("Different practice protocol")
    return sha(p)


def schedule(command,task,scene,k):
    if task not in TASKS or not 2100<=scene<2132 or k<0:
        raise ValueError("Limit practice to training episodes")
    if command.shape!=(ELIGIBLE,13) or not np.isfinite(command).all():
        raise ValueError("Provide the first 19 command rows")
    rng = np.random.default_rng([SEED,TASKS.index(task),int(scene),int(k)])
    radius = float(rng.choice([5.,11.,17.]))
    lag = int(rng.choice([1,2]))
    finger = float(rng.choice([.08,.16,.32]))
    sign = int(rng.choice([-1,1]))
    axes = rng.normal(size=(2,3))
    axes /= np.linalg.norm(axes,axis=1,keepdims=True)
    t = np.arange(END)
    x = np.clip(t/6.,0.,1.)
    ramp = 10.*x**3-15.*x**4+6.*x**5
    offset = .001*radius*ramp[:,None]*axes[0]
    m = np.repeat(command[None,:END],len(MODES),axis=0)
    m[1,:,:3] += offset
    m[2,:,:3] -= offset
    delta = np.rint(lag*ramp).astype(int)
    m[3] = command[t+delta]
    m[4] = command[t-delta]
    for j,g in ((5,-finger),(6,finger)):
        m[j,:,12] = np.clip(np.clip(command[:END,12],0.,1.)+g*ramp,0.,1.)
    m[7,:,:3] += offset
    m[7,:,12] = m[6 if sign>0 else 5,:,12]
    arc = np.sin(t*np.pi/(END-1))[:,None]
    m[8,:,:3] += offset*(1.-arc)+.001*radius*arc*axes[1]
    np.testing.assert_array_equal(m[0],command[:END])
    np.testing.assert_array_equal(m[:,0,:12],np.broadcast_to(command[0,:12],m[:,0,:12].shape))
    return m, np.r_[radius,lag,finger,sign,axes.ravel()]


def capture(env,renderer,tape,scene,task,names,read=observe,encode=compress):
    bodies = [env.model.body(name).id for name in names]
    env.reset(scene)
    assert env.prompt==str(tape["prompt"])
    def verify(t):
        verify_frame(env,tape,t,bodies)
    def advance(t):
        env.step(tape["pose"][t],float(tape["grip"][t]))
        verify(t+1)
    rows = []
    for k,(start,length) in enumerate(zip(tape["start"],tape["length"],strict=True)):
        verify(start)
        assert env.tick_count==start
        if length<ELIGIBLE:
            for t in range(start,start+length):
                advance(t)
            continue
        sl = slice(start,start+ELIGIBLE)
        command = np.column_stack((tape["pose"][sl],tape["grip"][sl]))
        movements,setting = schedule(command,task,scene,k)
        state = snap(env)
        images = [read(env,renderer)]
        n = len(movements)
        xyz = np.zeros((n,len(STEPS),len(bodies),3))
        hand = np.zeros((n,len(STEPS),8))
        flags = np.zeros((n,2),bool)
        for a in (*range(1,n),0):
            restore(env,state)
            for j,row in enumerate(movements[a],1):
                obs = env.step(row[:12],float(row[12]))
                if a==0:
                    verify(start+j)
                if j in STEPS:
                    col = STEPS.index(j)
                    xyz[a,col] = env.data.xpos[bodies]
                    hand[a,col] = np.r_[obs.ee_pose, obs.grip]
                    images.append(read(env,renderer))
            flags[a] = (env.arm.ik_misses>state[3],env.arm.bad_rows>state[4])
        tracks = encode(images)
        assert len(tracks)==1+len(STEPS)*n
        frames = np.roll(tracks[1:].reshape(n,len(STEPS),*tracks.shape[1:]),1,axis=0)
        for j in range(1,n):
            if np.array_equal(movements[j],movements[0]):
                for v in (frames,xyz,hand):
                    np.testing.assert_array_equal(v[j],v[0])
        if not all(np.isfinite(x).all() for x in (xyz,hand,tracks)):
            raise ValueError("Nonfinite replay")
        rows.append(dict(call=k,tick=start,sampler=tape["seed"][k],camera=frames,now=tracks[0],
                         sensor=hand,actual=xyz,commands=movements,parameters=setting,flags=flags))
        for t in range(start+END,start+length):
            advance(t)
    if not rows:
        raise ValueError("No complete training decisions")
    return {key:np.stack([r[key] for r in rows]) for key in rows[0]}


def run(root,out,stride,offset):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    settings = root/"runs/option-b-capture-v2/settings.json"
    if sha(settings)!=SETTINGS_SHA or not 0<=offset<stride<=32:
        raise ValueError("Check settings and shard index")
    cfg = json.loads(settings.read_text())["config"]
    spec = freeze(out)
    scenes = list(range(2100,2132))[offset::stride]
    print("Practice protocol",spec,"layouts",scenes,flush=True)
    end = int(os.environ["SLURM_JOB_END_TIME"])-340
    for begin in range(0,len(scenes),6):
        for task in TASKS:
            with simulation(cfg,task) as env:
                renderer = env.cameras
                env.cameras = None
                try:
                    for scene in scenes[begin:begin+6]:
                        if time.time()>end or shutil.disk_usage(out).free<10*1024**3:
                            return
                        start = time.monotonic()
                        name = f"{task}-{scene}.npz"
                        src = root/"runs/experience-tapes-v1"/name
                        dest = out/name
                        if dest.exists():
                            with np.load(dest,allow_pickle=False) as previous:
                                assert str(previous["protocol"])==spec and str(previous["source"])==sha(src)
                            continue
                        with np.load(src,allow_pickle=False) as f:
                            tape = dict(f)
                        info = json.loads(str(tape["info"]))
                        assert info["task"]==task and info["scene"]==scene and info["split"]=="train"
                        assert info["passed"] and info["maximum_error"]==0.
                        assert info["digest"]==str(tape["original_sha"])
                        names = [b for b in info["names"] if b!="board"]
                        z = capture(env,renderer,tape,scene,task,names)
                        assert len(z["call"])==info["eligible"]
                        tmp = dest.with_suffix("."+os.environ["SLURM_JOB_ID"]+".partial")
                        with tmp.open("xb") as f:
                            np.savez_compressed(f,**z,protocol=spec,source=sha(src),job=os.environ["SLURM_JOB_ID"],
                                                renderer=renderer.renderer,task=task,scene=scene,
                                                objects=names,modes=MODES,times=STEPS)
                        if dest.exists():
                            raise FileExistsError(dest)
                        tmp.replace(dest)
                        print(name,len(z["call"]),z["camera"].shape,round(time.monotonic()-start,2),flush=True)
                finally:
                    env.cameras=renderer


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--stride",type=int,default=1)
    p.add_argument("--offset",type=int,default=0)
    a=p.parse_args()
    if os.getenv("SLURM_JOB_GPUS") or int(os.environ["SLURM_CPUS_PER_TASK"])<2:
        raise ValueError("Use a CPU assignment")
    with tempfile.TemporaryDirectory(prefix="practice-forks-",dir="/tmp") as tmp:
        prepare(Path(tmp),min(4,int(os.environ["SLURM_CPUS_PER_TASK"])))
        run(a.root,a.out,a.stride,a.offset)
