"""Offline test of directionally meaningful video-to-action coupling.

Change the speed of an executed 21-frame clip while fixing both endpoints.
Use the policy's built-in oracle_video path with identical action noise and
video noise. The first sampler pass gets pure noise in both conditions. The
second gets the indicated blend of the supplied latent and the shared noise.
Future images are privileged. They never represent a deployable controller.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import numpy as np

import cpu_praxis as cpu

M=21
AMOUNT=2
NAMES=("stack_three_blocks","peg_in_hole_6mm")
PILOTS=tuple(f"{t}-{s}" for s in range(2000,2004) for t in NAMES)
CONDITIONS=("reference","earlier","later","null_earlier","null_later","repeat")


def phases():
    k=np.arange(M)
    step=np.rint(AMOUNT*np.sin(np.pi*k/(M-1))**2).astype(int)
    steps=np.stack([k+step,k-step])
    assert np.all(steps[:,0]==0) and np.all(steps[:,-1]==M-1)
    assert np.all(np.diff(steps,axis=1)>=0)
    return steps


def perturb(early,late,seed):
    """Reflect randomly selected latent channels and preserve perturbation energy."""
    assert early.shape==late.shape and len(early.shape)==5 and early.shape[0]==1
    mean=(early+late)*.5
    shift=(early-late)*.5
    draw=np.random.default_rng(seed+375502)
    signs=np.ones(early.shape[1],np.float32)
    signs[draw.permutation(len(signs))[:len(signs)//2]]=-1.
    delta=signs[None,:,None,None,None]*shift
    return mean+delta,mean-delta


def alignment(a,b):
    """Projection, cosine, RMS amplitude in millimeters and residual error."""
    x,y=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    assert x.shape==y.shape and x.shape==(M,3)
    dot=(x*y).sum()
    energy=(y*y).sum()
    if energy<1.e-10:raise ValueError("No movement to retime")
    scale=dot/energy
    cosine=dot/max(1.e-15,np.linalg.norm(x)*np.linalg.norm(y))
    def rms(z):return 1000.*np.sqrt(np.square(z).sum(1).mean())
    return np.array([scale,cosine,rms(x),rms(y),rms(x-y)])


def original(archive,name):
    scene=archive/name
    meta=json.loads((scene/"summary.json").read_text())
    with np.load(scene/"call_000.npz",allow_pickle=False) as f:
        assert int(f["depth"])==0
        np.testing.assert_array_equal(f["executed_row"],np.arange(M))
        np.testing.assert_array_equal(f["observed_tick"],np.arange(M+1))
        return dict(tiles=f["observed_canvas"][:M],pose=f["observed_pose"][:M],
          grip=f["observed_grip"][:M],request=np.column_stack([f["proposed_pose"],f["proposed_grip"]]),
          prompt=meta["prompt"],source_job=meta["job_id"],seed=int(f["seed"]))


def sample(pipe,x,session,known,oracle):
    from praxis import single_arm
    # Disable only the final rendering pass. Earlier video flows and all
    # action calls use the checkpoint settings and the two original noise draws.
    _,actions=pipe.policy.sample_window_joint(text=known[0],text_uncond=known[1],
          anchor=x.anchor,cleans=x.cleans,proprio_all=x.proprio_all,
          seed=session.seed+x.chunk_index,settings=session.sampler,oracle_video=oracle,
          skip_last_video=True,ctx_cache=session.ctx_cache,overlap_expert=False,pair_cfg=False)
    norm,rel=session.state.decode_actions(x,actions)
    raw=session.state.rel_to_wire(rel,x.pose8_now)
    pose,grip=single_arm.wire_to_arrays(raw)
    data=np.column_stack([pose,grip])
    assert data.shape==(M,13) and np.isfinite(data).all() and np.isfinite(norm).all()
    return data,norm


def code():
    return {n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
            for n in ("cpu_praxis.py","timing_probe.py")}


def case(pipe,archive,name,out,stop):
    import torch
    from praxis import single_arm
    from praxis.sampler import window_time_grid
    r=original(archive,name)
    t=r["tiles"]
    obs=cpu.observation(t[:1],r["pose"][:1],r["grip"][:1])
    s=pipe.session(prompt=r["prompt"],seed=r["seed"],max_context_chunks=1,exec_horizon=24)
    s.pair_cfg=False
    s.overlap_expert=False
    x=s.state.prepare(obs,None)
    assert x.chunk_index==0 and x.depth==0
    cpu.log(name,"pose and starting frame encoded")
    known=(pipe.encode_text(x.prompt),pipe.encode_uncond_text() if s.sampler.guided else None)
    grid=window_time_grid(s.sampler.num_steps,s.sampler.t_shift)
    np.testing.assert_allclose(grid,[1,25./27,0.])
    cpu.log(name,"prompt encoded",grid)
    seq=phases()
    commands=[];normal=[];elapsed=[]
    z=[None]
    for j,label in enumerate(CONDITIONS):
        if time.time()+max(120.,1.35*max(elapsed,default=0.))>stop:return False
        if j==1:
            for k,indices in enumerate(seq):
                frames=t[indices]
                tiles=single_arm.tile_clip(frames[:,:,:416],frames[:,:,416:],224,416)
                np.testing.assert_array_equal(tiles[0].permute(1,2,3,0).byte().numpy(),frames)
                v=pipe.vae.encode(tiles).float()
                assert v.shape[:3]==(1,192,6) and torch.isfinite(v).all()
                z.append(v)
                cpu.log(name,"clip",k,"encoded")
            a,b=perturb(z[1].numpy(),z[2].numpy(),r["seed"])
            z.extend([torch.from_numpy(a),torch.from_numpy(b),z[1]])
            torch.testing.assert_close(torch.linalg.norm(z[1]-z[2]),torch.linalg.norm(z[3]-z[4]),
                                       rtol=2.e-5,atol=1.e-6)
        now=time.monotonic()
        u,n=sample(pipe,x,s,known,z[j])
        elapsed.append(time.monotonic()-now)
        commands.append(u)
        normal.append(n)
        drift=1000.*np.linalg.norm(u[:,:3]-r["request"][:,:3],axis=1)
        cpu.log(name,label,"mean deviation from H100 in mm",round(float(drift.mean()),5),
                "seconds",round(elapsed[-1],2))
        with (out/(name+".partial")).open("wb") as stream:
            np.savez_compressed(stream,commands=np.stack(commands),normalized=np.stack(normal),timing=elapsed,
                   conditions=CONDITIONS[:j+1],seed=r["seed"],reference=r["request"],motion=r["pose"],
                   phases=seq,source_job=r["source_job"],grid=grid,source=json.dumps(code()))
        (out/(name+".partial")).replace(out/(name+".npz"))
    assert s.state.chunk_index==0
    df=commands[1][:,:3]-commands[2][:,:3]
    target=r["request"][seq[0],:3]-r["request"][seq[1],:3]
    cpu.log(name,"projection / cosine / response / target / discrepancy mm",alignment(df,target))
    return True


def main(root,stop):
    threads=int(os.environ["SLURM_CPUS_PER_TASK"])
    out=root/"runs"/("experience-tempo-"+os.environ["SLURM_JOB_ID"])
    archive=root/"runs"/"option-b-capture-v2"
    out.mkdir(exist_ok=False)
    if shutil.disk_usage(root).free<12*1024**3:raise OSError("Shared storage reserve")
    if shutil.disk_usage("/tmp").free<2*1024**3:raise OSError("Local scratch unavailable")
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    os.environ["TORCH_COMPILE_DISABLE"]="1"
    with tempfile.TemporaryDirectory(prefix="praxis-tempo-",dir="/tmp") as temp:
        cpu.configure(Path(temp),threads)
        import torch
        cpu.validate()
        cfg=json.loads((archive/"settings.json").read_text())["config"]
        with torch.inference_mode(),cpu.reference():
            pipe=cpu.load(root,cfg)
            for name in PILOTS:
                if time.time()>stop-240 or shutil.disk_usage(root).free<8*1024**3:break
                if not case(pipe,archive,name,out,stop):break
        if not list(out.glob("*.npz")):raise RuntimeError("No usable samples")
        cpu.log("Completed processing",len(list(out.glob("*.npz"))),"initial calls")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    a=p.parse_args()
    main(a.root,int(os.environ["SLURM_JOB_END_TIME"])-90)
