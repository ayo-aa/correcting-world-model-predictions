"""Test whether retiming Praxis's own video can steer its native action head.

Use the original two Euler steps. At the second one, keep the sampled video
noise, action input, prompt, robot state and context fixed. Add a temporal
difference from the model's own clean estimate to the input of the visual
encoder, scaled by the clean fraction of the noisy video. Re-evaluate just
the query and action expert. An explicit unchanged pass must reproduce the
native commands exactly. Measured future frames never enter this procedure.
"""
from __future__ import annotations
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from unittest.mock import patch

import numpy as np
import cpu_praxis as cpu

TASKS=("stack_three_blocks","peg_in_hole_6mm")
PILOTS=tuple(f"{k}-{j}" for j in range(2000,2004) for k in TASKS)
HELD=tuple(f"{k}-{j}" for j in range(2200,2208) for k in TASKS)
STEPS=21
CELLS=("reference","unchanged","first_plus","first_minus","sham_plus","sham_minus",
       "final_plus","final_minus","final_sham_plus","final_sham_minus",
       "half_plus","half_minus","double_plus","double_minus","repeat")
T=25./27.


def timing(z,scale=2.):
    """Central temporal difference with fixed endpoints, in units of camera frames."""
    x=np.asarray(z)
    if x.ndim!=5 or x.shape[2]!=6 or not 0.<scale<=4.:raise ValueError("Six time bins at four frames per bin")
    v=np.sin(np.linspace(0.,np.pi,6))**2
    v[[0,-1]]=0.
    w=(v*scale/8.).astype(x.dtype)[None,None,:,None,None]
    return w*(np.roll(x,-1,axis=2)-np.roll(x,1,axis=2))


def reflect(d,seed):
    """Reflect half the channels of a change without changing component magnitudes."""
    if d.ndim!=5 or d.shape[1]%2:raise ValueError("Expected an even channel count")
    rng=np.random.default_rng(int(seed)+375502)
    signs=np.ones(d.shape[1],d.dtype)
    signs[rng.permutation(len(signs))[:len(signs)//2]]=-1.
    return d*signs[None,:,None,None,None]


def schedule(first,final,seed):
    u=timing(first)
    v=timing(final)
    x=reflect(u,seed)
    y=reflect(v,seed)
    z=np.zeros_like(u)
    vals=(None,z,u,-u,x,-x,v,-v,y,-y,.5*u,-.5*u,2.*u,-2.*u,u)
    assert len(CELLS)==len(vals)
    return dict(zip(CELLS,vals))


def source():
    return {k:hashlib.sha256(Path(__file__).with_name(k).read_bytes()).hexdigest()
            for k in ("cpu_praxis.py","native_tempo.py")}


def pool(features,kw):
    start,length=kw["noised_span"]
    frames=kw["frames_per_chunk"]
    width=kw["tokens_per_frame"]
    end=start+length
    assert length==frames*width and kw["n_chunks"]==1
    return np.stack([tap[0,end-length:end].reshape(frames,width,-1).float().mean(1).numpy()
                     for tap in features])


class SecondPass:
    """Capture the exact detached inputs to the conditional second step on CPU."""

    def __init__(self,pipe,session,prepared):
        self.pipe=pipe
        self.session=session
        self.x=prepared
        if prepared.depth!=0 or prepared.chunk_index!=0:raise ValueError("Expected a fresh session")
        self.expert_inputs=[]
        self.frames=[]
        self.guided=[]
        self.features=[]

    def sample(self):
        import torch
        from praxis import model
        from praxis.sampler import seeded_normal,VIDEO_SALT,window_time_grid
        p=self.pipe.policy
        tr=p.backbone
        s=self.session
        assert not (s.pair_cfg or s.overlap_expert or s.sampler.cfg_batched)
        assert s.sampler.cfg_scale==1. and s.sampler.cfg_video_scale==4.
        np.testing.assert_allclose(window_time_grid(s.sampler.num_steps,s.sampler.t_shift),[1.,T,0.])
        original=tr.forward_chunk_causal
        head=model.run_expert_on_taps_k
        merge=model.guidance_combine

        def trunk(*a,**kw):
            self.frames.append((a,kw))
            return original(*a,**kw)

        def expert(module,taps,emb,rope,**kw):
            self.expert_inputs.append((module,kw))
            self.features.append(pool(taps,kw))
            return head(module,taps,emb,rope,**kw)

        def combine(*a,**kw):
            result=merge(*a,**kw)
            if result.ndim==5:self.guided.append(result)
            return result

        with ExitStack() as ctx:
            ctx.enter_context(patch.object(tr,"forward_chunk_causal",trunk))
            ctx.enter_context(patch.object(model,"run_expert_on_taps_k",expert))
            ctx.enter_context(patch.object(model,"guidance_combine",combine))
            video,actions,_=s._sample(self.x)
        assert len(self.frames)==4 and len(self.guided)==2 and len(self.expert_inputs)==2
        assert video.dtype==torch.float32 and tuple(video.shape[:3])==(1,192,6)
        noise=seeded_normal(video.shape,s.seed,VIDEO_SALT)
        self.first=noise-self.guided[0]
        self.middle=noise+(T-1.)*self.guided[0]
        self.final=video
        self.args,self.kw=self.frames[2]
        self.module,self.props=self.expert_inputs[1]
        assert self.props["noised_actions"].shape[0]==1
        assert self.args[2] is None and self.kw["decode"]
        assert torch.equal(self.middle.to(self.args[3].dtype),self.args[3])
        assert torch.equal(noise.to(self.args[3].dtype),self.frames[0][0][3])
        assert torch.equal(video,self.middle-T*self.guided[1])
        self.baseline=actions
        self.changes=schedule(self.first.numpy(),video.numpy(),s.seed)
        return actions

    def apply(self,name):
        import torch
        from praxis import model
        if name=="reference":return self.baseline,0.
        dx=torch.from_numpy(self.changes[name])
        # Leave the independent noise contribution untouched.
        updated=(self.middle+(1.-T)*dx).to(self.args[3].dtype)
        art=(updated.float()-self.args[3].float()).norm().item()
        if name=="unchanged":assert torch.equal(updated,self.args[3])
        a=(*self.args[:3],updated,*self.args[4:])
        out=self.pipe.policy.backbone.forward_chunk_causal(*a,**dict(self.kw,decode=False))
        tap=out.taps
        kw=dict(self.props,global_spans=tap.global_spans,noised_span=tap.noised_span,
                clean_span=tap.clean_span,frames_per_chunk=tap.frames_per_chunk,
                tokens_per_frame=tap.tokens_per_frame)
        velocity=model.run_expert_on_taps_k(self.module,tap.taps,tap.embeddings,tap.rope_ids,**kw)
        action=self.props["noised_actions"]-T*velocity.float()
        if name=="unchanged" and not torch.equal(action,self.baseline):
            gap=(action-self.baseline).abs().max().item()
            raise ValueError(f"Nonzero control error {gap}")
        return action,art


def command(s,x,act):
    from praxis import single_arm
    rows,rel=s.state.decode_actions(x,act)
    wire=s.state.rel_to_wire(rel,x.pose8_now)
    poses,grip=single_arm.wire_to_arrays(wire)
    result=np.column_stack([poses,grip])
    if result.shape!=(STEPS,13) or not np.isfinite(result).all() or not np.isfinite(rows).all():
        raise ValueError("Invalid action")
    return result,rows


def compare_taps(a,b):
    assert a.shape==b.shape and a.ndim==4 and a.shape[0]==2
    def dot(x,y):return np.einsum("stij,stij->st",x.astype(float),y.astype(float))
    return np.stack([dot(a,b)/np.sqrt(dot(a,a)*dot(b,b)),np.sqrt(dot(a-b,a-b)/dot(b,b))])


def case(pipe,archive,key,out,end):
    import torch
    from praxis import single_arm
    folder=archive/key
    info=json.loads((folder/"summary.json").read_text())
    with np.load(folder/"call_000.npz",allow_pickle=False) as ref:
        tiles=ref["observed_canvas"][:1]
        obs=cpu.observation(tiles,ref["observed_pose"][:1],ref["observed_grip"][:1])
        seed=int(ref["seed"])
        assert seed==1000*int(info["scene_seed"]) and int(ref["depth"])==0
        expected=single_arm.tile_clip(obs["image.exterior"],obs["image.wrist"],224,416)
        np.testing.assert_array_equal(expected[0].permute(1,2,3,0).byte().numpy(),tiles)
        s=pipe.session(prompt=info["prompt"],seed=seed,control_mode="droid_impedance",
                       max_context_chunks=1,exec_horizon=24,skip_last_video=False)
        s.pair_cfg=False
        s.overlap_expert=False
        x=s.state.prepare(obs,None)
        engine=SecondPass(pipe,s,x)
        cpu.log(key,"starting native sample")
        t=time.monotonic()
        engine.sample()
        cpu.log(key,"native sample complete in",round(time.monotonic()-t,2))
        # Only the diagnostic reads any saved H100 outputs.
        reference=np.column_stack([ref["proposed_pose"],ref["proposed_grip"]])
        base_rows=ref["normalized_action"]
        taps=compare_taps(np.stack(engine.features),ref["encoder_features"])
        cpu.log(key,"cosine of mean visual features by pass and layer",taps[0])
    results=[];norm=[];amplitude=[];elapsed=[];replayed=None
    destination=out/f"{key}.npz"
    stem=destination.with_suffix(".partial")
    for i,label in enumerate(CELLS):
        if time.time()>end-60.:return False
        t=time.monotonic()
        u,size=engine.apply(label)
        if label=="repeat":assert torch.equal(u,replayed)
        if label=="first_plus":replayed=u.clone()
        positions,scaled=command(s,x,u)
        results.append(positions);norm.append(scaled);amplitude.append(size)
        elapsed.append(time.monotonic()-t)
        if i==0 or i%2==1 or i+1==len(CELLS):
            with stem.open("wb") as f:
                np.savez_compressed(f,commands=results,normalized=norm,amplitudes=amplitude,
                    timing=elapsed,cells=CELLS[:i+1],reference=reference,reference_rows=base_rows,
                    tap_check=taps,seed=seed,record=info["job_id"],prompt=info["prompt"],
                    source=json.dumps(source()),task=info["task"],scene=info["scene_seed"])
            stem.replace(destination)
            shift=1000.*np.linalg.norm(results[-1][:,:3]-reference[:,:3],axis=1)
            cpu.log(key,label,"H100 distance mm",round(float(shift.mean()),4),"seconds",round(elapsed[-1],2))
    assert s.state.chunk_index==0
    return True


def main(root,names,end):
    dst=root/"runs"/("experience-native-tempo-"+os.environ["SLURM_JOB_ID"])
    dst.mkdir(exist_ok=False)
    if shutil.disk_usage(root).free<12*1024**3:raise OSError("Shared storage reserve")
    if shutil.disk_usage("/tmp").free<2*1024**3:raise OSError("Local scratch reserve")
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    os.environ["TORCH_COMPILE_DISABLE"]="1"
    with tempfile.TemporaryDirectory(prefix="praxis-native-",dir="/tmp") as cache:
        cpu.configure(Path(cache),int(os.environ["SLURM_CPUS_PER_TASK"]))
        import torch
        cpu.validate()
        archive=root/"runs"/"option-b-capture-v2"
        cfg=json.loads((archive/"settings.json").read_text())["config"]
        with torch.inference_mode(),cpu.reference():
            pipe=cpu.load(root,cfg)
            for key in names:
                if time.time()>end-240 or shutil.disk_usage(root).free<8*1024**3:break
                if not case(pipe,archive,key,dst,end):break
        if not list(dst.glob("*.npz")):raise RuntimeError("No usable native samples")
        cpu.log("Saved",len(list(dst.glob("*.npz"))),"native interventions")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--mode",choices=("pilot","held","all"),default="pilot")
    a=p.parse_args()
    names={"pilot":PILOTS,"held":HELD,"all":PILOTS+HELD}[a.mode]
    main(a.root,names,int(os.environ["SLURM_JOB_END_TIME"])-100)
