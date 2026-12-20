"""CPU qualification of the frozen Praxis checkpoint against a saved H100 input.

Use PyTorch reference operations for the video VAE, attention and expert banks.
The input images are the archived camera tiles, and must not be resized again.
Numerical agreement must be measured before treating the CPU implementation as
a useful surrogate. This pilot never changes the checkpoint or GPU runtime.
"""
from __future__ import annotations
import argparse
from contextlib import ExitStack, contextmanager
from pathlib import Path
import hashlib
import json
import os
import resource
import shutil
import tempfile
import time
from unittest.mock import patch
import numpy as np

START=time.monotonic()


def log(*words):
    r=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2)
    print(f"{time.monotonic()-START:8.1f}s {r:5.1f} GiB",*words,flush=True)


def configure(scratch,threads):
    os.environ.update(HF_HOME=str(scratch/"hf"),HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
        TORCHINDUCTOR_CACHE_DIR=str(scratch/"inductor"),TRITON_CACHE_DIR=str(scratch/"triton"),
        XDG_CACHE_HOME=str(scratch/"xdg"),OMP_NUM_THREADS=str(threads),
        MKL_NUM_THREADS=str(threads),PRAXIS_LOAD_WORKERS="3",TOKENIZERS_PARALLELISM="false")
    assert threads<=len(os.sched_getaffinity(0))
    cpu=Path("/proc/cpuinfo").read_text().split("\n\n")[0]
    model=next((v for v in cpu.splitlines() if "model name" in v),"unknown CPU")
    log(model,threads,"threads","AMX",("amx_bf16" in cpu),"native AVX512 BF16",("avx512_bf16" in cpu))
    import torch
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(712393)
    log("torch",torch.__version__,"CPU capability",torch.backends.cpu.get_cpu_capability())


def grouped(rows,weights,offsets):
    """Reference segmented matrix multiplication for inference only."""
    import torch
    if rows.ndim!=2 or weights.ndim!=3 or rows.is_cuda or weights.is_cuda:
        raise ValueError("Expected CPU routed inference in row-major order")
    assert len(weights)==len(offsets) and rows.shape[1]==weights.shape[1]
    ends=offsets.tolist()
    assert ends[-1]==len(rows) and ends==sorted(ends)
    out=rows.new_empty((len(rows),weights.shape[-1]))
    start=0
    for i,end in enumerate(ends):
        if end>start:torch.mm(rows[start:end],weights[i],out=out[start:end])
        start=end
    return out


def attention(q,k,v,*,block_mask=None,scale=None,enable_gqa=False,kernel_options=None):
    """Apply the exact checkpoint mask with PyTorch scaled dot-product attention."""
    import torch
    import torch.nn.functional as F
    assert q.ndim==k.ndim==v.ndim==4 and not q.is_cuda
    if enable_gqa:
        assert q.shape[1]%k.shape[1]==0
        repeat=q.shape[1]//k.shape[1]
        k=k.repeat_interleave(repeat,1)
        v=v.repeat_interleave(repeat,1)
    if block_mask is None:
        return F.scaled_dot_product_attention(q,k,v,scale=scale)
    # In the single-item inference path the Praxis mask is shared by all heads.
    assert block_mask.shape[0]==block_mask.shape[1]==1
    qi=torch.arange(q.shape[2],device=q.device,dtype=torch.long)
    ki=torch.arange(k.shape[2],device=q.device,dtype=torch.long)
    z=qi.new_zeros(())
    mask=block_mask.mask_mod(z,z,qi[:,None],ki[None,:])
    assert mask.shape==(len(qi),len(ki)) and mask.dtype==torch.bool
    return F.scaled_dot_product_attention(q,k,v,attn_mask=mask[None,None],scale=scale)


def keep_tiles(frames,tile_h,tile_w,tol,antialias=False,device=None):
    import torch
    fr=np.asarray(frames)
    if fr.ndim==3:fr=fr[None]
    assert fr.shape[1:]==(tile_h,tile_w,3) and fr.dtype==np.uint8
    return torch.as_tensor(np.ascontiguousarray(fr),device=device).permute(0,3,1,2)


def validate():
    import torch
    from torch.nn.attention.flex_attention import create_block_mask
    rows=torch.randn(24,32)
    bank=torch.randn(4,32,11)
    lengths=[9,0,5,10]
    out=grouped(rows,bank,torch.tensor(lengths).cumsum(0))
    expected=torch.stack([x@bank[i] for x,i in zip(rows,np.repeat(np.arange(4),lengths))])
    torch.testing.assert_close(out,expected)
    def allowed(b,h,i,j):
        return ((j<=i)|(j==1))&((j%3==0)|(i==j))
    q=torch.randn(1,4,48,32);k=torch.randn(1,2,48,32);v=torch.randn_like(k)
    mask=create_block_mask(allowed,1,1,48,48,device="cpu")
    got=attention(q,k,v,block_mask=mask,enable_gqa=True)
    m=allowed(0,0,torch.arange(48)[:,None],torch.arange(48)[None,:])
    a=(q@k.repeat_interleave(2,1).transpose(-1,-2))/32**.5
    expected=a.masked_fill(~m,-torch.inf).softmax(-1)@v.repeat_interleave(2,1)
    torch.testing.assert_close(got,expected)
    log("Segmented experts and masked attention agree with elementary operations")


@contextmanager
def reference(pretiled=True):
    import torch
    from praxis import layers,action_expert,text_encoder,single_arm
    from praxis.vae import Autoencoder
    with ExitStack() as ctx:
        replacements=[(torch,"_grouped_mm",grouped),
               (layers,"_compiled_flex_attention",attention),
               (layers,"_compiled_flex_attention_dynamic",attention),
               (action_expert,"_compiled_flex_attention_dynamic",attention),
               (text_encoder,"pin_fla_kernels",lambda:{}),
               (Autoencoder,"encode",Autoencoder.encode_eager)]
        if pretiled:replacements.append((single_arm,"_tile_view",keep_tiles))
        for mod,symbol,value in replacements:ctx.enter_context(patch.object(mod,symbol,value))
        yield


def load(root,cfg):
    from praxis.pipeline import PraxisPipeline
    from praxis.model import SamplerSettings
    spec={k:v for k,v in cfg["sampler"].items() if k in SamplerSettings.__dataclass_fields__}
    log("Sampler",spec)
    weights=root/"models"
    pipe=PraxisPipeline(checkpoint=weights/"praxis-1-droid",vae_weights=weights/"wan"/"Wan2.2_VAE.pth",
             text_encoder=weights/"Qwen3.5-2B",device="cpu",sampler=SamplerSettings(**spec),
             vae_decoder_impl="reference",encoder_attention_backend="triton",
             decoder_attention_backend="triton",action_cuda_graphs=False,nvfp4_moe_cuda_graphs=False)
    assert pipe.device.type=="cpu" and pipe.embodiment=="single_arm"
    log("Loaded original weights on CPU",pipe.policy.dtype)
    return pipe


def observation(tiles,pose,grip):
    return {"image.exterior":tiles[:,:,:416],"image.wrist":tiles[:,:,416:],
              "robot_state.ee_pose":pose.astype("f4"),"grip":grip.astype("f4").reshape(-1,1),
              "descriptor":"praxis.sim"}


def qualify(root,out):
    import torch
    from praxis import single_arm
    archive=root/"runs"/"option-b-capture-v2"
    cfg=json.loads((archive/"settings.json").read_text())["config"]
    scene=archive/"peg_in_hole_6mm-2000"
    meta=json.loads((scene/"summary.json").read_text())
    with np.load(scene/"call_000.npz",allow_pickle=False) as f:
        obs=observation(f["observed_canvas"][:1],f["observed_pose"][:1],f["observed_grip"][:1])
        y=f["proposed_pose"];g=f["proposed_grip"];seed=int(f["seed"]);movie=f["predicted_canvas"]
        canonical=f["observed_canvas"][:1]
    with torch.inference_mode(),reference():
        tiles=single_arm.tile_clip(obs["image.exterior"],obs["image.wrist"],224,416)
        np.testing.assert_array_equal(tiles[0].permute(1,2,3,0).byte().numpy(),canonical)
        log("Verified exact input tiles",seed,meta["job_id"])
        pipe=load(root,cfg)
        s=pipe.session(prompt=meta["prompt"],seed=seed,max_context_chunks=1,exec_horizon=24)
        s.pair_cfg=False;s.overlap_expert=False
        x=s.state.prepare(obs,None)
        log("Encoded starting frame",x.depth,x.anchor.shape)
        pipe.encode_text(x.prompt)
        if s.sampler.guided:pipe.encode_uncond_text()
        log("Encoded instruction")
        def progress(module,inputs,output):
            log("Video encoder pass complete")
        hook=pipe.policy.backbone.encoder.register_forward_hook(progress)
        start=time.monotonic()
        video,actions,_=s._sample(x)
        elapsed=time.monotonic()-start
        hook.remove()
        wire=s.state.finish(x,actions)
        pose,grip=single_arm.wire_to_arrays(wire)
        assert pose.shape==y.shape and grip.shape==g.shape
        drift=np.linalg.norm(pose[:,:3]-y[:,:3],axis=-1)*1000.
        summary=dict(seed=seed,reference=str(meta["job_id"]),seconds=elapsed,
            position_mm=float(np.mean(drift)),max_position_mm=float(np.max(drift)),
            grip_mae=float(np.abs(grip-g).mean()),model_dtype=str(pipe.policy.dtype),
            source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        log("Actions",summary)
        assert np.isfinite(pose).all() and np.isfinite(grip).all()
        np.savez_compressed(out/"action.npz",pose=pose,grip=grip,reference=y,reference_grip=g,
                  video_latent=video.float().numpy(),summary=json.dumps(summary,allow_nan=False))
        frames=pipe.vae.decode(video).permute(0,2,3,1).contiguous().cpu().numpy()
        assert frames.shape==movie.shape
        summary.update(image_mae=float(np.mean(np.abs(frames.astype(float)-movie))),
                       duration=float(time.monotonic()-START))
        np.savez_compressed(out/"sample.npz",frames=frames,indices=np.arange(len(frames)))
        (out/"summary.json").write_text(json.dumps(summary,allow_nan=False,indent=2)+"\n")
        log("Qualified comparison complete",summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--test-only",action="store_true")
    a=p.parse_args()
    out=a.root/"runs"/("experience-cpu-praxis-"+os.environ["SLURM_JOB_ID"])
    if shutil.disk_usage(a.root).free<12*1024**3:raise OSError("Preserve shared storage")
    if shutil.disk_usage("/tmp").free<2*1024**3:raise OSError("Local scratch unavailable")
    out.mkdir(exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="nndl-praxis-",dir="/tmp") as scratch:
        configure(Path(scratch),int(os.environ["SLURM_CPUS_PER_TASK"]))
        validate()
        if not a.test_only:qualify(a.root,out)
