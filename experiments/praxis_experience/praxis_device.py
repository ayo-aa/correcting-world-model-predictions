"""Run frozen Praxis on one 80+ GB device using recorded observations."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

import cpu_praxis as cpu
from loop_plan import SETTINGS_SHA,sha


def verify():
    torch.cuda.init()
    assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
    prop = torch.cuda.get_device_properties(0)
    cpu.log(prop,torch.__version__,torch.version.cuda)
    assert prop.total_memory >= 75 * 1024**3
    # Check the routed expert operation before reading a large checkpoint.
    a=torch.randn((48,128),device="cuda",dtype=torch.bfloat16)
    w=torch.randn((3,128,128),device="cuda",dtype=a.dtype).transpose(1,2)
    counts=torch.tensor([16,32,48],device="cuda",dtype=torch.int32)
    got=torch._grouped_mm(a,w,counts)
    want=torch.cat([x@y for x,y in zip(a.split(16),w,strict=True)])
    cpu.log("Grouped MM",torch.isfinite(got).all().item(),(got-want).abs().max().item())
    assert torch.isfinite(got).all() and (got.float()-want).norm()/want.float().norm() < .02


def load(root):
    from praxis.pipeline import PraxisPipeline
    from praxis.model import SamplerSettings
    path=root/"runs/option-b-capture-v2/settings.json"
    assert sha(path)==SETTINGS_SHA
    cfg=json.loads(path.read_text())["config"]
    spec={k:v for k,v in cfg["sampler"].items() if k in SamplerSettings.__dataclass_fields__}
    weights=root/"models"
    cpu.log("Loading",spec)
    pipe=PraxisPipeline(checkpoint=weights/"praxis-1-droid",vae_weights=weights/"wan"/"Wan2.2_VAE.pth",
        text_encoder=weights/"Qwen3.5-2B",device="cuda:0",sampler=SamplerSettings(**spec),
        vae_decoder_impl="reference",encoder_attention_backend="triton",decoder_attention_backend="triton",
        action_cuda_graphs=False,nvfp4_moe_cuda_graphs=False)
    assert pipe.device.type=="cuda" and pipe.embodiment=="single_arm"
    cpu.log("Loaded",pipe.policy.dtype,torch.cuda.max_memory_allocated())
    return pipe,cfg


@torch.inference_mode()
def qualify(root):
    verify()
    from praxis import single_arm
    out=root/"runs"/("praxis-device-"+os.environ["SLURM_JOB_ID"])
    out.mkdir(exist_ok=False)
    pipe,_=load(root)
    results=[]
    with patch.object(single_arm,"_tile_view",cpu.keep_tiles), patch.object(single_arm,"TILE_U8_PINNED",False):
        for task in ("peg_in_hole_6mm","stack_three_blocks","peg_in_hole_6mm"):
            archive=root/"runs/option-b-capture-v2"/(task+"-2000")
            meta=json.loads((archive/"summary.json").read_text())
            with np.load(archive/"call_000.npz",allow_pickle=False) as f:
                obs=cpu.observation(f["observed_canvas"][:1],f["observed_pose"][:1],f["observed_grip"][:1])
                y=f["proposed_pose"]
                g=f["proposed_grip"]
                seed=int(f["seed"])
                canonical=f["observed_canvas"][:1]
            check=single_arm.tile_clip(obs["image.exterior"],obs["image.wrist"],224,416,device="cuda:0")
            np.testing.assert_array_equal(check[0].permute(1,2,3,0).byte().cpu().numpy(),canonical)
            session=pipe.session(prompt=meta["prompt"],seed=seed,control_mode="droid_impedance",
                                 max_context_chunks=1,exec_horizon=24,skip_last_video=True)
            session.pair_cfg=session.overlap_expert=False
            t=time.monotonic()
            cpu.log("Starting",task,seed,meta["job_id"])
            result=session.step(obs)
            pose,grip=single_arm.wire_to_arrays(result.commands)
            assert result.seed==seed and pose.shape==y.shape and grip.shape==g.shape
            drift=np.linalg.norm(pose[:,:3]-y[:,:3],axis=-1)*1000.
            assert np.isfinite(pose).all() and np.isfinite(grip).all()
            summary=dict(reference=str(meta["job_id"]),task=task,seed=seed,seconds=time.monotonic()-t,
                    position_mm=float(np.mean(drift)),max_position_mm=float(np.max(drift)),
                    grip_mae=float(np.abs(grip-g).mean()),peak_device=torch.cuda.max_memory_allocated(),
                    platform=torch.cuda.get_device_name(),code=sha(Path(__file__)))
            cpu.log(summary)
            np.savez_compressed(out/f"call-{len(results)}.npz",pose=pose,grip=grip,reference=y,reference_grip=g)
            results.append(summary)
    with np.load(out/"call-0.npz") as a,np.load(out/"call-2.npz") as b:
        repeat=bool(np.array_equal(a["pose"],b["pose"]) and np.array_equal(a["grip"],b["grip"]))
    cpu.log("Bitwise repeat",repeat)
    (out/"complete.json").write_text(json.dumps(dict(results=results,repeat=repeat),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    qualify(p.parse_args().root)
