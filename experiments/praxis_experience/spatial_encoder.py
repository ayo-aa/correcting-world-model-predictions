"""Collect spatial features from frozen Praxis camera and forecast images.

Encode each image with a fresh temporal cache. The first three slots are
actual frames at steps 0, 3 and 9. The other three are the original forecast
at steps 3, 9 and 15. The module never encodes the later physical outcome.
Keep the full spatial array and the exact bfloat16 bit pattern.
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

from cpu_praxis import configure, log
from reliability_capture import PIXELS, TIMES, pool, sha
from reliability_encoder import encode

REAL = (0,3,9)
PRED = (3,9,15)
DIM = (192,7,26)


def signature():
    names = ("spatial_encoder.py","reliability_capture.py","reliability_encoder.py",
             "decoder_timing.py","cpu_praxis.py")
    code = [sha(Path(__file__).with_name(k)) for k in names]
    return hashlib.sha256("".join(code).encode()).hexdigest()


def pack(f):
    if f.shape!=DIM or f.dtype!=np.float32 or not np.isfinite(f).all():
        raise ValueError("Invalid float tensor")
    a = f.view(np.uint32)
    if np.any(a&65535):
        raise ValueError("Only bfloat16 values can be stored")
    return (a>>16).astype(np.uint16)


def unpack(bits):
    if bits.dtype!=np.uint16 or bits.shape[-3:]!=DIM:
        raise ValueError("Invalid stored tensor")
    x = (bits.astype(np.uint32)<<16).view(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Invalid bfloat16 value")
    return x


def observed(frame, predicted):
    if (frame.shape!=(3,)+PIXELS or predicted.shape!=frame.shape
            or frame.dtype!=np.uint8 or predicted.dtype!=np.uint8):
        raise ValueError("Expected three actual images and three forecasts")
    return np.concatenate([frame,predicted],axis=0)


def archived(src, ref):
    np.testing.assert_array_equal(ref["times"], PRED)
    for j,k in enumerate(ref["call"]):
        with np.load(src/f"call_{k:03d}.npz",allow_pickle=False) as f:
            np.testing.assert_array_equal(f["observed_tick"][list(REAL)],ref["tick"][j]+np.asarray(REAL))
            assert f["seed"]==ref["seed"][j]
            images = f["observed_canvas"][list(REAL)]
            predicted = f["predicted_canvas"][list(PRED)]
            np.testing.assert_array_equal(pool(images[0]),ref["now"][j])
            np.testing.assert_array_equal(pool(images[1:]),ref["before"][j,:2])
            np.testing.assert_array_equal(pool(predicted),ref["guess"][j])
            yield observed(images,predicted)


def crossed(f):
    np.testing.assert_array_equal(f["frames"], (*PRED,21))
    np.testing.assert_array_equal(f["readings"][:4], (3,4,9,10))
    np.testing.assert_array_equal(f["cells"][:4], [[0,0],[1,0],[0,1],[1,1]])
    assert f["metadata"].ndim==0
    for cell in range(4):
        images = np.stack([f["initial_camera"],f["observed"][cell,0],f["observed"][cell,2]])
        yield observed(images,f["imagined"][cell,:3])


def encode_set(rows,model,check=False):
    buffer = {}
    vectors,keys = [],[]
    for images in rows:
        data,labels = [],[]
        for im in images:
            name = hashlib.sha256(im.tobytes()).hexdigest()
            if name not in buffer:
                latent = encode(model,im[None],True)
                if latent.shape!=(1,192,1,7,26):
                    raise ValueError("Unexpected spatial feature map")
                bits = pack(latent[0,:,0])
                np.testing.assert_array_equal(unpack(bits),latent[0,:,0])
                if check and not buffer:
                    np.testing.assert_array_equal(encode(model,im[None],True),latent)
                buffer[name]=bits
            labels.append(name)
            data.append(buffer[name])
        vectors.append(np.stack(data))
        keys.append(labels)
    return np.stack(vectors),np.asarray(keys),len(buffer)


def run(root, out, mode, stride, offset, limit):
    if os.getenv("SLURM_JOB_GPUS") or not 0<=offset<stride or mode not in ("archive","cross"):
        raise ValueError("Use a valid CPU group")
    base = root/"runs"
    src = base/("experience-reliability-v1" if mode=="archive" else "experience-cross-v1")
    names = sorted(src.glob("*.npz"))
    if mode=="archive" and len(names)!=88:
        raise ValueError("Require 88 H100 episodes")
    folder = out/mode
    folder.mkdir(parents=True,exist_ok=True)
    code = signature()
    todo = []
    for p in names[offset::stride]:
        dest = folder/p.name
        if dest.is_file():
            with np.load(dest,allow_pickle=False) as old:
                assert str(old["code"])==code and str(old["source"])==sha(p)
        else:
            todo.append(p)
    if not todo:
        return
    from praxis.vae import Autoencoder
    model = Autoencoder.from_pretrained(root/"models/wan/Wan2.2_VAE.pth",device="cpu",decoder_impl="reference")
    job = os.environ["SLURM_JOB_ID"]
    end = int(os.environ["SLURM_JOB_END_TIME"])
    duration = 30.
    log("Encoder",code,"remaining",len(todo))
    for index,p in enumerate(todo[:limit]):
        start = time.time()
        if start+max(170.,duration*1.6)>end:
            log("Resume at",p.name)
            return
        if shutil.disk_usage(folder).free<10*1024**3:
            raise OSError("Insufficient shared storage")
        with np.load(p,allow_pickle=False) as f:
            ref = dict(f)
        if mode=="archive":
            rows = archived(base/"option-b-capture-v2"/p.stem,ref)
            call,group = ref["call"], np.zeros(len(ref["call"]),int)
        else:
            rows = crossed(ref)
            call,group = np.repeat(json.loads(str(ref["metadata"]))["call"],4),np.arange(4)
        bits,keys,unique = encode_set(rows,model,index==0)
        assert bits.shape==(len(call),6,*DIM)
        if mode=="cross":
            np.testing.assert_array_equal(keys[[0,1],3:],keys[[2,3],3:])
        final = folder/p.name
        tmp = final.with_suffix("."+job+".partial")
        with tmp.open("xb") as stream:
            np.savez_compressed(stream,images=keys,representation=bits,code=code,
                                real=REAL,forecast=PRED,source=sha(p),call=call,cell=group,job=job)
        if final.exists():
            raise FileExistsError(final)
        tmp.replace(final)
        elapsed = time.time()-start
        duration = max(duration,elapsed)
        log(index+1,"of",len(todo),p.name,unique,"frames",round(elapsed,2),"s",final.stat().st_size)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("mode",choices=("cross","archive"))
    p.add_argument("stride",type=int)
    p.add_argument("offset",type=int)
    p.add_argument("--limit",type=int)
    a = p.parse_args()
    with tempfile.TemporaryDirectory(prefix="praxis-frame-",dir="/tmp") as d:
        configure(Path(d),int(os.environ["SLURM_CPUS_PER_TASK"]))
        run(a.root,a.out,a.mode,a.stride,a.offset,a.limit)
