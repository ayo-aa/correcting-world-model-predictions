"""Stage the guarded update from the immutable two-card pilot.

Run against an unmodified pair-r1 tree. The guard lives inside the checkpoint
callback. Compare fresh records on a pair against a single-card implementation.
"""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess


def change(s, before, after):
    if s.count(before) != 1:
        raise ValueError(f"Release mismatch for {before}")
    return s.replace(before, after)


def stage(base, out, routing):
    job = Path("cluster/praxis_split.sbatch")
    dist = Path("nndl_research/correction/distributed.py")
    engine = Path("nndl_research/native_pilot.py")
    pins = {job:"d290231191d2ac92a0e9313c08ee946f54a679ab6e3d8c3463941c563a312466",
            dist:"64bde7b08d3aee140991490e4edf8dd2a9785a58778f2e38069aa518818b1815",
            engine:"14cfe5a2542d06cf9ea9837f84f816f07d695a059209b83e88ad67cfe739a105"}
    for path, digest in pins.items():
        if hashlib.sha256((base/path).read_bytes()).hexdigest()!=digest:
            raise ValueError(f"Prior release changed: {path}")
    if out.exists():
        raise FileExistsError(out)
    guarded=routing.read_text()
    if "return checkpoint(run," not in guarded or "with torch.cuda.device(primary)" not in guarded:
        raise ValueError("The guard must run during backward recomputation")
    guarded=change(guarded,"original(x.to(device), **kwargs)","original(x.cpu().to(device), **kwargs)")
    guarded=change(guarded,"return output.to(primary)","return output.cpu().to(primary)")
    guarded=guarded.replace("sequential-ffn-v1", "device-guard-v3")
    main=change((base/engine).read_text(), "if split:\n            pipe.vae",
                "if count in (1, 2):\n            pipe.vae")
    launch=(base/job).read_text()
    launch=change(launch, 'export HF_HUB_OFFLINE=1 PRAXIS_LOAD_WORKERS=1',
                  'export HF_HUB_OFFLINE=1 PRAXIS_LOAD_WORKERS=1 NNDL_TRACE_RECOMPUTE=1 PYTHONDONTWRITEBYTECODE=1')
    launch=change(launch,'export PRAXIS_CACHE_DIR="$NNDL_ROOT/cache/experience-split-cu130-$SLURM_JOB_ID"',
        '''if [[ -w /tmp && $(df -Pk /tmp | awk 'NR==2{print $4}') -ge 4194304 ]]; then
    localcache=$(mktemp -d "/tmp/nndl-correction-$SLURM_JOB_ID.XXXXXXXX")
    export PRAXIS_CACHE_DIR="$localcache"
    trap 'rm -rf -- "$localcache"' EXIT
else
    export PRAXIS_CACHE_DIR="$NNDL_ROOT/cache/experience-split-cu130-$SLURM_JOB_ID"
fi''')
    # Use the explicit primary CUDA index even after a non-primary autograd callback.
    start=launch.index("if torch.cuda.device_count() != 2:")
    middle=launch.index("print('Peer access'",start)
    end=launch.index("ctx = mujoco.GLContext",middle)
    check=launch[middle:end]
    launch=launch[:start]+'''count = torch.cuda.device_count()
if count not in (1, 2):
    raise RuntimeError("Request one H100 or two 48 GiB cards")
for i in range(count):
    with torch.cuda.device(i):
        d = torch.cuda.get_device_properties(i)
        print("Assigned",i,d.name,d.total_memory)
        if not torch.cuda.is_bf16_supported() or d.total_memory < (75 if count==1 else 43)*1024**3:
            raise RuntimeError("Insufficient GPU memory or BF16 support")
if count == 2:
'''+''.join('    '+line+'\n' for line in check.splitlines())+launch[end:]
    launch=change(launch,'exec "$runtime/bin/python" -u scripts/run_native_pilot.py',
        '''visible=$("$runtime/bin/python" -c 'import torch; print(torch.cuda.device_count())')
if [[ $visible == 1 ]]; then updates=2; trial=1; else updates=1; trial=0; fi
"$runtime/bin/python" -u scripts/run_native_pilot.py''')
    launch=change(launch,"--updates 1 --seed 0", '--updates "$updates" --seed "$trial"')
    for path,src in ((engine,main),(dist,guarded)):
        compile(src,str(path),"exec")
    subprocess.run(["bash","-n"],input=launch,text=True,check=True)
    shutil.copytree(base,out,symlinks=True)
    for path,src in ((job,launch),(dist,guarded),(engine,main)):
        if (out/path).is_symlink():
            raise ValueError("Refuse to modify linked source")
        (out/path).write_text(src)
        print(path,hashlib.sha256(src.encode()).hexdigest())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("base","out","routing"):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    stage(args.base,args.out,args.routing)
