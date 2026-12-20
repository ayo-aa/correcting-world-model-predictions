"""Prepare an isolated copy of the December split release for a pair of 48 GB GPUs.

A CPU transfer on each boundary keeps the PyTorch autograd path intact.
The staged files never modify the original installation or the vendor sources.
"""
from pathlib import Path
import argparse
import hashlib
import shutil
import subprocess


def replace(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f"Expected one occurrence of {old!r}")
    return text.replace(old, new)


def stage(source, out):
    if out.exists():
        raise FileExistsError(out)
    batch = "cluster/praxis_split.sbatch"
    library = "nndl_research/correction/distributed.py"
    original = (source / batch).read_bytes()
    if hashlib.sha256(original).hexdigest() != "dc95e93d925865c3d6aa3267196f913b1bd34d17de79af815ab9d312dae88875":
        raise RuntimeError("Check revision of split pilot before staging")
    code = (source / library).read_text()
    code = replace(code, "original(x.to(device), **kwargs)", "original(x.cpu().to(device), **kwargs)")
    code = replace(code, "return output.to(primary)", "return output.cpu().to(primary)")
    code = replace(code, 'version="sequential-ffn-v1", world_size=len(devices)',
                   'version="staged-host-ffn-v2", world_size=len(devices)')
    compile(code, library, "exec")
    script = original.decode()
    script = replace(script, 'source "$NNDL_SOURCE/cluster/environment.sh"', '''source "$NNDL_SOURCE/cluster/environment.sh"
if (( $(df -Pk "$NNDL_ROOT" | awk 'NR==2{print $4}') < 12582912 )); then
    echo "Insufficient storage for native pilot and caches" >&2
    exit 2
fi''')
    script = replace(script, 'export PRAXIS_CACHE_DIR="$NNDL_ROOT/cache/praxis-split-cu130"',
                     'export PRAXIS_CACHE_DIR="$NNDL_ROOT/cache/experience-split-cu130-$SLURM_JOB_ID"')
    script = replace(script, "        if 'A6000' not in device.name or not torch.cuda.is_bf16_supported():",
                     """        if (not any(part in device.name for part in ('A6000','L40')) or
                device.total_memory < 43 * 1024**3 or not torch.cuda.is_bf16_supported()):""")
    script = replace(script, "The pilot requires two BF16-capable A6000 GPUs.",
                     "The pilot requires two BF16-capable 48GB L40, L40S or A6000 GPUs.")
    start = script.index("x = torch.ones((16, 16)")
    stop = script.index("ctx = mujoco.GLContext", start)
    script = script[:start] + """print('Peer access', torch.cuda.can_device_access_peer(0,1), torch.cuda.can_device_access_peer(1,0))
def verify(left, right, dtype):
    x = torch.ones((16, 16), dtype=dtype, device=left, requires_grad=True)
    y = x.cpu().to(right)
    z = (y @ y).cpu().to(left)
    z.sum().backward()
    actual = x.grad.cpu()
    correct = torch.equal(actual, torch.full_like(actual,32)) and torch.all(z.cpu()==16).item()
    print('Staged forward and backward',left,right,dtype,actual.amin().item(),actual.amax().item(),correct)
    if not correct:
        raise RuntimeError('Staged transfer failed the analytic gradient or forward check')
for dtype in (torch.float32,torch.bfloat16):
    for a,b in ((0,0),(1,1),(0,1),(1,0)):
        verify(f'cuda:{a}', f'cuda:{b}',dtype)
x = torch.arange(16384,dtype=torch.float32).reshape(128,128).bfloat16()
assert torch.equal(x.to('cuda:0').cpu().to('cuda:1').cpu(), x)
""" + script[stop:]
    shutil.copytree(source, out, symlinks=True)
    (out / library).write_text(code)
    (out / batch).write_text(script)
    subprocess.run(["bash","-n",str(out / batch)], check=True)
    for f in (batch,library):
        print(f,hashlib.sha256((out / f).read_bytes()).hexdigest())


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("source", type=Path)
    args.add_argument("output", type=Path)
    ns = args.parse_args()
    stage(ns.source, ns.output)
