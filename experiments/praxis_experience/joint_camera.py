"""Render verified pilot branches through follow-up using the original CPU simulator."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import tempfile
import numpy as np
from collect_response import sha,SETTINGS_SHA
from joint_response import mechanics,controller,require
from software_views import prepare,simulation


def render(env,src,out,identity):
    require(sha(src)==identity["sha"],"Archive changed")
    with np.load(src) as z:
        m=json.loads(str(z["metadata"]))
        obs=env.reset(m["scene"])
        requests=z["request"]
        edits=z["edit"]
        q,v=z["qpos"],z["qvel"]
        check=0
        frames=np.empty((len(q),2,288,512,3),np.uint8)
        def active(a,b,x,ratio):
            return edits[len(log)]
        with ExitStack() as ctx:
            log=ctx.enter_context(controller(env.arm,policy=active))
            for t in range(len(q)):
                np.testing.assert_array_equal(q[t],env.data.qpos)
                np.testing.assert_array_equal(v[t],env.data.qvel)
                frames[t,0]=obs.exterior
                frames[t,1]=obs.wrist
                if t==m["stop"]:
                    require(env.summary()==m["summary"],"The official outcome differs")
                if t<len(requests):
                    if t==m["shift"]:
                        ctx.enter_context(mechanics(env.arm,z["truth"]))
                    cmd=requests[t]
                    obs=env.step(cmd[:12],float(cmd[12]))
        require(m["after"]==env.summary(),"The follow-up outcome differs")
        # Compare every rendered camera history to the original sensor tensors.
        for i,(start,*_) in enumerate(z["steps"]):
            for j,key in enumerate(("image.exterior","image.wrist")):
                ix=m["observation_keys"][i].index(key)
                original=z[f"obs_{i:03d}_{ix}"]
                seq=np.arange(start-len(original)+1,start+1)
                np.testing.assert_array_equal(original,frames[seq.clip(min=0),j])
                check+=len(seq)
        result=dict(source=sha(src),scene=m["scene"],method=m["method"],frames=len(q),checked=check,
                    hit=m["hit"],stop=m["stop"],confirmed=m["confirmed"],continuous=m["continuous"])
    file=out/src.name
    np.savez_compressed(file,frames=frames)
    print(result,flush=True)
    return dict(result,file=file.name,sha=sha(file))


def run(root,case,audit,out):
    config=root/"runs/option-b-capture-v2/settings.json"
    require(sha(config)==SETTINGS_SHA and not os.environ.get("SLURM_JOB_GPUS"),"Use the original CPU simulator")
    cfg=json.loads(config.read_text())["config"]
    verified=json.loads((audit/"complete.json").read_text())
    require(verified["source"]==sha(case/"complete.json") and verified["count"]==3 and
            verified["states"]==490 and verified["observations"],"Expected the fully verified pilot")
    out.mkdir(exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="joint-view-") as temp:
        prepare(Path(temp),threads=4)
        with simulation(cfg,"lift_cube") as env:
            rows=[render(env,case/r["file"],out,r) for r in verified["rows"]]
    (out/"complete.json").write_text(json.dumps(dict(source=sha(audit/"complete.json"),rows=rows,
        program=sha(Path(__file__)),job=os.environ["SLURM_JOB_ID"]),indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("root","case","audit","out"):
        parser.add_argument(k,type=Path)
    run(**vars(parser.parse_args()))
