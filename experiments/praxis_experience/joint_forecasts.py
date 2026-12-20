"""Score sealed estimates on independent movements and prepare the current-episode comparator."""
from __future__ import annotations

import argparse
from pathlib import Path
import json

import numpy as np
import torch

import joint_identify as ji
import joint_model as jm
from joint_probes import machines
from joint_model import sha,check


def freeze(runs,locked,trained,dest,expected):
    torch.set_num_threads(1)
    manifest=locked/"locked.json"
    record=json.loads(manifest.read_text())
    check(sha(manifest)==expected and sha(locked/"estimates.npz")==record["sha"]
          and sha(trained/"complete.json")==record["models"],"Estimates or models have changed")
    check(all(sha(Path(__file__).with_name(k))==h for k,h in record["code"].items()),"Changed lock code")
    target=runs/"joint-probe-test-v1"
    x,y,rows=jm.read(target,"test")
    check([r["scene"] for r in rows]==record["targets"],"Target order mismatch")
    with np.load(locked/"estimates.npz",allow_pickle=False) as z:
        i=z["assignments"]
        j=np.arange(25)[None]
        a={k:z[k][i,j] for k in record["methods"]}
    # Information diagnostic. This arm receives the motor changes directly.
    a["informed"]=np.broadcast_to(machines("test"),a["gru"].shape)
    original=np.broadcast_to(x[:,None,0],y[:,:,0].shape)
    measurements=y[:,:,0].copy()
    delta=np.diff(original,axis=-2)
    err,command_err={},{}
    for k,theta in a.items():
        pred=ji.predict(original,measurements[:,:,0],theta)
        error=(pred-measurements[:,:,1:])*1000.
        err[k]=np.abs(error).mean((-1,-2))
        residual=theta-a["informed"]
        command_err[k]=np.abs(1000.*(-residual[:,:,0,None]+1.5*residual[:,:,1,None]*delta)).mean((-1,-2))
    # The local estimator is held back until all twelve physical responses have
    # occurred. Each execution process verifies the prefix exactly before use.
    sensor_noise=np.random.default_rng(record["local_noise_seed"]).normal(size=measurements[:,:,1:].shape)
    measurements[:,:,1:]+=jm.NOISE*sensor_noise
    a["local_gru"]=jm.infer(jm.load(trained,"gru"),original,measurements)
    a["local_physical"]=ji.infer(original,measurements)
    dest.mkdir(exist_ok=False)
    with (dest/"estimates.npz").open("xb") as f:
        np.savez_compressed(f,**a)
    with (dest/"errors.npz").open("xb") as f:
        np.savez_compressed(f,**err,**{"inverse_"+k:v for k,v in command_err.items()})
    report=dict(lock=expected,source=sha(target/"complete.json"),estimates=sha(dest/"estimates.npz"),
                error=sha(dest/"errors.npz"),targets=record["targets"],methods=list(a),
                programs={**record["code"],"joint_forecasts.py":sha(Path(__file__))},
                task=[r["task"] for r in rows],mean_mrad={k:float(v[:,1:].mean()) for k,v in err.items()},
                control_mrad={k:float(v[:,1:].mean()) for k,v in command_err.items()})
    path=dest/"complete.json"
    path.write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
    print(sha(path))
    for k,v in report["mean_mrad"].items():
        print(k,round(v,3),round(report["control_mrad"][k],3))
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("runs","locked","trained","dest"):
        p.add_argument(name,type=Path)
    p.add_argument("--expected",required=True)
    freeze(**vars(p.parse_args()))
