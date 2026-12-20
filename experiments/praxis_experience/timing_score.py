"""Score the held-noise timing intervention, its sham and exact repeat.

The main statistic is the signed projection of the difference in arm targets
onto the corresponding difference in the H100 command. The comparison
subtracts the projection induced by an equal-energy channel reflection.
The alternate reference uses actual motion measured in the two video clips.
Group first by the shared scene number. Four pairs give a descriptive pilot.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from timing_probe import M, CONDITIONS, PILOTS, phases, alignment, code

KEYS=("projection","cosine","response_rms_mm","target_rms_mm","discrepancy_rms_mm")


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def drift(a,b):
    assert a.shape==b.shape==(M,13)
    distance=1000.*np.linalg.norm(a[:,:3]-b[:,:3],axis=1)
    def pose(u):
        return Rotation.from_matrix(u[:,3:12].reshape(-1,3,3))
    rotation=np.rad2deg((pose(a).inv()*pose(b)).magnitude())
    return dict(mean_mm=float(distance.mean()),rms_mm=float(np.sqrt(np.square(distance).mean())),
            max_mm=float(distance.max()),max_deg=float(rotation.max()),
            mean_deg=float(rotation.mean()),mean_grip=float(np.abs(a[:,-1]-b[:,-1]).mean()))


def compare(u,ref,motion):
    assert u.shape[1:]==(M,13) and ref.shape==(M,13) and motion.shape[0]==M
    assert all(np.isfinite(x).all() for x in (u,ref,motion))
    n=len(u)
    out=dict(observed=n,complete=n==len(CONDITIONS),cpu_vs_h100=drift(u[0],ref))
    if n<3:return out
    k,l=phases()
    for label,i,j in [("phase",1,2),("sham",3,4)]:
        if n<=j:break
        out[label]=dict(drift=drift(u[i],u[j]))
        for key,x in (("request",ref),("recorded",motion),("cpu",u[0])):
            delta=x[k,:3]-x[l,:3]
            out[label][key]=dict(zip(KEYS,alignment(u[i,:,:3]-u[j,:,:3],delta).tolist(),strict=True))
    if n>=5:
        for key in ("request","recorded","cpu"):
            out[key+"_net"]=out["phase"][key]["projection"]-out["sham"][key]["projection"]
    if out["complete"]:
        out["repeat"]=drift(u[1],u[5])
        out["exact_repeat"]=bool(np.array_equal(u[1],u[5]))
    return out


def read(path):
    with np.load(path,allow_pickle=False) as f:
        u=f["commands"]
        assert json.loads(str(f["source"]))==code()
        np.testing.assert_allclose(f["grid"],[1,25./27,0.])
        np.testing.assert_array_equal(f["conditions"],CONDITIONS[:len(u)])
        np.testing.assert_array_equal(f["phases"],phases())
        assert np.isfinite(f["normalized"]).all()
        out=compare(u,f["reference"],f["motion"])
        out.update(seed=int(f["seed"]),record=str(f["source_job"]),
            seconds=f["timing"].tolist(),sha256=digest(path))
    return out


def summarize(records):
    groups={}
    for name,rec in records.items():
        if rec["complete"]:
            groups.setdefault(name.rsplit("-",1)[1],[]).append(rec)
    pairs=sorted(k for k,r in groups.items() if len(r)==2)
    result=dict(n_complete=sum(map(len,groups.values())),n_pairs=len(pairs))
    if pairs:
        for when in ("request","recorded","cpu"):
            effects={k:float(np.mean([r[when+"_net"] for r in groups[k]])) for k in pairs}
            val=list(effects.values())
            result[when]=dict(by_scene=effects,mean=float(np.mean(val)),positive=int(np.sum(np.array(val)>0)))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("--plan",action="store_true")
    a=p.parse_args()
    a.directory.mkdir(exist_ok=True,parents=True)
    desc=dict(writers=code(),scorer=digest(__file__),cases=list(PILOTS),
        conditions=list(CONDITIONS),primary="request_net on complete paired layouts",
        checks=["repeat","cpu_vs_h100","recorded_net","cpu_net"])
    spec=a.directory/"plan.json"
    if spec.is_file():
        assert json.loads(spec.read_text())==desc
    else:
        spec.write_text(json.dumps(desc,indent=2)+"\n")
    print("Protocol",digest(spec))
    if a.plan:return
    files={key:read(a.directory/(key+".npz")) for key in PILOTS if (a.directory/(key+".npz")).exists()}
    if not files:raise ValueError("Empty experiment")
    summary=summarize(files)
    report=dict(protocol=digest(spec),cases=files,paired=summary)
    (a.directory/"results.json").write_text(json.dumps(report,allow_nan=False,indent=2)+"\n")
    print(summary)


if __name__=="__main__":main()
