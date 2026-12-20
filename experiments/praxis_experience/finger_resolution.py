"""Diagnose the sensitivity of the contact result to physical sampling frequency.

Measure all seven variants on exactly the same movements. The two measured
paths use privileged sensor outcomes and serve only to diagnose the link
between the gripper and the object. Divide intervals that appear untouched
at control frequency by whether any intervening physics step contains a pad.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from finger_account import pair,grouped
from finger_physics import N,H,ACTIONS,freeze,sha
import finger_study as study

DRAWS=20000
THRESHOLDS=(0.,2.,5.,10.)
METHODS=("still","command15","observed15","command510","observed510","one_pad510","all_step510")


def design(root):
    spec,base=freeze(root/"substep-design")
    # The final bits in the arm interpolation differ between NumPy builds.
    # Rebuild the Linux digest from the archived control schedule, which
    # gentle_data.proposals also checks at the actual command precision.
    import hashlib
    from gentle_data import recorded_spec
    physics=json.loads((root/"substep-design/physics.json").read_text())
    if physics["ref"]!=base:
        raise ValueError("The local recording references a different motion protocol")
    base=recorded_spec(root/"substep-design/original")
    physics["ref"]=base
    content=json.dumps(physics,sort_keys=True,indent=2)+"\n"
    spec=hashlib.sha256(content.encode()).hexdigest()
    if spec!="a0ca1b047c169a16173a20bf55f90e7dfdfc24aa9a7821429714db738e2c32dd":
        raise ValueError("The Linux replay does not match this method")
    target=root/"feedback/timing/resolution_recorded.json"
    cfg=dict(reference=study.plan(root),code=sha(__file__),substep=spec,measurements=METHODS,
             cutoffs=THRESHOLDS,bootstrap=DRAWS,
             method="Compare true contact times sampled at 15 Hz and 510 Hz using commanded or actual "
                    "pinch motion. Interpolate requested positions linearly for the fine comparison. "
                    "Measure grip-effect error over all pairs, preserving layout grouping.",
             analysis="Use signed projections on the final difference to separate the contribution of "
                      "apparently untouched intervals with and without a recorded brief pad contact. "
                      "Also count pairs with different two-pad indicators at either frequency.",
             condition="Include all pairs in primary scores. Record a descriptive breakdown above 5 mm. "
                       "The 15 Hz data informed this diagnostic. Neither frequency establishes causation.")
    content=json.dumps(cfg,sort_keys=True,indent=2)+"\n"
    if not target.exists():
        target.write_text(content)
    if target.read_text()!=content:
        raise ValueError("Modified sampling study")
    return sha(target),spec,base


def read(root,q,spec,base,partial=False):
    size=len(q["call"])
    mask=np.zeros(size,bool)
    shape=(size,6,2,H*N+1)
    codes=np.zeros(shape,np.uint8)
    point=np.empty(shape+(3,))
    pinch=np.empty_like(point)
    jobs=set()
    paths=sorted((root/"substep").glob("*.npz"))
    eq=np.testing.assert_array_equal
    for file in paths:
        task,scene=file.stem.split("-")
        matching=(q["task"]==task)&(q["scene"]==int(scene))
        if not matching.any():
            continue
        tape=root/"tapes"/file.name
        ref=root/"small-archive"/file.name
        with np.load(file,allow_pickle=False) as f:
            z=dict(f)
        if (str(z["spec"])!=spec or str(z["source"])!=sha(ref) or str(z["tape"])!=sha(tape)
            or str(z["task"])!=task or int(z["scene"])!=int(scene) or int(z["substeps"])!=N):
            raise ValueError("Mismatch in substep source")
        jobs.add(str(z["job"]))
        eq(z["actions"],ACTIONS)
        ix=np.flatnonzero(matching)
        if mask[ix].any():
            raise ValueError("Duplicate physics reading")
        by_call={int(q["call"][i]):i for i in ix}
        eq(np.sort(list(by_call)),z["call"])
        with np.load(ref,allow_pickle=False) as f:
            if str(f["protocol"])!=base or not bool(f["verified"]):
                raise ValueError("Different control protocol")
            for field in ("task","scene","call","tick","objects"):
                eq(z[field],f[field])
            eq(z["contact"][:,:,::N],f["contacts"][:,ACTIONS])
            eq(z["position"][:,:,::N],f["positions"][:,ACTIONS])
        for j,k in enumerate(z["call"]):
            i=by_call[int(k)]
            a=list(z["objects"]).index(q["body"][i])
            for result,values in [(codes,z["contact"][j,:,:,a]),(point,z["position"][j,:,:,a]),
                                  (pinch,z["pinch"][j])]:
                result[i]=np.stack((values[:6],values[6:]),axis=1)
            mask[i]=True
    if not mask.any() or (not partial and not mask.all()):
        raise ValueError(f"Missing {len(mask)-mask.sum()} states")
    p=point[mask]
    z=codes[mask]
    eq(z[:,:,:,::N],pair(q["contact"][mask]))
    eq(1000.*(p[:,:,:,-1]-p[:,:,:,0]),pair(q["displacement"][mask]))
    eq(p[:,:,:,0],np.broadcast_to(p[:,:1,:1,0],p[:,:,:,0].shape))
    return mask,p,pinch[mask],z,sorted(jobs)


def difference(y):
    return y[:,:,1]-y[:,:,0]


def norm(x):
    return np.linalg.norm(x,axis=-1)


def integrate(x,held):
    if x.shape!=held.shape+(3,) or held.dtype!=bool:
        raise ValueError("Match contact and displacement at every recorded instant")
    weights=.5*(held[...,1:].astype(float)+held[...,:-1])
    return difference((weights[...,None]*np.diff(x,axis=-2)).sum(-2))


def analyze(u,obj,tip,codes):
    if (u.shape[-2:]!=(H,3) or obj.shape!=codes.shape+(3,) or obj.shape!=tip.shape
            or codes.shape!=u.shape[:3]+(1+N*H,) or u.shape[1:3]!=(6,2)):
        raise ValueError("Check the paired state layout")
    np.testing.assert_array_equal(u[:,:,0],u[:,:,1])
    held=(codes&3)==3
    partly=(codes&3)!=0
    sampled=held[...,::N]
    observed=1000.*(tip-tip[...,:1,:])
    request=np.concatenate((np.zeros_like(u[...,:1,:]),u),axis=3)
    fine=np.repeat(np.diff(request,axis=-2)/N,N,axis=3)
    fine=np.concatenate((request[...,:1,:],fine.cumsum(-2)),axis=3)
    np.testing.assert_allclose(fine[...,::N,:],request,atol=1.e-8)
    actual=difference(1000.*(obj[...,-1,:]-obj[...,0,:]))
    dist=norm(actual)
    unit=actual/np.where(dist>0.,dist,1.)[...,None]
    est=dict(still=np.zeros_like(actual),command15=integrate(request,sampled),
             observed15=integrate(observed[...,::N,:],sampled),command510=integrate(fine,held),
             observed510=integrate(observed,held),one_pad510=integrate(observed,partly),
             all_step510=difference(observed[...,-1,:]))
    err={k:norm(actual-v) for k,v in est.items()}
    change15=(sampled[:,:,0]!=sampled[:,:,1]).any(-1)
    change510=(held[:,:,0]!=held[:,:,1]).any(-1)
    anychange=((codes[:,:,0]&3)!=(codes[:,:,1]&3)).any(-1)
    if (change15&~change510).any():
        raise ValueError("Lost a recorded contact")
    sparse=partly[...,::N]
    quiet=~(sparse[...,1:]|sparse[...,:-1])
    hidden=partly[...,1:].reshape((*quiet.shape,N)).any(-1)&quiet
    spans=1000.*np.diff(obj[...,::N,:],axis=-2)
    def signed(where):
        value=difference((spans*where[...,None]).sum(-2))
        return (value*unit).sum(-1)
    uncovered=signed(quiet&~hidden)
    brief=signed(hidden)
    visible=signed(~quiet)
    np.testing.assert_allclose(visible+brief+uncovered,dist,atol=1.e-8)
    time=np.arange(1+N*H)
    last=np.where(held,time,0).max(-1)
    return dict(errors=err,types=dict(visible=change15,new=change510&~change15,
                none=~change510,pads_identical=~anychange,brief=hidden.any((-1,-2))),
                contribution=dict(visible=visible,brief=brief,uncovered=uncovered),
                last=last,xyz=actual,est=est)


def bootstrap(q,x):
    units,y=grouped(q,x)
    n=len(units)
    rng=np.random.default_rng(87988)
    draws=rng.multinomial(n,np.ones(n)/n,size=DRAWS)/n
    return y.mean(0),np.einsum("bi,ij->bj",draws,y)


def interval(x,samples):
    return dict(mean=float(x),interval=np.percentile(samples,[2.5,97.5]).tolist())


def score(q,result):
    rows=result["errors"]
    raw=rows["still"]
    output={}
    values={**rows,"rate_only":rows["command510"]-rows["command15"],
            "path_only":rows["observed15"]-rows["command15"],
            "both":rows["observed510"]-rows["command15"],
            "both_vs_zero":rows["observed510"]-rows["still"]}
    m,b=bootstrap(q,np.column_stack([v.mean(1) for v in values.values()]))
    output["all"]={k:interval(m[i],b[:,i]) for i,k in enumerate(values)}
    for t in THRESHOLDS:
        ok=raw>t
        stats={"pairs":int(ok.sum()),"decisions":int(ok.any(1).sum())}
        stats["types"]={k:int((ok&v).sum()) for k,v in result["types"].items()}
        if ok.any():
            stats["pooled"]={k:float(y[ok].mean()) for k,y in rows.items()}
            cols=dict(total=raw,**result["contribution"])
            a,b=bootstrap(q,np.column_stack([(y*ok).mean(1) for y in cols.values()]))
            pos=b[:,0]>0.
            stats["signed"]={k:interval(a[i]/a[0],b[pos,i]/b[pos,0]) for i,k in enumerate(cols)}
        output[str(t)]=stats
    return output


def run(root,phase):
    design_id,spec,ref=design(root)
    if phase=="plan":
        print(design_id)
        return
    _,_,large=study.data(root,phase)
    q=study.gentle_data.dataset(root,phase,large)
    mask,obj,tip,z,jobs=read(root,q,spec,ref)
    assert mask.all()
    results=analyze(pair(q["request"]),obj,tip,z)
    out=root/"feedback/timing"/phase
    costs=score(q,results)
    with (out/"account.json").open() as f:
        coarse=json.load(f)["small"]
    for t in THRESHOLDS:
        a=costs[str(t)]["signed"]
        b=coarse[str(t)]["share"]["absent"]
        np.testing.assert_allclose(a["brief"]["mean"]+a["uncovered"]["mean"],b["value"],atol=1.e-10)
    record=dict(protocol=design_id,jobs=jobs,substeps=N,states=len(mask),results=costs)
    (out/"resolution.json").write_text(json.dumps(record,indent=1,allow_nan=False)+"\n")
    np.savez_compressed(out/"resolution.npz",protocol=design_id,
                        **{k:q[k] for k in ("task","scene","call","body")},
                        **results["est"],last=results["last"],actual=results["xyz"])
    print(phase,jobs,len(mask),"states",costs["5.0"]["types"])
    print({k:round(t["mean"],4) for k,t in costs["all"].items()})


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("phase",choices=("plan","pilot","source"))
    args=ap.parse_args()
    run(args.root,args.phase)
