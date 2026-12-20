"""Score a signed intervention on Praxis's internally predicted motion.

The primary score compares the phase contrast in generated commands with
the phase contrast under an equal-magnitude channel reflection. Project each
onto the expected temporal change of the unmodified CPU proposal. A value
of one would match the requested shift along that direction. A large movement
orthogonal to the intended correction carries no positive credit. The scorer
also checks agreement with the target computed using the H100 commands.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from native_tempo import CELLS,PILOTS,HELD,source,T
from timing_probe import phases,alignment
from timing_score import drift,digest
from native_readout import uncertainty


KEYS=("first","sham","final","final_sham","half","double")
FIELDS=("projection","cosine","response_rms_mm","target_rms_mm","deviation_rms_mm")


def design(out):
    out.mkdir(exist_ok=True,parents=True)
    spec=out/"protocol.json"
    config=dict(generation=source(),analysis=digest(__file__),pilot=PILOTS,held=HELD,cells=CELLS,
      t=T,primary="first minus sham projection onto CPU command timing, 8 held paired scenes",
      secondary=["projection onto H100 reference","final minus final_sham","half and double scale",
                 "sham response energy","unnormalized response amplitude","absolute deviation from target"],
      inclusion="Require all cells, exact unchanged and exact repeat controls. Expose missing data.",
      comparisons="Pilot episodes and H100 comparison are diagnostic. Group by paired simulator seed.",
      target="Central advance and delay of up to two rows at fixed endpoints. Time step 1/15 s.")
    canonical=json.dumps(config,indent=2,allow_nan=False)+"\n"
    if spec.exists():
        if spec.read_text()!=canonical:raise ValueError("Protocol changed")
    else:spec.write_text(canonical)
    return digest(spec)


def analyze(u,reference,norm,reference_norm,amplitudes):
    assert u.ndim==3 and u.shape[1:]==reference.shape==(21,13)
    assert len(u)==len(CELLS) and np.isfinite(u).all() and np.isfinite(reference).all()
    assert norm.shape==(len(CELLS),21,10) and reference_norm.shape==(21,10)
    assert np.isfinite(norm).all() and np.isfinite(reference_norm).all()
    assert amplitudes.shape==(len(CELLS),) and np.isfinite(amplitudes).all()
    assert amplitudes[0]==amplitudes[1]==0.
    q=dict(zip(CELLS,u,strict=True))
    np.testing.assert_array_equal(q["unchanged"],q["reference"])
    np.testing.assert_array_equal(q["first_plus"],q["repeat"])
    np.testing.assert_array_equal(norm[0],norm[1])
    np.testing.assert_array_equal(norm[2],norm[-1])
    k,l=phases()
    result=dict(cpu_h100=drift(u[0],reference),
          normalized_rms=float(np.sqrt(np.mean(np.square(norm[0]-reference_norm)))))
    for baseline,target in (("cpu",u[0]),("h100",reference)):
        effect=target[k,:3]-target[l,:3]
        result[baseline]={}
        for method in KEYS:
            earlier=q[method+"_plus"]
            later=q[method+"_minus"]
            gap=earlier[:,:3]-later[:,:3]
            summary=alignment(gap,effect)
            data=dict(zip(FIELDS,summary.tolist(),strict=True))
            data["transverse_rms_mm"]=float(1000.*np.sqrt(
                  np.square(gap-summary[0]*effect).sum(-1).mean()))
            data["energy"]=float(np.mean([amplitudes[CELLS.index(method+"_"+sign)] for sign in ("plus","minus")]))
            result[baseline][method]=data
        for original,control in (("first","sham"),("final","final_sham")):
            scores=result[baseline]
            result[baseline][original+"_net"]=scores[original]["projection"]-scores[control]["projection"]
    return result


def process(path):
    with np.load(path,allow_pickle=False) as f:
        assert json.loads(str(f["source"]))==source()
        v=f["commands"]
        np.testing.assert_array_equal(f["cells"],CELLS[:len(v)])
        assert str(f["task"])+"-"+str(int(f["scene"]))==path.stem
        assert int(f["seed"])==1000*int(f["scene"])
        taps=f["tap_check"]
        assert taps.shape==(2,2,8) and np.isfinite(taps).all()
        row=dict(count=len(v),sha256=digest(path),scene=int(f["scene"]),task=str(f["task"]),
            cosines=taps[0].tolist(),relative_error=taps[1].tolist(),record=str(f["record"]),
            paired=path.stem in HELD,complete=len(v)==len(CELLS))
        if row["complete"]:
            row.update(analyze(v,f["reference"],f["normalized"],f["reference_rows"],f["amplitudes"]))
        return row


def full_pairs(data,scope):
    complete={key:data[key] for key in scope if key in data and data[key]["complete"]}
    seeds=np.array([x["scene"] for x in complete.values()])
    shared=[s for s in np.unique(seeds) if np.sum(seeds==s)==2]
    live=[r for r in complete.values() if r["scene"] in shared]
    summary=dict(expected=len(scope),complete=len(complete),pairs=len(shared),
       missing=[key for key in scope if key not in complete],all_present=len(complete)==len(scope))
    if not live:return summary
    ids=np.array([row["scene"] for row in live])
    summary["baseline_deviation"]=float(np.mean([r["cpu_h100"]["mean_mm"] for r in live]))
    for name in ("cpu","h100"):
        info={}
        for k in KEYS:
            info[k]={field:float(np.mean([r[name][k][field] for r in live]))
                     for field in (*FIELDS,"energy","transverse_rms_mm")}
        for contrast in ("first_net","final_net"):
            v=np.array([row[name][contrast] for row in live])
            vals=[v[ids==q].mean() for q in shared]
            info[contrast]=dict(interval=uncertainty(ids,v),positive=int(np.sum(v>0)),
                                positive_pairs=int(np.sum(np.array(vals)>0)),by_pair=list(map(float,vals)))
        summary[name]=info
    return summary


def main(folder,out,freeze):
    spec=design(out)
    print("Locked protocol",spec)
    if freeze:return
    reasons={}
    collected={}
    for name in HELD+PILOTS:
        file=folder/(name+".npz")
        if not file.exists():continue
        try:collected[name]=process(file)
        except (ValueError,KeyError,AssertionError) as e:
            reasons[name]=str(e) or "Failed consistency check"
    result=dict(protocol=spec,invalid=reasons,cases=collected)
    for name,keys in [("held",HELD),("pilot",PILOTS)]:
        group=full_pairs(collected,keys)
        result[name]=group
        print(name,group["pairs"],group.get("cpu",{}).get("first_net"),flush=True)
    if collected or reasons:
        (out/"scores.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    if reasons:raise ValueError(reasons)


if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("folder",type=Path)
    q.add_argument("out",type=Path)
    q.add_argument("--plan",action="store_true")
    a=q.parse_args()
    main(a.folder,a.out,a.plan)
