"""Audit memory survival, retrieval and prediction on disjoint unobserved sensor windows."""
from __future__ import annotations
import json
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from collect_response import sha
from joint_response import require
import bounded_stream as ds
import bounded_inputs as bi
import bounded_store as store
import bounded_predict as predict
from bounded_stats import Paired
from joint_identify import predict as forecast

REFERENCE="8bfa2a6c3d6b42c0887dadfc60fef55ffa8dd84b0a2731f4e3f6a0c5ca558cab"
B,Q=ds.BLOCKS,ds.Q
SECTIONS={"exact":list(range(6)),"drift":[6,7],"unrelated":[8],"recent":[9],"ordinary":[10]}
PAIR=np.arange(B)[:,None]
QUERY=np.arange(Q)[None,:]
SIDE=QUERY%2


def direction(a,other=False):
    """Alternate which bank contains the old setting. Average both for shared queries."""
    out=a[PAIR,QUERY,1-SIDE if other else SIDE].astype(float)
    out[:,8:]=a[:,8:].mean(2)
    return out


def read(base):
    store.sealed(base)
    path=base/"bounded-assigned-v2"
    check=json.loads((path/"complete.json").read_text())
    require(sha(path/"complete.json")==REFERENCE and all(sha(predict.HERE/n)==h for n,h in check["codes"].items())
        and sha(path/"assigned.npz")==check["assigned"] and sha(path/"records.npz")==check["records"]
        and check["stream"]==bi.source_digest(base) and check["matcher"]==store.MATCH,"Changed predictions")
    with np.load(path/"assigned.npz",allow_pickle=False) as z:
        estimates={k:z[k] for k in z.files}
    with np.load(path/"records.npz",allow_pickle=False) as z:
        diag={k:z[k] for k in z.files}
    folders={"learned":base/"bounded-keys-v2","scales":base/"bounded-scales-v2"}
    require(check["stores"]=={k:sha(f/"complete.json") for k,f in folders.items()},"Changed stores")
    for label in predict.READERS:
        src={"learned_read":"scales","physical_read":"learned"}.get(label,label)
        folder=folders["scales" if src=="scales" else "learned"]
        values,count,times=store.reload(folder,src)
        np.testing.assert_array_equal(diag["t_"+label],times)
        np.testing.assert_array_equal(diag["count_"+label],count)
        p=diag["p_"+label]
        idx=np.arange(B*2).reshape(-1,1,2)
        mixed=(p[...,-1,None,None]*estimates["local"]+
               np.einsum("bqhi,bhijk->bqhjk",p[...,:-1],values.reshape(B,2,-1,2,7)))
        np.testing.assert_allclose(mixed,estimates[label],rtol=0,atol=1.e-14)
        require(np.isfinite(p).all() and np.all(p>=0.) and np.allclose(p.sum(3),1.) and
                not np.any((count[idx]==0)&(p[...,:-1]>0.)),"Invalid slot weights")
    return estimates,diag,store.reload(folders["learned"],"archive")[0].reshape(B,2,ds.WRITES,2,7)


def origins(d):
    """Use the privileged visit identities only for scoring and the oracle."""
    mask=np.zeros((B,Q,2,ds.WRITES),bool)
    for t in range(8):
        mask[PAIR,t,t%2,d["pos"]]=True
    mask[:,9]=(d["key"]==d["recent"][:,None])[:,None,:]
    require((mask[PAIR,QUERY[:,:8],SIDE[:,:8]].sum(-1)==2).all() and
            (mask[PAIR,QUERY[:,:8],1-SIDE[:,:8]].sum(-1)==0).all(),"Incorrect history assignment")
    return mask


def oracle(estimates,bank,labels):
    last=np.where(labels,np.arange(ds.WRITES),-1).max(3)
    present=last>=0
    picks=bank[PAIR[:,:,None],np.arange(2)[None,None,:],last]
    return np.where(present[...,None,None],picks,estimates["local"])


def recognition(name,diag,origins,paired):
    p=diag["p_"+name]
    times=diag["t_"+name].reshape(B,1,2,-1)
    real=np.take_along_axis(origins,np.maximum(0,times),axis=-1)&(times>=0)
    found=real.any(-1)
    read=p[...,-1]<.5
    highest=p[...,:-1].argmax(3)
    correct=read & np.take_along_axis(real,highest[...,None],axis=-1)[...,0]
    result={}
    mask=np.zeros_like(read)
    mask[PAIR,QUERY,SIDE]=True
    mask[:,8:]=True
    for section,columns in SECTIONS.items():
        region=np.zeros_like(read)
        region[:,columns]=True
        def summarize(selected):
            return {k:int(v[selected].sum()) for k,v in (
                ("n",np.ones_like(read)),("survival",found),("accept",read),
                ("correct_origin",correct),("wrong_origin",read&~correct),
                ("high_confidence_wrong",(p[...,-1]<.001)&~correct))}
        entry=summarize(region&mask)
        if section in ("exact","drift"):
            entry["replaced"]=summarize(region&~mask)
        result[section]=entry
    result["retained_banks"]=int(found[:,0,0].sum()+found[:,1,1].sum())
    result["exact_retrieval_rate"]=paired.summarize(direction(correct),SECTIONS["exact"])
    result["recent_retrieval_rate"]=paired.summarize(direction(correct),SECTIONS["recent"])
    return result


def prediction_loss(u,z,theta):
    v=forecast(predict.both(u),predict.both(z[...,0,:]),theta)
    errors=1000.*np.abs(v[:,:,:,2:]-z[:,:,None,3:])
    require(errors.shape==(B,Q,2,10,7) and np.isfinite(errors).all(),"Invalid target window")
    return errors.mean((-1,-2))


def forecast_scores(arrays,paired):
    losses={name:direction(a) for name,a in arrays.items()}
    losses["replaced"]=direction(arrays["learned"],other=True)
    losses["scales_replaced"]=direction(arrays["scales"],other=True)
    labels=list(losses)
    # All summary deltas are comparator error minus learned error.
    stacked=np.stack([v-losses["learned"] for v in losses.values()],-1)
    out={}
    for regime,cols in SECTIONS.items():
        scores=paired.summarize(stacked,cols)
        out[regime]={key:dict(error_mrad=float(losses[key][:,cols].mean()),minus_learned=s)
                     for key,s in zip(labels,scores,strict=True)}
        print(regime,{k:round(v["error_mrad"],4) for k,v in out[regime].items()},flush=True)
    return out


def run(base,out):
    d=ds.design()
    paired=Paired(d["goal"])
    estimates,diag,banks=read(base)
    u,_,z=bi.load(base,"query")
    labels=origins(d)
    estimates["known_last"]=oracle(estimates,banks,labels)
    cells={name:recognition(name,diag,labels,paired) for name in predict.READERS}
    for name,c in cells.items():
        print(name,c["retained_banks"],c["exact"]["correct_origin"],c["exact"]["replaced"]["accept"],flush=True)
    scores={name:prediction_loss(u,z,estimates[name]) for name in ("original","local",*predict.READERS,"known_last")}
    report=dict(format="bounded-forecasts-v2",reference=REFERENCE,
                labels=SECTIONS,recognition=cells,groups=forecast_scores(scores,paired),
                program=sha(Path(__file__)),bootstrap=sha(predict.HERE/"bounded_stats.py"))
    with out.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False,sort_keys=True)
        f.write("\n")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("out",type=Path)
    run(**vars(p.parse_args()))
