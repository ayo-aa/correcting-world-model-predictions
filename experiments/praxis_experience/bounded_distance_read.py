"""Validation-calibrated two-measurement distance readers for frozen motor keys.

The current point estimate is the locked physical posterior mean at .002 rad.
Stored point estimates come from the unchanged twelve-measurement GRU observer.
Calibration supplies a diagonal discrepancy metric, a nearest-key threshold,
and balanced monotone logistic odds. Existing write decisions remain frozen.
"""
from __future__ import annotations
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit,logsumexp
import bounded_distance as write_control
import bounded_forecasts as forecasts
import bounded_inputs as inputs
import bounded_store as store
import bounded_stream as stream
from bounded_stats import Paired
import joint_corpus as corpus
import joint_model as observer
import joint_prefix as physical
from collect_response import sha
from joint_response import require

HERE=Path(__file__).resolve().parent
SEED=6281021
NOISE_SEED=6281022
FILES=(*write_control.FILES,"bounded_distance_read.py")
WRITE_REFERENCE="ef9b9a8c3e9d8cee9d9497f6df949d012eb9733f9cbfcc907bc8d6af3194cf13"
DESIGN=dict(
    status="Supplementary reader comparison specified after the original writing comparison.",
    covariance="First 256 joint-corpus-select arms; diagonal centered same-arm discrepancy between current two-step physical means and prior twelve-step GRU means on different tasks.",
    calibration="Last 256 validation arms; 4096 banks per width 1 through 8; balanced present/absent arms and different actual tasks for every pair.",
    sensor_noise_rad=.001,local_effective_noise_rad=.002,replicates=3,seed=SEED,noise_seed=NOISE_SEED,
    hard="Nearest-key threshold maximizing correct identity or novel decision. Fixed across occupancies.",
    soft="Two scalar logistic coefficients fitted to balanced same-arm/independent pair log loss; log odds decrease with squared distance.",
    prior="Half unfamiliar; half divided uniformly among occupied slots. Same prior as the frozen GRU reader.",
    outputs="Hard reader chooses one stored point estimate or local mean. Soft reader uses the same probability-weighted parameter blend as the frozen GRU reader.",
    stores="Frozen learned store and frozen diagonal-distance store. No writing decisions change.",
    limits="The local two-step point mean compresses the observed response and its uncertainty. The physical shared-scale reader retains the original two measurements.",
    selection="Report both predeclared readers on both stores. No bounded-history selection or calibration.",
)


def fit_diagonal(current,source):
    current,source=np.asarray(current,float),np.asarray(source,float)
    require(current.shape==source.shape and current.ndim==5 and current.shape[1:]==(4,3,2,7),"Invalid calibration keys.")
    delta=[]
    for i in range(4):
        for j in range(4):
            if i!=j:
                delta.append((source[:,j,None]-current[:,i,:,None]).reshape(-1,14))
    d=np.concatenate(delta)
    mean=d.mean(0)
    variance=np.square((d-mean)/write_control.STANDARD).mean(0)
    ridge=max(float(variance.mean())*1e-6,np.finfo(float).eps)
    weight=1./((variance+ridge)*np.square(write_control.STANDARD))
    return mean,weight


def distance(current,source,mean,weight):
    q,p=np.asarray(current,float),np.asarray(source,float)
    require(q.ndim==3 and q.shape[1:]==(2,7) and p.ndim==4 and p.shape[0]==len(q)
            and p.shape[2:]==(2,7) and np.shape(mean)==np.shape(weight)==(14,)
            and all(np.isfinite(a).all() for a in (q,p,mean,weight)) and np.all(np.asarray(weight)>0),"Invalid distance inputs.")
    d=p.reshape(len(q),-1,14)-q.reshape(len(q),1,14)-mean
    return np.mean(np.square(d)*weight,axis=-1)


def paired_banks(current,source,tasks,width,n,seed):
    # Reproduce the declared write-control pairing schedule, retaining the
    # selected query noise replicate through exact matching of its source key.
    q,p,positive,target,meta=write_control.banks(source,tasks,width=width,n=n,seed=seed)
    alternatives=source[meta['query_arm'],meta['query_move']]
    same=np.all(alternatives==q[:,None],axis=(-1,-2))
    require(np.all(same.sum(1)==1),"Ambiguous query replicate.")
    rep=same.argmax(1)
    q=current[meta['query_arm'],meta['query_move'],rep]
    return q,p,positive,target


def logistic(d,positive):
    """Fit balanced monotone log odds a-b*d, b >= 0, with two scalar parameters."""
    d,y=np.asarray(d,float),np.asarray(positive,bool)
    require(d.shape==y.shape and d.ndim==1 and np.isfinite(d).all() and (d>=0).all()
            and y.any() and (~y).any(),"Invalid pair calibration.")
    w=np.where(y,.5/y.sum(),.5/(~y).sum())
    def objective(z):
        odds=z[0]-z[1]*d
        loss=np.sum(w*(np.logaddexp(0,odds)-y*odds))
        error=w*(expit(odds)-y)
        return loss,np.array([error.sum(),-(error*d).sum()])
    fit=minimize(objective,[0.,1.],jac=True,method="L-BFGS-B",bounds=[(-100.,100.),(0.,1000.)],
                 options=dict(ftol=1e-13,gtol=1e-10,maxiter=1000))
    require(fit.success and np.isfinite(fit.x).all(),"Logistic calibration failed: "+str(fit.message))
    return fit.x,dict(loss=float(fit.fun),pairs=len(d),positive=int(y.sum()),negative=int((~y).sum()),
                     gradient=fit.jac.tolist(),iterations=int(fit.nit))


def calibrate(base):
    u,y=corpus.read(base/'runs','select')
    require(len(u)==512,"Expected 512 calibration arms.")
    tasks=np.full(u.shape[:2],-1,int)
    for entry,idx in corpus.plan(base/'runs','select')[1]:tasks[tuple(idx.T)]=corpus.GROUPS['train'].index(entry['task'])
    rng=np.random.default_rng(NOISE_SEED)
    nets=observer.load(base/'fit-joint-cpu','gru')
    source,current=[],[]
    for _ in range(3):
        measured=y.copy();measured[:,:,1:]+=rng.normal(0.,.001,measured[:,:,1:].shape)
        source.append(observer.infer(nets,u,measured))
        current.append(physical.infer(u[:,:,:3].reshape(-1,3,7),measured[:,:,:3].reshape(-1,3,7),
                                      noise=.002,nodes=321).reshape(512,4,2,7))
    source,current=(np.stack(a,2).astype(float) for a in (source,current))
    mean,weight=fit_diagonal(current[:256],source[:256])
    nearest,positive,correct,pair_distance,pair_positive=[],[],[],[],[]
    for width in range(1,9):
        q,p,y,target=paired_banks(current[256:],source[256:],tasks[256:],width,4096,SEED+width)
        d=distance(q,p,mean,weight);index=d.argmin(1)
        nearest.append(d[np.arange(len(d)),index]);positive.append(y);correct.append(y&(index==target))
        pair_distance.append(d.ravel());pair_positive.append((np.arange(width)[None]==target[:,None]).ravel())
    cutoff,hard=write_control.threshold(np.concatenate(nearest),np.concatenate(positive),np.concatenate(correct))
    odds,soft=logistic(np.concatenate(pair_distance),np.concatenate(pair_positive))
    return dict(format="bounded-distance-read-calibration-v1",design=DESIGN,mean=mean.tolist(),weight=weight.tolist(),
                threshold=cutoff,logistic=odds.tolist(),hard=hard,soft=soft,
                sources={k:sha(base/k/'complete.json') for k in ('fit-joint-cpu','runs/joint-corpus-select-v1')},
                programs={k:sha(HERE/k) for k in FILES})


def probabilities(d,occupied,config,kind):
    d,occupied=np.asarray(d,float),np.asarray(occupied,bool)
    require(d.shape==occupied.shape and d.ndim==2 and occupied.any(1).all() and np.isfinite(d).all(),"Invalid bank.")
    n,width=d.shape
    if kind=='hard':
        masked=np.where(occupied,d,np.inf);nearest=masked.argmin(1)
        accepted=masked[np.arange(n),nearest]<=config['threshold']
        p=np.zeros((n,width+1));p[np.arange(n),np.where(accepted,nearest,width)]=1.
        return p
    require(kind=='soft',"Use hard or soft reading.")
    a,b=config['logistic']
    old=np.where(occupied,a-b*d-np.log(occupied.sum(1))[:,None],-np.inf)
    score=np.column_stack((old,np.zeros(n)))
    return np.exp(score-logsumexp(score,axis=1)[:,None])


def run(base,out,replicates=20000):
    torch.set_num_threads(1)
    require(not out.exists() and replicates>=2,"Use a new output and at least two bootstrap replicates.")
    config=calibrate(base)
    out.mkdir(parents=True);write_control.json_write(out/'calibration.json',config)
    print('FROZEN',sha(out/'calibration.json'),config['hard'],config['soft'],config['logistic'],flush=True)
    original,old_diag,_=forecasts.read(base)
    saved=base/'bounded-distance-v1';info=json.loads((saved/'complete.json').read_text())
    require(sha(saved/'complete.json')==WRITE_REFERENCE and sha(saved/'assigned.npz')==info['assigned']
            and sha(saved/'diagonal.npz')==info['stores']['diagonal']['sha'],'Changed writing comparison.')
    with np.load(saved/'assigned.npz') as f:previous={k:f[k] for k in f.files}
    with np.load(saved/'diagonal.npz') as f:diagonal=tuple(f[k] for k in ('values','count','times'))
    banks={'learned':store.reload(base/'bounded-keys-v2','learned'),'diagonal':diagonal}
    local=original['local'].reshape(-1,2,7)
    assigned,details={},{}
    for name,(v,c,t) in banks.items():
        index=np.broadcast_to(np.arange(1296).reshape(648,1,2),(648,11,2)).ravel()
        candidate=v[index]
        d=distance(local,candidate,np.array(config['mean']),np.array(config['weight']))
        for kind in ('hard','soft'):
            p=probabilities(d,c[index]>0,config,kind)
            theta=p[:,-1,None,None]*local+np.einsum('ni,nijk->njk',p[:,:-1],candidate)
            label=name+'_'+kind;assigned[label]=theta.reshape(648,11,2,2,7)
            details['p_'+label]=p.reshape(648,11,2,-1);details['t_'+label]=t;details['count_'+label]=c
    np.savez_compressed(out/'assigned.npz',**assigned);np.savez_compressed(out/'records.npz',**details)
    # Outcomes below are sensor forecast losses. True IDs only label retrieval.
    u,_,z=inputs.load(base,'query');design=stream.design();labels=forecasts.origins(design)
    paired=Paired(design['goal'],replicates=replicates)
    all_estimates=dict(local=original['local'],learned=original['learned'],scales=original['scales'],
                       learned_physical=original['physical_read'],diagonal_gru=previous['diagonal'],
                       diagonal_physical=previous['diagonal_physical'],**assigned)
    loss={k:forecasts.direction(forecasts.prediction_loss(u,z,v)) for k,v in all_estimates.items()}
    recognition={k:forecasts.recognition(k,details,labels,paired) for k in assigned}
    groups={}
    for section,columns in forecasts.SECTIONS.items():
        refs=('local','learned','diagonal_gru','diagonal_physical')
        pairs=[(name,ref) for name in assigned for ref in refs]
        delta=np.stack([loss[ref]-loss[name] for name,ref in pairs],-1)
        stats=paired.summarize(delta,columns)
        group=dict(error_mrad={k:float(v[:,columns].mean()) for k,v in loss.items()},comparisons={})
        for (name,ref),stat in zip(pairs,stats,strict=True):group['comparisons'].setdefault(name,{})[ref]=stat
        groups[section]=group;print(section,group['error_mrad'],flush=True)
    report=dict(format='bounded-distance-read-v1',design=DESIGN,calibration=sha(out/'calibration.json'),
                write_reference=WRITE_REFERENCE,original_reference=forecasts.REFERENCE,
                programs=config['programs'],assigned=sha(out/'assigned.npz'),records=sha(out/'records.npz'),
                recognition=recognition,groups=groups,replicates=replicates,
                notes=['Positive differences indicate lower forecast error for the new reader.',
                       'The 32-unit GRU observer remains shared across every stored key.',
                       'All comparisons use the same two initial observations and ten future forecast steps.',
                       'No task-continuation outcomes are read.'])
    write_control.json_write(out/'complete.json',report)
    print('COMPLETE',sha(out/'complete.json'),flush=True)
    return report


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--replicates',type=int,default=20000)
    run(**vars(p.parse_args()))
