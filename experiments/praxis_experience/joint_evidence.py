"""Joint physical likelihoods for stored support and a newly measured query.

Each window has an independently conditioned, noiseless starting joint state.
The same latent offsets and damping generate both windows under the shared
seven-joint mechanism family. A support cache stores A, B, C for each joint
and damping quadrature point: log L(b,g) = constant - (A*b*b-2*B*b+C)/2.
It also stores the Gaussian normalization and integrated support evidence.
These statistics preserve the support likelihood on the quadrature grid.
They contain neither task labels nor motor identifiers. Raw trajectories may
be retained separately and converted into this computational cache on demand.

For this study support is known to be altered, so its ordinary-arm prior mass
is zero and the remaining family probabilities are 1/4, 1/4 and 1/2. The novel
API also exposes the original unconditioned joint_prefix calculation.
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import time
import numpy as np
from scipy.special import logsumexp
import joint_prefix as prefix
from joint_mixture import B as OFFSET_LIMIT, G_LOW, G_HIGH, PRIOR, log_interval
NODES=641


@dataclass(frozen=True)
class SupportMemory:
    a: np.ndarray
    b: np.ndarray
    c: np.ndarray
    constant: np.ndarray
    log_evidence: np.ndarray
    damping: np.ndarray
    log_weights: np.ndarray
    noise: float
    nodes: int
    altered: bool

    @property
    def nbytes(self):
        return sum(v.nbytes for v in (self.a,self.b,self.c,self.constant,self.log_evidence,
                                      self.damping,self.log_weights))


@lru_cache(maxsize=8)
def _grid(nodes):
    if not isinstance(nodes,(int,np.integer)) or isinstance(nodes,bool) or nodes<16:
        raise ValueError('Use an integer quadrature order of at least 16')
    x,w=np.polynomial.legendre.leggauss(nodes)
    g,lw=(G_LOW+G_HIGH)/2+(G_HIGH-G_LOW)/2*x,np.log(w/2)
    g.setflags(write=False);lw.setflags(write=False)
    return g,lw


def _statistics(command,observed,noise,g):
    q,y,noise=prefix._measurements(command,observed,noise)
    k=q.shape[1]-1;operator,w=prefix._operators(np.r_[0.,g],k)
    x=np.concatenate((y[:,:1]-q[:,:1],1.5*np.diff(q,axis=1)),axis=1).transpose(0,2,1)
    target=(y[:,1:]-q[:,1:]).transpose(0,2,1)
    residual=target[:,:,None]-np.einsum('bji,gik->bjgk',x,operator)
    a=np.broadcast_to(np.sum(w*w,axis=-1)/noise**2,residual.shape[:-1]).copy()
    b=np.sum(residual*w,axis=-1)/noise**2
    c=np.sum(residual*residual,axis=-1)/noise**2
    constant=np.full(len(q),-7*k*(np.log(noise)+.5*np.log(2*np.pi)))
    return a,b,c,constant


def _integrate(a,b,c,constant,g,log_weight,altered):
    """Integrate exact offset quadratics and damping quadrature within each family."""
    mean=b/a;sd=1/np.sqrt(a)
    lower=(-OFFSET_LIMIT-mean)/sd;upper=(OFFSET_LIMIT-mean)/sd
    logz=log_interval(lower,upper)
    log_bias=(-.5*np.maximum(0.,c-b*b/a)+np.log(sd*np.sqrt(2*np.pi)/(2*OFFSET_LIMIT))+logz)
    log_phi_lower=-.5*lower*lower-.5*np.log(2*np.pi)
    log_phi_upper=-.5*upper*upper-.5*np.log(2*np.pi)
    bmean=np.clip(mean+sd*(np.exp(log_phi_lower-logz)-np.exp(log_phi_upper-logz)),
                  -OFFSET_LIMIT,OFFSET_LIMIT)
    log_zero=-.5*c
    damping=log_zero[...,1:]+log_weight;both=log_bias[...,1:]+log_weight
    log_damping=logsumexp(damping,axis=-1);log_both=logsumexp(both,axis=-1)
    wd=np.exp(damping-log_damping[...,None]);wb=np.exp(both-log_both[...,None])
    joint=np.stack((log_zero[...,0],log_bias[...,0],log_damping,log_both),axis=-1)
    prior=np.array([0.,.25,.25,.5]) if altered else PRIOR
    lp=np.full(4,-np.inf);lp[prior>0]=np.log(prior[prior>0])
    family=joint.sum(axis=-2)+lp
    evidence=logsumexp(family,axis=-1)
    probability=np.exp(family-evidence[...,None])
    zero=np.zeros_like(log_damping)
    bcomp=np.stack((zero,bmean[...,0],zero,np.sum(wb*bmean[...,1:],axis=-1)),axis=-1)
    gcomp=np.stack((zero,zero,np.sum(wd*g,axis=-1),np.sum(wb*g,axis=-1)),axis=-1)
    theta=np.stack(((bcomp*probability[...,None,:]).sum(-1),
                    (gcomp*probability[...,None,:]).sum(-1)),axis=-2)
    result=evidence+constant
    if not np.isfinite(theta).all() or not np.isfinite(result).all():
        raise FloatingPointError('The supplied scale exceeds finite evidence arithmetic')
    return theta,result


def prepare_support(command,observed,*,noise=.001,nodes=NODES,altered=True):
    """Cache independent supports shaped S x (s+1) x 7, with s from 1 through 12."""
    q,y,noise=prefix._measurements(command,observed,noise);g,lw=_grid(nodes)
    shape=(len(q),7,nodes+1)
    a,b,c=np.empty(shape),np.empty(shape),np.empty(shape)
    constant=np.empty(len(q));evidence=np.empty(len(q))
    for start in range(0,len(q),64):
        stop=min(start+64,len(q))
        aa,bb,cc,co=_statistics(q[start:stop],y[start:stop],noise,g)
        _,ev=_integrate(aa,bb,cc,co,g,lw,altered)
        a[start:stop],b[start:stop],c[start:stop]=aa,bb,cc
        constant[start:stop],evidence[start:stop]=co,ev
    for value in (a,b,c,constant,evidence,g,lw):value.setflags(write=False)
    return SupportMemory(a,b,c,constant,evidence,g,lw,noise,nodes,bool(altered))


def condition(memory,command,observed,candidate_indices,*,noise=None):
    """Return theta[N,M,2,7] and log p(query|support,same)[N,M].

    Query arrays have shape N x (k+1) x 7. Each integer candidate index selects
    a support-cache row. Query noise defaults to the support noise. Temporary
    arrays hold at most 64 query/candidate pairs.
    """
    q,y,sigma=prefix._measurements(command,observed,memory.noise if noise is None else noise)
    ids=np.asarray(candidate_indices)
    if (ids.ndim!=2 or ids.shape[0]!=len(q) or ids.shape[1]<1 or ids.dtype.kind not in 'iu'
            or np.any(ids<0) or np.any(ids>=len(memory.a))):
        raise ValueError('Supply valid integer N x M support indices')
    theta=np.empty((*ids.shape,2,7));log_predictive=np.empty(ids.shape)
    for begin in range(0,len(q),8):
        end=min(begin+8,len(q))
        a,b,c,const=_statistics(q[begin:end],y[begin:end],sigma,memory.damping)
        for start in range(0,ids.shape[1],8):
            stop=min(start+8,ids.shape[1]);index=ids[begin:end,start:stop]
            mean,joint=_integrate(memory.a[index]+a[:,None],memory.b[index]+b[:,None],
                memory.c[index]+c[:,None],memory.constant[index]+const[:,None],
                memory.damping,memory.log_weights,memory.altered)
            theta[begin:end,start:stop]=mean
            log_predictive[begin:end,start:stop]=joint-memory.log_evidence[index]
    return theta,log_predictive


def infer(support_command,support_observed,command,observed,*,noise=.001,query_noise=None,nodes=NODES,altered=True):
    """Convenience API for N paired supports and queries; return theta[N,2,7], logp[N]."""
    memory=prepare_support(support_command,support_observed,noise=noise,nodes=nodes,altered=altered)
    if len(command)!=len(memory.a):raise ValueError('Paired support and query counts must match')
    theta,log=condition(memory,command,observed,np.arange(len(memory.a))[:,None],noise=query_noise)
    return theta[:,0],log[:,0]


def novel(command,observed,*,noise=.001,nodes=NODES,altered=False):
    """Return query-only theta and evidence; altered=False reproduces joint_prefix.infer."""
    if not altered:return prefix.infer(command,observed,noise=noise,nodes=nodes,return_log=True)
    q,y,noise=prefix._measurements(command,observed,noise);g,lw=_grid(nodes)
    theta=np.empty((len(q),2,7));log=np.empty(len(q))
    for start in range(0,len(q),64):
        stop=min(start+64,len(q));a,b,c,const=_statistics(q[start:stop],y[start:stop],noise,g)
        theta[start:stop],log[start:stop]=_integrate(a,b,c,const,g,lw,True)
    return theta,log


def run(base,dest):
    """Fixed common-noise follow-up on both histories, with no test selection."""
    import torch
    import joint_recall as recall
    import joint_recall_prior as score
    torch.set_num_threads(1)
    if dest.exists():raise ValueError('Choose a new analytical follow-up directory')
    main=base/'recall-assigned-v1/complete.json'
    if recall.sha(main)!=score.MAIN:raise ValueError('The locked main study changed')
    source,queries,source_scene,targets=recall.load(base/'runs','test')
    source_u,source_y,_=source;u,y,truth=queries
    cases=len(u)*2;motor=np.arange(len(source_u)).repeat(6);bank=np.tile([0,1],len(u))
    indices=16*(motor//16)[:,None]+8*bank[:,None]+np.arange(8)
    returning=(motor//8)%2==bank;slot=motor%8;blocks=motor//16
    q=u.repeat(2,0);actual=truth.repeat(2,0);result={};arrays={}
    for noise in (.001,.002):
        key=f'{noise:.3f}';start=time.perf_counter()
        memory=prepare_support(source_u,source_y,noise=noise,altered=True)
        timing=dict(prepare_seconds=time.perf_counter()-start,cache_bytes=memory.nbytes,source_episodes=len(source_u))
        group={}
        for k in (1,2,4):
            start=time.perf_counter()
            means,log_old=condition(memory,q[:,:k+1],y.repeat(2,0)[:,:k+1],indices)
            local,log_new=novel(u[:,:k+1],y[:,:k+1],noise=noise,altered=True)
            local=local.repeat(2,0);log_new=log_new.repeat(2)
            # Equal prior odds of recurrence and unfamiliarity; eight candidates.
            logs=np.column_stack((log_old-np.log(16),log_new-np.log(2)))
            probability=np.exp(logs-logsumexp(logs,axis=1,keepdims=True))
            theta=(probability[:,:8,None,None]*means).sum(1)+probability[:,8,None,None]*local
            elapsed=time.perf_counter()-start
            prediction=recall.physics.predict(q,actual[:,0],theta)
            local_prediction=recall.physics.predict(q,actual[:,0],local)
            error=1000*np.abs(prediction[:,k:]-actual[:,k+1:]).mean((-1,-2))
            local_error=1000*np.abs(local_prediction[:,k:]-actual[:,k+1:]).mean((-1,-2))
            summary=score.summarize(probability,error,local_error,returning,slot,blocks,8)
            common=1000*np.abs(prediction[:,4:]-actual[:,5:]).mean((-1,-2))
            local_common=1000*np.abs(local_prediction[:,4:]-actual[:,5:]).mean((-1,-2))
            summary['common_tail_steps5_to12']={label:dict(recall_mrad=score.interval(common,mask,blocks),
                local_mrad=score.interval(local_common,mask,blocks),
                local_minus_recall_mrad=score.interval(local_common-common,mask,blocks))
                for label,mask in [('return',returning),('novel',~returning)]}
            summary['condition_seconds']=elapsed;group[str(k)]=summary
            name=f'noise{int(noise*1000)}_k{k}'
            arrays[name]=theta;arrays[name+'_local']=local;arrays[name+'_probability']=probability
            arrays[name+'_candidate_log_predictive']=log_old;arrays[name+'_new_log_evidence']=log_new
            print(key,k,{label:round(v['recall_mrad']['mean'],6) for label,v in summary['forecasts'].items()},flush=True)
        result[key]=dict(timing=timing,prefixes=group)
    arrays.update(query_index=np.arange(len(u)).repeat(2),bank_index=bank,targets=targets,sources=source_scene,
                  is_returning_for_scoring=returning)
    report=dict(format='joint-physical-evidence-followup-v1',status='Post-lock analytical comparator; no noise selection',
        main=score.MAIN,measurements=recall.sha(base/'runs/joint-stream-test-v1/complete.json'),results=result,
        programs={k:recall.sha(Path(__file__).with_name(k)) for k in ('joint_evidence.py','joint_prefix.py',
                  'joint_mixture.py','joint_recall.py','joint_recall_prior.py','joint_identify.py')},
        prior=dict(altered_support=True,altered_novel=True,families=[0.,.25,.25,.5],memory=.5,new=.5),
        quadrature_nodes=NODES,
        stored='A, B, C per joint and damping point; support Gaussian normalization and marginal evidence',
        interpretations=['Supports and queries have independent initial states and share only their physical parameters.',
            'Both 0.001 and 0.002 noise settings apply equally to support and query likelihoods.',
            'Each candidate posterior updates its parameter mean using both windows before forecasting.',
            'The study contains altered arms only, and both conditional and novel priors reflect that fact.',
            'The novel API also exposes the original unconditioned joint_prefix calculation.',
            'The exact support likelihood cache uses more storage than fourteen point-estimate values.',
            'Intervals condition on layouts and resample 27 bank pairs; all follow-up comparisons are exploratory.'])
    dest.mkdir(parents=True)
    np.savez_compressed(dest/'predictions.npz',**arrays)
    report['predictions']=recall.sha(dest/'predictions.npz')
    (dest/'complete.json').write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base',type=Path);parser.add_argument('dest',type=Path)
    run(**vars(parser.parse_args()))
