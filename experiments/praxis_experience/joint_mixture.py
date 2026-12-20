"""Follow-up physical estimator with the training sampler's shared mechanism mixture.

The four components are ordinary, offsets, damping, and both. A family is shared
across seven joints, whose continuous parameters are independent conditional on
that family. Uniform priors use the simulator's fixed parameter supports. The
ordinary component has the training sampler's probability 0.12. The remaining
probabilities are 0.22, 0.22 and 0.44. Post-command noise is 0.001 radians.

The posterior mean minimizes expected squared error of the unclipped inverse
edit. Forecasts use the existing first-order forward model and this point
estimate. Original locked comparisons remain unchanged.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.special import log_ndtr, logsumexp
import joint_identify as physical
import joint_scores as audit

FAMILIES=('ordinary','offset','damping','both')
PRIOR=np.array([.12,.22,.22,.44])
B=.012
G_LOW,G_HIGH=-.4,.6
NOISE=.001
NODES=161
CHUNK=64


def log_interval(a,b):
    """Compute log(Phi(b)-Phi(a)) using a tail that avoids cancellation."""
    a,b=np.asarray(a),np.asarray(b)
    right=a>0
    hi=np.where(right,log_ndtr(-a),log_ndtr(b))
    lo=np.where(right,log_ndtr(-b),log_ndtr(a))
    return hi+np.log(-np.expm1(lo-hi))


def bias_integral(residual,weights,noise=NOISE):
    """Integrate the common twelve-sample bias over its exact uniform support."""
    squared=np.sum(residual*residual,axis=-1)
    norm=np.sum(weights*weights,axis=-1)
    cross=np.sum(residual*weights,axis=-1)
    mean=cross/norm
    sd=noise/np.sqrt(norm)
    a,b=(-B-mean)/sd,(B-mean)/sd
    logz=log_interval(a,b)
    log_marginal=(-np.maximum(0.,squared-cross*cross/norm)/(2*noise**2)
                  +np.log(sd*np.sqrt(2*np.pi)/(2*B))+logz)
    density_a=-.5*a*a-.5*np.log(2*np.pi)
    density_b=-.5*b*b-.5*np.log(2*np.pi)
    shifted=mean+sd*(np.exp(density_a-logz)-np.exp(density_b-logz))
    return log_marginal,np.clip(shifted,-B,B)


def infer(command,observed,*,nodes=NODES,return_family=False):
    """Infer from [...,13,7] command/measurement arrays, with bounded working memory."""
    q,z=np.asarray(command,float),np.asarray(observed,float)
    audit.require(q.shape==z.shape and q.shape[-2:]==(13,7) and np.isfinite(q).all()
                  and np.isfinite(z).all() and nodes>=16,'Expected finite matched twelve-tick observations')
    shape=q.shape[:-2]; q=q.reshape(-1,13,7); z=z.reshape(-1,13,7)
    point,weight=np.polynomial.legendre.leggauss(nodes)
    g=(G_LOW+G_HIGH)/2+(G_HIGH-G_LOW)/2*point
    # Integral against a uniform prior: transformed quadrature weights sum to one.
    log_weight=np.log(weight/2)
    all_g=np.r_[0.,g]
    operators,bias_weight=physical._operators(all_g)
    estimates=[]; families=[]
    for start in range(0,len(q),CHUNK):
        u,y=q[start:start+CHUNK],z[start:start+CHUNK]
        x=np.concatenate((y[:,:1]-u[:,:1],physical.SCALE*np.diff(u,axis=1)),axis=1)
        x=x.transpose(0,2,1).reshape(-1,13)
        target=(y[:,1:]-u[:,1:]).transpose(0,2,1).reshape(-1,12)
        residual=target[:,None]-np.einsum('bi,gij->bgj',x,operators)
        log_zero=-np.sum(residual*residual,axis=-1)/(2*NOISE**2)
        log_bias,bmean=bias_integral(residual,bias_weight)
        damping=log_zero[:,1:]+log_weight
        both=log_bias[:,1:]+log_weight
        log_damping=logsumexp(damping,axis=1)
        log_both=logsumexp(both,axis=1)
        wd=np.exp(damping-log_damping[:,None]); wb=np.exp(both-log_both[:,None])
        log_evidence=np.stack((log_zero[:,0],log_bias[:,0],log_damping,log_both),axis=-1)
        evidence=log_evidence.reshape(len(u),7,4).sum(1)+np.log(PRIOR)
        family=np.exp(evidence-logsumexp(evidence,axis=1,keepdims=True))
        b_component=np.stack((np.zeros(len(x)),bmean[:,0],np.zeros(len(x)),(wb*bmean[:,1:]).sum(1)),axis=-1)
        g_component=np.stack((np.zeros(len(x)),np.zeros(len(x)),wd@g,wb@g),axis=-1)
        mean=np.stack(((b_component.reshape(len(u),7,4)*family[:,None]).sum(-1),
                       (g_component.reshape(len(u),7,4)*family[:,None]).sum(-1)),axis=1)
        estimates.append(mean); families.append(family)
    theta=np.concatenate(estimates).reshape(*shape,2,7)
    probability=np.concatenate(families).reshape(*shape,4)
    audit.require(np.isfinite(theta).all() and np.isfinite(probability).all(),'Nonfinite mixture posterior')
    return (theta,probability) if return_family else theta


def load_probes(folder,role,n,m):
    info=audit.read(folder/'complete.json'); audit.codes(info['programs'])
    rows=sorted(audit.indexed(info['rows'],n).values(),key=lambda r:r['scene'])
    audit.require(info['role']==role and info['N']==m and info['trials']==n*m*6,'Probe protocol changed')
    x,y=[],[]
    for row in rows:
        path=folder/row['file']; audit.require(audit.sha(path)==row['sha'],'Probe file changed')
        with np.load(path,allow_pickle=False) as z:
            audit.require(str(z['role'])==role and int(z['scene'])==row['scene'],'Probe identity changed')
            x.append(z['joint']);y.append(z['observed'])
    x,y=np.stack(x),np.stack(y)
    audit.require(x.shape==(n,6,13,7) and y.shape==(n,m,6,13,7),'Probe arrays changed')
    return x,y,rows


def select_probe(x,y):
    """Use the original selection pairing/noise draw and routine prediction objective."""
    n=len(x); i,c,p=np.indices((n,y.shape[1],6)).reshape(3,-1); j=(i+5)%n
    sensor=y[i,c,p].copy()
    sensor[:,1:]+=np.random.default_rng(632123).normal(0.,NOISE,size=sensor[:,1:].shape)
    theta=infer(x[i,p],sensor)
    prediction=physical.predict(x[j,0],y[j,c,0,0],theta)
    errors=1000*np.abs(prediction-y[j,c,0,1:]).mean((-1,-2)).reshape(-1,6).mean(0)
    return int(errors.argmin()),errors


def run(runs,locked,readout,dest):
    """Label all test scores as follow-up; freeze selection before target readout."""
    audit.require(not dest.exists(),'Choose a new follow-up destination')
    lock=audit.read(locked/'locked.json',audit.LOCK)
    audit.require(audit.sha(runs/'joint-probe-select-v1/complete.json')==lock['selection'] and
                  audit.sha(runs/'joint-probe-practice-v1/complete.json')==lock['practice'],
                  'Selection or practice bank changed')
    vx,vy,_=load_probes(runs/'joint-probe-select-v1','select',16,17)
    fixed,selection=select_probe(vx,vy)
    x,y,rows=load_probes(runs/'joint-probe-practice-v1','practice',24,25)
    audit.require([r['scene'] for r in rows]==lock['sources'],'Practice ordering changed')
    sensor=y.copy()
    sensor[:,:,:,1:]+=np.random.default_rng(lock['seed']+1).normal(size=(24,25,1,12,7))*NOISE
    motion=np.broadcast_to(x[:,None],y.shape)
    source={}; posterior={}
    for name,probe in [('mixture',0),('best_mixture',fixed)]:
        source[name],posterior[name]=infer(motion[:,:,probe],sensor[:,:,probe],return_family=True)
    index=np.array(lock['active']); a=np.arange(24)
    source['active_mixture'],posterior['active_mixture']=infer(motion[a,:,index],sensor[a,:,index],return_family=True)
    # Selection and all source estimates are complete before target scoring.
    context=audit.load_seal(runs,locked,readout)
    schedule=context['schedule']; conditions=np.arange(25)[None]
    assigned={k:v[schedule,conditions] for k,v in source.items()}
    error={k:[] for k in assigned}; edit={k:[] for k in assigned}
    for i,scene in enumerate(context['targets']):
        path=runs/'joint-probe-test-v1'/context['rows'][scene]['file']
        with np.load(path,allow_pickle=False) as z:
            u=z['joint'][0]; observed=z['observed'][:,0]
        truth=context['estimates'][i,:,12]
        for name,theta in assigned.items():
            pred=physical.predict(u,observed[:,0],theta[i])
            error[name].append(1000*np.abs(pred-observed[:,1:]).mean((-1,-2)))
            d=theta[i]-truth
            edit[name].append(1000*np.abs(-d[:,0,None]+1.5*d[:,1,None]*np.diff(u,axis=0)).mean((-1,-2)))
    error={k:np.asarray(v) for k,v in error.items()}; edit={k:np.asarray(v) for k,v in edit.items()}
    report=dict(format='joint-mixture-followup-v1',status='Post-lock follow-up; original comparison preserved',
        lock=audit.LOCK,readout=audit.FORECAST,code=audit.sha(Path(__file__)),
        programs={k:audit.sha(Path(__file__).with_name(k)) for k in ('joint_mixture.py','joint_identify.py','joint_scores.py')},
        priors=dict(families=FAMILIES,weights=PRIOR.tolist(),offset_uniform=[-B,B],damping_uniform=[G_LOW,G_HIGH],
                    observation_noise=NOISE,quadrature_nodes=NODES,source='joint_model.train_pair and joint_probes.machines'),
        fixed_probe=fixed,selection_prediction_mrad=selection.tolist(),active_probes=index.tolist(),
        inputs=dict(selection=lock['selection'],practice=lock['practice']),
        methods=list(assigned),targets=context['targets'],tasks=context['tasks'].tolist(),
        inference='Posterior mean with one mechanism family shared across seven joints; identical source sensor noise to the lock',
        cautions=['The first-order likelihood approximates the simulator dynamics.',
                  'Prediction uses the posterior mean parameters; the full posterior predictive mean can differ.',
                  'The inverse error uses unclipped requests. Behavioral effects require separate follow-up simulation.',
                  'This analysis follows inspection of the original physical comparator and is explicitly exploratory.'])
    report['scores']={}
    report['paired_followup']={}
    methods=list(audit.METHODS[:13])+list(assigned)
    existing=np.stack(list(context['errors'].values()),-1)
    additions=np.stack((np.stack(list(error.values()),-1),np.stack(list(edit.values()),-1)),-1)
    compared=np.concatenate((existing,additions),axis=2)
    family=np.array(['unchanged']+['offset']*6+['damping']*6+['both']*12)
    for group,ix in {'changed':np.arange(1,25),'unchanged':np.array([0]),**audit.FAMILIES}.items():
        report['scores'][group]={k:dict(prediction_mrad=float(error[k][:,ix].mean()),
                                       inverse_edit_mrad=float(edit[k][:,ix].mean())) for k in assigned}
        sample=compared[:,ix]
        replicates=audit.bootstrap(sample,context['tasks'],family[ix])
        report['paired_followup'][group]=audit.compare(sample,replicates,methods,list(context['errors']))
    report['uncertainty']=dict(replicates=20000,seed=audit.SEED,
        interpretation='Pointwise crossed bootstrap intervals conditional on practice and task identities; exploratory follow-up')
    dest.mkdir(parents=True)
    np.savez_compressed(dest/'estimates.npz',**assigned)
    np.savez_compressed(dest/'errors.npz',**error,**{'inverse_'+k:v for k,v in edit.items()})
    np.savez_compressed(dest/'source.npz',**source,**{'family_'+k:v for k,v in posterior.items()},assignments=schedule)
    report['estimates']=audit.sha(dest/'estimates.npz');report['errors']=audit.sha(dest/'errors.npz')
    report['source']=audit.sha(dest/'source.npz')
    (dest/'complete.json').write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps(report['scores'],indent=2))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('runs','locked','readout','dest'):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))
