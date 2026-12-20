"""Post-lock sensitivity to retained-memory priors and coherent new-arm estimates.

The original eight entries each keep prior mass 1/16. Removing entries transfers
that mass to the new-arm hypothesis. Every likelihood uses the original frozen
calibration. The coherent update also uses that calibration for its conditional
new-arm parameter mean. Original study files remain read-only.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
import torch
import joint_recall as original
import joint_prefix as prefix
import joint_identify as physics

CALIBRATION='76740ab46a493787513f8fbc7c652df1f24ccc0724e2c9b0c3b27797940e7262'
MAIN='24be83195dd24ed0419bc514f6fb9dd4be07c055b4309a6351b280e271df22c9'
WIDTHS=(1,2,4,8)
PREFIXES=(1,2,4)
SEED=original.SEED+91


def require(ok,message):
    if not ok:raise ValueError(message)


def weights(log_memory,log_new):
    """Return probabilities while preserving each retained entry's prior mass."""
    old,new=np.asarray(log_memory,float),np.asarray(log_new,float)
    require(old.ndim==2 and old.shape[1] in WIDTHS and new.shape==(len(old),)
            and np.isfinite(old).all() and np.isfinite(new).all(),'Invalid likelihood arrays')
    log=np.column_stack((old-np.log(16.),new+np.log1p(-old.shape[1]/16.)))
    return np.exp(log-logsumexp(log,axis=1,keepdims=True))


def combine(probability,memories,local):
    require(memories.shape==(len(local),probability.shape[1]-1,2,7)
            and local.shape[1:]==(2,7),'Incompatible mixture dimensions')
    return (probability[:,-1,None,None]*local+
            np.einsum('bi,bijk->bjk',probability[:,:-1],memories))


def interval(values,mask,blocks,replicates=20000):
    """Resample whole bank pairs and retain the selected group's denominator."""
    values,mask,blocks=np.asarray(values,float),np.asarray(mask,bool),np.asarray(blocks,int)
    require(values.shape==mask.shape==blocks.shape and mask.any(),'Invalid score mask')
    n=int(blocks.max())+1
    count=np.bincount(blocks[mask],minlength=n)
    total=np.bincount(blocks[mask],weights=values[mask],minlength=n)
    require(np.all(count>0),'Every independent block must contribute to this comparison')
    draw=np.random.default_rng(SEED).integers(n,size=(replicates,n))
    boot=total[draw].sum(1)/count[draw].sum(1)
    return dict(n=int(mask.sum()),mean=float(values[mask].mean()),ci95=np.quantile(boot,[.025,.975]).tolist())


def summarize(probability,error,local_error,returning,slot,blocks,width):
    selected=probability[:,:width].argmax(1)+(8-width)
    accept=probability[:,-1]<.5
    retained=returning & (slot>=8-width)
    correct=accept & retained & (selected==slot)
    detection={}
    for name,mask in [('return_full_history',returning),('novel_to_full_history',~returning),
                      ('present_in_retained_bank',retained),('absent_from_retained_bank',~retained)]:
        detection[name]=dict(acceptance=interval(accept,mask,blocks),correct_memory=interval(correct,mask,blocks))
    forecasts={}
    for name,mask in [('return',returning),('novel',~returning)]:
        forecasts[name]=dict(recall_mrad=interval(error,mask,blocks),local_mrad=interval(local_error,mask,blocks),
                             local_minus_recall_mrad=interval(local_error-error,mask,blocks))
    return dict(detection=detection,forecasts=forecasts)


def run(base,calibration,main,dest):
    require(not dest.exists(),'Choose a new sensitivity output directory')
    require(original.sha(calibration)==CALIBRATION and original.sha(main/'complete.json')==MAIN,
            'The original locked study changed')
    cfg=json.loads(calibration.read_text());baseline=json.loads((main/'complete.json').read_text())
    require(cfg['files']=={k:original.sha(original.HERE/k) for k in original.VERSIONS},'Original code changed')
    require(cfg['validation']==original.sha(base/'runs/joint-stream-select-v1/complete.json'),
            'Calibration measurements changed')
    require(baseline['calibration']==CALIBRATION and baseline['predictions']==original.sha(main/'predictions.npz')
            and baseline['measurements']==original.sha(base/'runs/joint-stream-test-v1/complete.json'),
            'Original output or measurement identity changed')
    torch.set_num_threads(1)
    _,memory,queries,sources,targets=original.inputs(base,'test')
    command,observed,truth=queries
    returning,slot=original.labels(len(memory))
    require(len(memory)==2592 and targets.shape==(432,3),'Expected the original balanced 27-block study')
    blocks=np.arange(len(memory))//96
    expanded_command=command.repeat(2,axis=0);actual=truth.repeat(2,axis=0)
    values={};result={}
    with np.load(main/'predictions.npz',allow_pickle=False) as saved:
        for k in PREFIXES:
            settings=cfg['config'][str(k)]
            q,y=command[:,:k+1],observed[:,:k+1]
            sensor=prefix.infer(q,y).repeat(2,axis=0)
            calibrated,evidence=prefix.infer(q,y,noise=settings['novel'],return_log=True)
            calibrated=calibrated.repeat(2,axis=0);evidence=evidence.repeat(2)
            log_old=prefix.candidate_log_likelihood(q.repeat(2,axis=0),y.repeat(2,axis=0),
                                                  memory,noise=settings['memory'])
            local={'sensor':sensor,'coherent':calibrated}
            local_prediction={name:physics.predict(expanded_command,actual[:,0],theta) for name,theta in local.items()}
            local_error={name:1000*np.abs(prediction[:,k:]-actual[:,k+1:]).mean((-1,-2))
                         for name,prediction in local_prediction.items()}
            local_common={name:1000*np.abs(prediction[:,4:]-actual[:,5:]).mean((-1,-2))
                          for name,prediction in local_prediction.items()}
            for name,theta in local.items():values[f'k{k}_local_{name}']=theta
            group={}
            for width in WIDTHS:
                probability=weights(log_old[:,-width:],evidence)
                values[f'k{k}_w{width}_probability']=probability
                record=dict(entry_prior=1/16,new_prior=1-width/16,estimates={})
                for name,theta in local.items():
                    estimated=combine(probability,memory[:,-width:],theta)
                    values[f'k{k}_w{width}_{name}']=estimated
                    prediction=physics.predict(expanded_command,actual[:,0],estimated)
                    error=1000*np.abs(prediction[:,k:]-actual[:,k+1:]).mean((-1,-2))
                    record['estimates'][name]=summarize(probability,error,local_error[name],returning,slot,blocks,width)
                    common=1000*np.abs(prediction[:,4:]-actual[:,5:]).mean((-1,-2))
                    record['estimates'][name]['common_tail_steps5_to12']={
                        label:dict(recall_mrad=interval(common,mask,blocks),
                                   local_mrad=interval(local_common[name],mask,blocks),
                                   local_minus_recall_mrad=interval(local_common[name]-common,mask,blocks))
                        for label,mask in [('return',returning),('novel',~returning)]}
                    if width==8 and name=='sensor':
                        for label,mask in [('return',returning),('novel',~returning)]:
                            np.testing.assert_allclose(error[mask].mean(),baseline['results'][str(k)][label]['means']['recall'],rtol=0.,atol=1.e-11)
                        if k==2:
                            np.testing.assert_allclose(estimated,saved['recall'],rtol=0.,atol=3.e-13)
                            np.testing.assert_allclose(probability,saved['probability'],rtol=0.,atol=3.e-13)
                group[str(width)]=record
            result[str(k)]=dict(calibration=settings,widths=group)
    values.update(query_index=np.arange(len(command)).repeat(2),bank_index=np.tile([0,1],len(command)),
                  targets=targets,sources=sources,is_returning_for_scoring=returning)
    report=dict(format='joint-recall-prior-sensitivity-v1',status='Separate post-lock sensitivity; original study preserved',
        original=MAIN,calibration=CALIBRATION,measurements=baseline['measurements'],results=result,
        programs={k:original.sha(Path(__file__).with_name(k)) for k in
                  ('joint_recall_prior.py','joint_recall.py','joint_prefix.py','joint_mixture.py','joint_identify.py')},
        bootstrap=dict(replicates=20000,seed=SEED,unit='27 independent pairs of eight-entry banks'),
        interpretations=['Each retained entry preserves its original prior mass of 1/16.',
            'The sensor convention uses the original 0.001 local fitting noise.',
            'The coherent convention uses each prefix calibration for both new-arm evidence and its parameter mean.',
            'Both conventions share the same recognition probabilities at a given width and prefix.',
            'Forecasts score only the remaining unobserved steps from the common initial state.',
            'A separate temporal comparison scores steps 5 through 12 for every observed prefix.',
            'Intervals are pointwise and conditional on the measured layout set.',
            'The is_returning_for_scoring field is diagnostic and is excluded from inference.',
            'Exported estimates have shape 2592 x 2 x 7, ordered as three queries per arm and both banks per query.'])
    dest.mkdir(parents=True)
    np.savez_compressed(dest/'predictions.npz',**values)
    report['predictions']=original.sha(dest/'predictions.npz')
    (dest/'complete.json').write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')
    require(original.sha(calibration)==CALIBRATION and original.sha(main/'complete.json')==MAIN,
            'Original study changed during sensitivity analysis')
    for k,group in result.items():
        for width,row in group['widths'].items():
            for name,entry in row['estimates'].items():
                print(k,width,name,{label:round(v['recall_mrad']['mean'],6) for label,v in entry['forecasts'].items()},flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('base','calibration','main','dest'):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))
