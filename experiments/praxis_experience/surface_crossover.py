"""Preserve paired source and target clusters when testing friction transfer."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from contact_probe import models
from contact_results import sha
from surface_results import check_panel, forecast, mix_errors, point_weights, stats


def crossed(a,seed=9314,n=100000):
    """Draw source layouts and target tasks independently, retaining all pairings."""
    assert a.shape[:2]==(9,24)
    g=np.random.default_rng(seed)
    w=g.multinomial(9,np.full(9,1./9),size=n)/9
    v=g.multinomial(24,np.full(24,1./24),size=n)/24
    out={}
    for j,k in enumerate(("mm","square_mm")):
        values=(w@a[:,:,j]*v).sum(1)
        out[k]=dict(mean=float(a[:,:,j].mean()),interval=np.quantile(values,[.025,.975]).tolist())
    return out


def table(a,pred,y,prob):
    """Label, prior, matching and exchanged evidence for both physical settings."""
    est=pred.numpy().astype(float)*50.
    truth=y.numpy().astype(float)*50.
    mid=est.mean(2)
    delta=est[:,:,1]-est[:,:,0]
    _,count,steps,_,_=mid.shape
    scores=[]
    assert prob.shape==(24,2,16)
    for task in np.unique(a["task"]):
        i=a['task']==task
        keep=np.broadcast_to(a["mask"][i,None,None,:],mid[i].shape[:-1])
        weight=point_weights({k:a[k][i] for k in ("scene","mask")})
        weight=np.broadcast_to(weight[:,None,None,None],keep.shape)[keep]/(count*steps)
        cells=[]
        for c in (0,1):
            ps=np.stack([np.full((24,16),z) for z in (.5,float(c))]+[prob[:,c],prob[:,1-c]])
            out=mix_errors((mid[i]-truth[i,:,c])[keep],delta[i][keep],weight,ps)
            cells.append(out.mean(2))
        scores.append(np.mean(cells,axis=0))
    return np.stack(scores)


def large_changes(a,individual,y):
    """Explain the Euclidean/squared error order using the same test weights."""
    delta=(y[:,:,1]-y[:,:,0]).double().numpy()*50.
    forecast=(individual[:,:,:,1]-individual[:,:,:,0]).double().numpy()*50.
    size=np.linalg.norm(delta,axis=-1)
    error=np.linalg.norm(forecast-delta[None],axis=-1)
    w=np.zeros_like(size)
    for task in np.unique(a['task']):
        i=a['task']==task
        z=point_weights({k:a[k][i] for k in ('scene','mask')})
        w[i]=z[:,None,None,None]*a['mask'][i,None,None,:]
    w/=w.sum()
    out={}
    for lo,hi in ((0,1),(1,5),(5,20),(20,np.inf)):
        weights=w*((size>=lo)&(size<hi))
        out[str(lo)]=dict(mass=float(weights.sum()),
            contribution=float(((size-error.mean(0))*weights).sum()),
            square_contribution=float(((size**2-(error**2).mean(0))*weights).sum()))
    return out


@torch.inference_mode()
def run(runs,fits,summary,dest):
    torch.set_num_threads(2)
    log=json.loads((summary/'summary.json').read_text())
    assert log["probabilities"]==sha(summary/'practice.npz')
    for name,digest in log['inputs'].items():
        assert sha(runs/name/'complete.json')==digest
    a=check_panel(runs/'contact-test-v1','test',runs/'contact-scenes-v1')
    y,preds=forecast(a,models(fits))
    with np.load(summary/'practice.npz') as z:
        prob=(z['learned'][:,:,None,None]*z['probability']).sum(1)
    data={}
    for name,group in (('original',slice(0,2)),('additional',slice(2,6))):
        truth=y[:,group]
        individual=preds['contrast'][:,:,group]
        cells=table(a,individual.mean(0),truth,prob)
        assert cells.shape==(9,4,24,2)
        controls=log['evaluation'][name]['transfer']
        fields=('prior','label','matched/learned','swapped/learned')
        for j,key in enumerate(fields):
            np.testing.assert_allclose(cells[:,j].mean((0,1)),
                [controls[key]['path_mm'],controls[key]['path_mse']],atol=2.e-6)
        path=preds['path'][:,:,group].mean(0)
        baseline=stats(a,path.mean(2,keepdim=True).expand_as(truth),truth).mean(0)
        info={fields[j]:crossed(cells[:,j]-cells[:,2]) for j in (0,1,3)}
        info['path_midpoint_mm']=float(baseline[3])
        info['by_size']=large_changes(a,individual,truth)
        data[name]=info
        print(name,info,flush=True)
    with dest.open('x') as f:
        json.dump(data,f,allow_nan=False,indent=2)
        f.write('\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("runs","fits","summary","dest"):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
