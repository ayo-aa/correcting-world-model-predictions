"""Audit and score the sealed joint-transfer experiment with paired crossed resampling.

Uncertainty conditions on the fixed tasks and measured practice bank. Layouts
resample within task, and machines resample within their original families.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
LOCK='498eb75b6a7102cd3e24a906bab24bff5b0815ae5d1d32049bd870347a7b6f2e'
FORECAST='82c4d6c91ec11d4197372f4ebfe41027d637add68af072f7c51347067dbd2154'
METHODS=('original','gru','mlp','physical','offset','wrong','population','best_gru',
         'best_mlp','best_physical','active_gru','active_physical','informed','local_gru','local_physical')
KEYS=('success','confirmed','continuous','late_hit','hit','pinch_mm','object_mm','offset_mrad',
      'command_clipped','peak_edit_mrad','misses','off_table')
FAMILIES={'offset':np.arange(1,7),'damping':np.arange(7,13),'both':np.arange(13,25)}
BINARY={'success','confirmed','continuous','late_hit','off_table'}
ANCHORS=('gru','best_gru','best_physical')
SEED=915702
ROLLOUT_PROGRAMS=('joint_rollout.py','joint_gate.py','joint_response.py','joint_probes.py',
                  'drive_followup.py','drive_trials.py','timing_replay.py','collect_response.py')


def require(condition,message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path,expected=None):
    if expected is not None:
        require(sha(path)==expected,f'Digest mismatch: {path}')
    return json.loads(Path(path).read_text())


def codes(mapping):
    for name,digest in mapping.items():
        require(Path(name).name==name and sha(HERE/name)==digest,f'Program changed: {name}')


def indexed(rows,n):
    require(len(rows)==n and len({r['scene'] for r in rows})==n,'Duplicate or absent scenes')
    require(len({r['file'] for r in rows})==n,'Duplicate files')
    require(all(Path(r['file']).name==r['file'] for r in rows),'Invalid filename')
    return {r['scene']:r for r in rows}


def assignment():
    rng=np.random.default_rng(718533)
    out=np.empty((54,25),int)
    for i in range(0,54,6):
        src=rng.permutation(12); order=rng.permutation(6)
        for k in range(25):
            out[i:i+6,k]=((order+k)%2)*12+src[(order//2+k//2+i//6)%12]
    return out


def load_seal(runs,locked,forecast):
    """Read one probe archive at a time; independently recompute saved forecast errors."""
    from joint_identify import predict
    lock=read(locked/'locked.json',LOCK); info=read(forecast/'complete.json',FORECAST)
    require(info['lock']==LOCK and tuple(info['methods'])==METHODS,'Unexpected sealed methods')
    codes(lock['code']); codes(info['programs'])
    require(sha(locked/'estimates.npz')==lock['sha'] and sha(forecast/'estimates.npz')==info['estimates']
            and sha(forecast/'errors.npz')==info['error'],'Prediction array digest changed')
    bank=read(runs/'joint-probe-practice-v1/complete.json',lock['practice'])
    for role,key in [('fit','training'),('select','selection')]:
        calibration=read(runs/f'joint-probe-{role}-v1/complete.json',lock[key])
        require(calibration['role']==role,'Calibration role changed')
        require(not set(r['scene'] for r in calibration['rows']) & set(lock['sources']+lock['targets']),
                'Practice or target overlaps fitting/selection')
    sources=sorted(indexed(bank['rows'],24))
    require(sources==lock['sources'] and bank['role']=='practice','Practice assignment changed')
    codes(bank['programs'])
    for r in bank['rows']:
        require(sha(runs/'joint-probe-practice-v1'/r['file'])==r['sha'],'Practice trajectory changed')
    targets=lock['targets']; require(targets==info['targets'] and len(set(targets))==54,'Target mismatch')
    require(not set(sources)&set(targets),'Practice and target layouts overlap')
    probe=read(runs/'joint-probe-test-v1/complete.json',info['source']); codes(probe['programs'])
    truth=np.asarray(probe['machines'])
    require(truth.shape==(25,2,7) and np.isfinite(truth).all() and not truth[0].any(),'Invalid machines')
    require(not truth[1:7,1].any() and not truth[7:13,0].any(),'Machine family mismatch')
    require(probe['role']=='test' and probe['N']==25 and probe['trials']==54*25*6,'Probe coverage mismatch')
    rows=indexed(probe['rows'],54)
    require(sorted(rows)==targets and [rows[s]['task'] for s in targets]==info['task'],'Probe identity mismatch')
    tasks=np.array(info['task']); unique,count=np.unique(tasks,return_counts=True)
    require(len(unique)==9 and np.all(count==6),'Expected nine tasks with six layouts')
    source=read(runs/'contact-scenes-v1/complete.json',probe['source'])
    panel=read(runs/'contact-test-v1/complete.json')
    require(panel['roles']==['test'] and panel['training'] is False and panel['paths']==probe['source'],
            'Source panel lineage changed')
    require(source['settings']==panel['settings']==probe['settings'],'Simulator settings mismatch')
    codes({**source['code'],'contact_panel.py':panel['program'],'contact_branches.py':panel['collector']})
    original=indexed([r for r in source['rows'] if r['role']=='test'],54)
    panel_rows={r['file']:r for r in panel['rows']}
    require(len(panel_rows)==len(panel['rows'])==54 and sorted(original)==targets,'Source coverage mismatch')
    with np.load(locked/'estimates.npz',allow_pickle=False) as z:
        require(set(z.files)==set(lock['methods'])|{'assignments'},'Locked fields mismatch')
        np.testing.assert_array_equal(z['assignments'],assignment())
        schedule=z['assignments'].copy()
        previous={k:z[k] for k in lock['methods']}
    with np.load(forecast/'estimates.npz',allow_pickle=False) as z:
        require(set(z.files)==set(METHODS),'Prediction methods mismatch')
        estimates=np.stack([z[k] for k in METHODS],axis=2)
    require(estimates.shape==(54,25,15,2,7) and np.isfinite(estimates).all(),'Invalid estimates')
    for j,k in enumerate(lock['methods']):
        require(previous[k].shape==(24,25,2,7),'Invalid practice estimates')
        np.testing.assert_array_equal(estimates[:,:,j],previous[k][schedule,np.arange(25)[None]])
    require(not estimates[:,:,0].any(),'Original controller has an edit')
    np.testing.assert_allclose(estimates[:,:,12],np.broadcast_to(truth,(54,25,2,7)),atol=2.e-18,rtol=0.)
    with np.load(forecast/'errors.npz',allow_pickle=False) as z:
        require(set(z.files)==set(METHODS[:13])|{'inverse_'+k for k in METHODS[:13]},'Forecast error fields mismatch')
        errors={k:np.stack([z[m if k=='joint_prediction_mrad' else 'inverse_'+m] for m in METHODS[:13]],-1)
                for k in ('joint_prediction_mrad','inverse_edit_mrad')}
    cutoff=[]; summaries=[]
    for i,s in enumerate(targets):
        row,src=rows[s],original[s]
        require(row['file']==src['file'] and row['task']==src['task'] and row['source']==src['sha'],
                'Source identity changed')
        for folder,digest in [('joint-probe-test-v1',row['sha']),('contact-scenes-v1',src['sha']),
                              ('contact-test-v1',panel_rows[src['file']]['sha'])]:
            require(sha(runs/folder/src['file'])==digest,f'Input changed: {folder}/{src["file"]}')
        with np.load(runs/'contact-scenes-v1'/src['file'],allow_pickle=False) as z:
            meta=json.loads(str(z['metadata'])); cutoff.append(len(z['original'])); summaries.append(meta['summary'])
            require((meta['scene'],meta['task'],meta['role'])==(s,src['task'],'test'),'Archive identity mismatch')
        with np.load(runs/'joint-probe-test-v1'/row['file'],allow_pickle=False) as z:
            require(int(z['scene'])==s and str(z['source'])==src['sha'],'Probe source changed')
            u=z['joint'][0]; y=z['observed'][:,0]
        require(u.shape==(13,7) and y.shape==(25,13,7),'Invalid ordinary probe shape')
        theta=estimates[i,:,:13].transpose(1,0,2,3)
        prediction=predict(u,y[:,0],theta)
        mae=np.abs(prediction-y[None,:,1:]).mean((-1,-2)).T*1000.
        residual=theta-estimates[i,:,12][None]
        inv=np.abs(-residual[:,:,0,None]+1.5*residual[:,:,1,None]*np.diff(u,axis=0)).mean((-1,-2)).T*1000.
        np.testing.assert_allclose(errors['joint_prediction_mrad'][i],mae,atol=1.e-10,rtol=0.)
        np.testing.assert_allclose(errors['inverse_edit_mrad'][i],inv,atol=1.e-10,rtol=0.)
    for name,e in errors.items():
        require(e.shape==(54,25,13) and np.isfinite(e).all() and np.all(e>=0.),'Invalid forecast errors')
        key='mean_mrad' if name=='joint_prediction_mrad' else 'control_mrad'
        np.testing.assert_allclose(e[:,1:].mean((0,1)),[info[key][m] for m in METHODS[:13]],atol=1.e-12,rtol=0.)
    return dict(targets=targets,tasks=tasks,rows=rows,original=original,panel=panel_rows,estimates=estimates,
                errors=errors,cutoff=cutoff,summaries=summaries,settings=probe['settings'],schedule=schedule,
                active_equals_fixed=bool(np.array_equal(estimates[:,:,10],estimates[:,:,7])))


def expected_trials(estimates,conditions):
    return sum(len({(m in ('local_gru','local_physical'),tuple(theta.ravel()))
                   for m,theta in zip(METHODS,estimates[k],strict=True)}) for k in conditions)


def validate_values(v,cutoff):
    require(v.shape[-1]==len(KEYS) and np.isfinite(v).all(),'Invalid outcome shape/value')
    for k in BINARY:
        require(np.isin(v[...,KEYS.index(k)],[0.,1.]).all(),f'Nonbinary {k}')
    success=v[...,0]; confirmed=v[...,1]; continuous=v[...,2]; late=v[...,3]; hit=v[...,4]
    require(np.all(continuous<=confirmed) and np.all(confirmed<=success) and np.all(success+late<=1.),
            'Completion/retention logic mismatch')
    require(np.all((hit==-1)==(success==0)) and np.all(hit==np.floor(hit))
            and np.all((hit==-1)|((hit>21)&(hit<=cutoff))),'Success deadline mismatch')
    require(np.all(v[...,5:]>=0.) and np.all(v[...,8]<=1.) and np.all(v[...,9]<=120.+1.e-10),
            'Invalid distance or edit metric')


def load_rollouts(runs,context,shards=5,rollout_version=2):
    require(1<=shards<=25,'Invalid shard count')
    require(rollout_version>=1,'Invalid rollout version')
    result=np.full((54,25,len(METHODS),len(KEYS)),np.nan)
    nominal=np.full((54,len(KEYS)),np.nan); manifests=[]; trials=0
    for part in range(shards):
        folder=runs/f'joint-roll-{part}-v{rollout_version}'; info=read(folder/'complete.json')
        require(info['format']=='joint-transfer-v1' and info['reference']==FORECAST,'Wrong rollout predictor')
        require(set(info['programs'])==set(ROLLOUT_PROGRAMS),'Incomplete rollout code manifest')
        codes(info['programs'])
        require(info['settings']==context['settings'] and info['part']==part and info['total']==shards,
                'Rollout allocation mismatch')
        conditions=list(range(part,25,shards))
        require(info['conditions']==conditions and tuple(info['methods'])==METHODS
                and tuple(info['fields'])==KEYS,'Rollout axes mismatch')
        rows=indexed(info['rows'],54)
        require(sorted(rows)==context['targets'] and info['nominal']==54 and
                info['cells']==54*len(conditions)*len(METHODS),'Rollout coverage or replay count mismatch')
        branch_count=0
        for i,s in enumerate(context['targets']):
            r=rows[s]; src=context['original'][s]; probe=context['rows'][s]
            expected=expected_trials(context['estimates'][i],conditions)
            require((r['file'],r['task'],r['source'],r['panel'],r['probe'],r['trials'])==
                    (src['file'],src['task'],src['sha'],context['panel'][src['file']]['sha'],probe['sha'],expected),
                    'Branch identity or deduplication count mismatch')
            path=folder/r['file']; require(sha(path)==r['sha'],'Changed rollout file')
            with np.load(path,allow_pickle=False) as z:
                for k in ('scene','task','source','panel','probe','trials'):
                    require(z[k].item()==r[k],f'Rollout metadata mismatch: {k}')
                if 'file' in z.files:
                    require(str(z['file'])==r['file'],'Embedded filename mismatch')
                require(z['conditions'].tolist()==conditions and tuple(z['methods'])==METHODS
                        and tuple(z['keys'])==KEYS,'Rollout file axes mismatch')
                v=z['values']; n=z['nominal']
            require(v.shape==(len(conditions),15,12) and n.shape==(12,),'Invalid branch array dimensions')
            validate_values(v,context['cutoff'][i]); validate_values(n,context['cutoff'][i])
            require(n[5]==n[6]==n[9]==0.,'Native replay has changed trajectory or commands')
            summary=context['summaries'][i]
            require(bool(n[0])==summary['success'] and int(n[4])==(-1 if summary['success_tick'] is None else summary['success_tick']),
                    'Native success differs from archive')
            if part==0:
                nominal[i]=n
                np.testing.assert_array_equal(v[conditions.index(0),0],n)
            else:
                np.testing.assert_array_equal(nominal[i],n)
            for slot,k in enumerate(conditions):
                cache={}
                for j,m in enumerate(METHODS):
                    key=(m in ('local_gru','local_physical'),tuple(context['estimates'][i,k,j].ravel()))
                    if key in cache:
                        np.testing.assert_array_equal(v[slot,j],v[slot,cache[key]])
                    cache[key]=j
            result[i,conditions]=v; branch_count+=expected
        require(info['branches']==branch_count,'Executed branch total mismatch')
        trials+=branch_count; manifests.append(sha(folder/'complete.json'))
    require(np.isfinite(result).all(),'Missing cells')
    return result,dict(manifests=manifests,native_replays=54*shards,executed_branches=trials,
                       full_archive_reference_replays=54*shards,nominal_branch_replays=54*shards,
                       total_simulated_branches_including_nominal=trials+54*shards,
                       scored_cells=int(np.prod(result.shape[:3])),
                       replay_evidence='Collector performs exact native replay; scorer checks counts, archive success and repeated nominal metrics')


def draw_weights(rng,labels,batch):
    """Keep each stratum's original mass and independently sample its units."""
    labels=np.asarray(labels); weights=np.zeros((batch,len(labels)))
    for name in np.unique(labels):
        ix=np.flatnonzero(labels==name)
        weights[:,ix]=rng.multinomial(len(ix),np.full(len(ix),1./len(ix)),size=batch)/len(labels)
    return weights


def bootstrap(data,tasks,families,repetitions=20000,seed=SEED,batch=128):
    """Return replicate means without constructing a replicate-by-full-cell tensor."""
    data=np.asarray(data,float)
    require(data.ndim==4 and data.shape[:2]==(len(tasks),len(families)) and np.isfinite(data).all(),
            'Invalid crossed bootstrap input')
    require(repetitions>=2 and batch>0,'Invalid bootstrap dimensions')
    rng=np.random.default_rng(seed); output=np.empty((repetitions,*data.shape[2:]))
    flat=data.reshape(len(tasks),-1)
    for begin in range(0,repetitions,batch):
        n=min(batch,repetitions-begin)
        w=draw_weights(rng,tasks,n); z=draw_weights(rng,families,n)
        intermediate=(w@flat).reshape(n,*data.shape[1:])
        output[begin:begin+n]=np.einsum('bk,bkmf->bmf',z,intermediate)
    return output


def interval(values):
    return np.quantile(values,[.025,.975],axis=0).tolist()


def compare(data,replicates,methods,fields):
    means=data.mean((0,1)); comparisons={}
    rates={m:{k:dict(mean=float(means[j,f]),ci95=interval(replicates[:,j,f]))
              for f,k in enumerate(fields)} for j,m in enumerate(methods)}
    for a in ANCHORS:
        if a not in methods:
            continue
        i=methods.index(a); peers={}
        for j,b in enumerate(methods):
            if i==j:
                continue
            scores={}
            for f,k in enumerate(fields):
                d=data[:,:,i,f]-data[:,:,j,f]
                item=dict(delta=float(d.mean()),ci95=interval(replicates[:,i,f]-replicates[:,j,f]))
                if k in BINARY:
                    item.update(first_only=int((d>0).sum()),second_only=int((d<0).sum()),pairs=d.size,
                                delta_pp=float(100*d.mean()),ci95_pp=interval(100*(replicates[:,i,f]-replicates[:,j,f])))
                    if k in ('success','confirmed','continuous'):
                        item.update(rescues=item['first_only'],harms=item['second_only'])
                scores[k]=item
            peers[b]=scores
        comparisons[a]=peers
    return dict(rates=rates,paired=comparisons)


def sensitivity(data,tasks,methods,fields):
    output={}
    for anchor in ANCHORS:
        a=methods.index(anchor); peers={}
        for j,name in enumerate(methods):
            if a==j:
                continue
            d=data[:,:,a]-data[:,:,j]
            task={str(t):d[np.asarray(tasks)!=t,1:].mean((0,1)).tolist() for t in np.unique(tasks)}
            machine={}
            for omit in range(1,25):
                # Preserve the original 6/24, 6/24, 12/24 family masses.
                value=sum(len(ix)/24*d[:,ix[ix!=omit]].mean((0,1)) for ix in FAMILIES.values())
                machine[str(omit)]=value.tolist()
            peers[name]=dict(fields=fields,omit_task=task,omit_machine_fixed_family_weights=machine)
        output[anchor]=peers
    return output


def analyze(values,context,repetitions=20000):
    tasks=context['tasks']; errors=context['errors']
    fields=[k for k in KEYS if k!='hit']; keep=[KEYS.index(k) for k in fields]
    settings=np.array(['unchanged']+['offset']*6+['damping']*6+['both']*12)
    groups={'changed':(np.arange(54),np.arange(1,25)), 'unchanged':(np.arange(54),np.array([0]))}
    groups.update({name:(np.arange(54),ix) for name,ix in FAMILIES.items()})
    groups.update({name:(np.flatnonzero(np.array(['stack' in t for t in tasks])==stack),np.arange(1,25))
                   for name,stack in [('bowls',False),('stacks',True)]})
    result={}
    for name,(layouts,conditions) in groups.items():
        a=values[layouts[:,None],conditions[None]][:,:,:,keep]
        reps=bootstrap(a,tasks[layouts],settings[conditions],repetitions)
        result[name]=dict(layouts=len(layouts),machines=len(conditions),**compare(a,reps,list(METHODS),fields))
        e=np.stack(list(errors.values()),-1)[layouts[:,None],conditions[None]]
        er=bootstrap(e,tasks[layouts],settings[conditions],repetitions)
        result[name]['forecasts']=compare(e,er,list(METHODS[:13]),list(errors))
    return dict(groups=result,sensitivity=sensitivity(values[:,:,:,keep],tasks,list(METHODS),fields),
                forecast_sensitivity=sensitivity(np.stack(list(errors.values()),-1),tasks,list(METHODS[:13]),list(errors)))


def run(runs,locked,forecast,dest,shards=5,replicates=20000,rollout_version=2):
    require(not dest.exists(),'Choose a new analysis destination')
    context=load_seal(runs,locked,forecast)
    values,audit=load_rollouts(runs,context,shards,rollout_version)
    report=analyze(values,context,replicates)
    report.update(format='joint-independent-scores-v1',lock=LOCK,forecast=FORECAST,audit=audit,rollout_version=rollout_version,
                  code=sha(Path(__file__)),bootstrap=dict(replicates=replicates,seed=SEED,batch=128,
                  scheme='Independent layout resampling within task and machine resampling within family; fixed family mass 6:6:12'),
                  active_equals_fixed_gru=context['active_equals_fixed'],
                  interpretation=['Intervals condition on the measured practice bank and nine task identities.',
                  'Rates average all assigned layouts and machines. Confirmation and continuity retain failures in the denominator.',
                  'Success and confirmation deltas are also reported in percentage points. Other deltas retain field units.',
                  'Negative distance/error deltas favor the first method. Positive success deltas favor the first method.',
                  'Inverse edit error compares unclipped analytical requests with supplied parameters before execution.',
                  'Local estimators use this target motion and have no independent forecast score here.',
                  'These previously exposed layouts test new actuator configurations under recorded plans.',
                  'Intervals are pointwise. Multiple method and sensitivity comparisons are descriptive.',
                  'Sensitivity deltas retain raw field units, including probability fractions for binary outcomes.',
                  'Task confirmation measures physical persistence after first completion; experience retention requires another experiment.'])
    dest.mkdir(parents=True)
    (dest/'summary.json').write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')
    for peer,row in report['groups']['changed']['paired']['gru'].items():
        s=row['success']; print(peer,round(s['delta_pp'],3),s['ci95_pp'],s['rescues'],s['harms'])
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('runs','locked','forecast','dest'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--shards',type=int,default=5)
    parser.add_argument('--replicates',type=int,default=20000)
    parser.add_argument('--rollout-version',type=int,default=2)
    run(**vars(parser.parse_args()))
