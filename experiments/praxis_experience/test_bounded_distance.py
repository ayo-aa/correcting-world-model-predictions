"""Independent checks of calibration labels, scalar writing and threshold decisions."""
import numpy as np
import pytest
import bounded_distance as bd


def keys(n=40):
    r=np.random.default_rng(1291)
    centre=r.normal(0,.05,(n,1,1,2,7))
    a=centre+r.normal(0,.001,(n,4,3,2,7))
    task=np.array([r.choice(6,4,replace=False) for _ in range(n)])
    return a,task


def test_metrics_match_independent_second_moment():
    a,_=keys()
    p,info=bd.metrics(a)
    scalar=[]
    for arm in a:
        for i in range(4):
            for j in range(i+1,4):
                for x in arm[i]:
                    for y in arm[j]:scalar.append((x-y).ravel()/bd.STANDARD)
    d=np.array(scalar)
    c=sum(np.outer(v,v) for v in d)/len(d)
    np.testing.assert_allclose(c,info['covariance'],rtol=1e-14,atol=1e-15)
    diagonal=np.diag(np.diag(c))
    for name,cc in [('diagonal',diagonal),('shrinkage',.9*c+.1*diagonal)]:
        cc+=info['ridge']*np.eye(14)
        np.testing.assert_allclose(p[name]*bd.STANDARD[:,None]*bd.STANDARD[None],np.linalg.inv(cc),rtol=1e-12,atol=1e-10)
        assert np.linalg.eigvalsh(p[name]).min()>0


def test_distance_matches_scalar_and_rejects_bad_shapes():
    r=np.random.default_rng(227)
    current=r.normal(size=(7,2,7));mem=r.normal(size=(7,5,2,7))
    m=r.normal(size=(14,14));p=m.T@m
    expected=np.array([[(v-current[i]).ravel()@p@(v-current[i]).ravel()/14 for v in row] for i,row in enumerate(mem)])
    np.testing.assert_allclose(bd.distances(current,mem,p),expected,rtol=1e-14,atol=1e-13)
    with pytest.raises(ValueError):bd.distances(current[:2],mem,p)
    with pytest.raises(ValueError):bd.distances(current,np.full_like(mem,np.nan),p)


@pytest.mark.parametrize('width',[1,3,8])
def test_calibration_pairs_are_balanced_and_cross_actual_tasks(width):
    a,t=keys()
    q,m,y,target,ids=bd.banks(a,t,width=width,n=200,seed=71)
    assert y.sum()==100 and (target[~y]==-1).all()
    assert (t[ids['candidate_arm'],ids['candidate_move']]!=t[ids['query_arm'],ids['query_move'],None]).all()
    for i in range(len(y)):
        assert len(set(ids['candidate_arm'][i]))==width
        matches=ids['candidate_arm'][i]==ids['query_arm'][i]
        assert matches.sum()==int(y[i])
        if y[i]:assert matches[target[i]]
    b=bd.banks(a,t,width=width,n=200,seed=71)
    for first,second in zip((q,m,y,target),b[:4]):np.testing.assert_array_equal(first,second)


def test_threshold_matches_exhaustive_multiclass_decisions():
    r=np.random.default_rng(831)
    for _ in range(20):
        d=r.integers(0,12,60).astype(float)
        y=np.arange(60)%2==0;c=y&(r.random(60)<.8)
        threshold,report=bd.threshold(d,y,c)
        candidates=np.r_[np.nextafter(d.min(),-np.inf),np.unique(d)]
        scores=[int((((d<=t)&c)|((d>t)&~y)).sum()) for t in candidates]
        assert threshold==candidates[np.argmax(scores)]
        assert report['correct']==max(scores)


def test_threshold_tie_prefers_rejection_and_wrong_return_stays_error():
    d=np.array([1.,1.,2.,2.]);y=np.array([1,0,1,0],bool);c=np.array([1,0,0,0],bool)
    t,report=bd.threshold(d,y,c)
    assert t<1 and report['correct']==2 and report['novel_false_accepts']==0


@pytest.mark.parametrize('cutoff',[0.,.2,10.])
def test_eviction_matches_independent_scalar_stream(cutoff):
    r=np.random.default_rng(511)
    centres=r.normal(size=(13,2,7))
    who=r.integers(13,size=(18,20))
    enc=centres[who]+r.normal(0,.01,(18,20,2,7))
    precision=np.eye(14)
    (v,c,t),merge=bd.distance_store(enc,precision,cutoff)
    for row in range(len(enc)):
        state=[]
        for step,current in enumerate(enc[row]):
            distances=[np.square((old[2]-current)).mean() for old in state]
            near=int(np.argmin(distances)) if state else None
            yes=near is not None and distances[near]<=cutoff
            assert bool(merge[row,step])==yes
            if yes:state[near]=(state[near][0]+1,step,current)
            elif len(state)<8:state.append((1,step,current))
            else:
                target=min(range(8),key=lambda s:(state[s][0],state[s][1],s))
                state[target]=(1,step,current)
        assert c[row,:len(state)].tolist()==[s[0] for s in state]
        assert t[row,:len(state)].tolist()==[s[1] for s in state]
        np.testing.assert_array_equal(v[row,:len(state)],[s[2] for s in state])
        assert (c[row,len(state):]==0).all() and (t[row,len(state):]==-1).all()


def test_empty_slots_never_compete_even_if_zero_is_near():
    enc=np.array([np.full((2,7),.01),np.zeros((2,7)),np.zeros((2,7))])[None]
    (v,c,t),merged=bd.distance_store(enc,np.eye(14),1.,slots=3)
    assert merged.tolist()==[[False,True,True]]
    assert c.tolist()==[[3,0,0]] and t.tolist()==[[2,-1,-1]]


def test_writer_prefix_invariance():
    r=np.random.default_rng(617)
    enc=r.normal(size=(4,20,2,7))
    head=bd.distance_store(enc[:,:12],np.eye(14),.8)
    changed=enc.copy();changed[:,12:]=100
    np.testing.assert_array_equal(bd.distance_store(enc,np.eye(14),.8)[1][:,:12],head[1])
    np.testing.assert_array_equal(bd.distance_store(changed,np.eye(14),.8)[1][:,:12],head[1])


def test_saved_full_panel_scalar_integration():
    """Opt-in integration reads frozen sensor-based artifacts and no task outcomes."""
    import os,json
    from pathlib import Path
    if not os.environ.get('PRAXIS_DISTANCE_BASE'):
        pytest.skip('Set PRAXIS_DISTANCE_BASE for frozen-artifact integration.')
    base=Path(os.environ['PRAXIS_DISTANCE_BASE']);folder=base/'bounded-distance-v1'
    config=json.loads((folder/'calibration.json').read_text())
    report=json.loads((folder/'complete.json').read_text())
    assert bd.sha(folder/'calibration.json')==report['calibration']
    assert config['fit_arms']==[0,256] and config['threshold_arms']==[256,512]
    with np.load(base/'bounded-keys-v2/archive.npz') as f:encoded=f['values']
    for name in bd.NAMES:
        p=np.array(config['metrics'][name]['precision']);cut=config['metrics'][name]['threshold']
        assert bd.sha(folder/(name+'.npz'))==report['stores'][name]['sha']
        with np.load(folder/(name+'.npz')) as f:values,counts,times,merged=(f[k] for k in ('values','count','times','merges'))
        for row,history in enumerate(encoded):
            states=[]
            for tick,new in enumerate(history):
                dist=[(v-new).ravel()@p@(v-new).ravel()/14 for _,_,v in states]
                near=int(np.argmin(dist)) if states else None
                merge=near is not None and dist[near]<=cut
                assert bool(merged[row,tick])==merge
                if merge:states[near]=(states[near][0]+1,tick,new)
                elif len(states)<8:states.append((1,tick,new))
                else:
                    pick=min(range(8),key=lambda k:(states[k][0],states[k][1],k));states[pick]=(1,tick,new)
            assert counts[row,:len(states)].tolist()==[s[0] for s in states]
            assert times[row,:len(states)].tolist()==[s[1] for s in states]
            np.testing.assert_array_equal(values[row,:len(states)],[s[2] for s in states])
