"""Check cross-estimator calibration and two-measurement reader normalization."""
import numpy as np
import pytest
from scipy.special import expit
import bounded_distance_read as br


def example():
    r=np.random.default_rng(441)
    truth=r.normal(0,.1,(40,1,1,2,7))
    source=truth+r.normal(0,.002,(40,4,3,2,7))
    current=truth*.6+r.normal(0,.007,(40,4,3,2,7))
    tasks=np.array([r.choice(6,4,replace=False) for _ in range(40)])
    return current,source,tasks


def test_cross_estimator_metric_matches_scalar():
    q,p,_=example();mean,w=br.fit_diagonal(q,p)
    difference=np.array([(b-a).ravel() for qa,pa in zip(q,p) for i in range(4) for j in range(4) if i!=j
                         for a in qa[i] for b in pa[j]])
    np.testing.assert_allclose(mean,difference.mean(0),atol=1e-16,rtol=0)
    variance=np.var(difference/br.write_control.STANDARD,axis=0)
    ridge=max(variance.mean()*1e-6,np.finfo(float).eps)
    np.testing.assert_allclose(w,1/((variance+ridge)*br.write_control.STANDARD**2),rtol=1e-13)
    got=br.distance(q[:,0,0],p[:,1],mean,w)
    want=np.array([[np.mean(((v-q[i,0,0]).ravel()-mean)**2*w) for v in pa[1]] for i,pa in enumerate(p)])
    np.testing.assert_allclose(got,want,rtol=1e-14)


def test_current_replica_mapping_uses_correct_arm_and_movement():
    q,p,t=example()
    source,bank,y,target,meta=br.write_control.banks(p,t,width=5,n=100,seed=1)
    query,other,yy,tt=br.paired_banks(q,p,t,5,100,1)
    np.testing.assert_array_equal(bank,other);np.testing.assert_array_equal(y,yy);np.testing.assert_array_equal(target,tt)
    for i in range(100):
        arm,m=meta['query_arm'][i],meta['query_move'][i]
        rep=np.flatnonzero(np.all(p[arm,m]==source[i],axis=(1,2)))
        assert len(rep)==1;np.testing.assert_array_equal(query[i],q[arm,m,rep[0]])


def test_balanced_logistic_recovers_known_density_ratio():
    # Equal-variance Gaussian classes have affine log density ratios.
    r=np.random.default_rng(191)
    y=np.arange(60000)%2==0
    d=r.normal(np.where(y,5.,7.),1.)
    fit,report=br.logistic(d,y)
    np.testing.assert_allclose(fit,[12.,2.],atol=.16,rtol=0)
    assert report['positive']==report['negative']==30000
    assert report['loss']<.4


def test_monotone_logistic_respects_boundary_when_distance_is_uninformative():
    d=np.arange(200,dtype=float)/10;y=np.arange(200)%2==0
    fit,_=br.logistic(d,y)
    assert fit[1]>=0


@pytest.mark.parametrize('kind',['hard','soft'])
def test_masking_and_candidate_permutation(kind):
    d=np.array([[2.,1.,0.],[.5,2.,1.]])
    occupied=np.array([[True,True,False],[True,False,False]])
    cfg={'threshold':.75,'logistic':[2.,1.]}
    p=br.probabilities(d,occupied,cfg,kind)
    assert (p[:,:-1][~occupied]==0).all()
    np.testing.assert_allclose(p.sum(1),1.)
    perm=np.array([2,0,1]);again=br.probabilities(d[:,perm],occupied[:,perm],cfg,kind)
    np.testing.assert_allclose(again[:,:-1],p[:,perm]);np.testing.assert_allclose(again[:,-1],p[:,-1])
    if kind=='hard':np.testing.assert_array_equal(p,[[0,0,0,1],[1,0,0,0]])
    else:
        np.testing.assert_allclose(p[1,0],expit(1.5))
        expected=np.exp([0.,1.,0.]);expected/=expected.sum()
        np.testing.assert_allclose(p[0,[0,1,3]],np.array([expected[0]/2,expected[1]/2,expected[2]])/np.sum([expected[0]/2,expected[1]/2,expected[2]]))


def test_empty_bank_rejected():
    with pytest.raises(ValueError):br.probabilities(np.ones((2,3)),np.zeros((2,3),bool),{'threshold':1},'hard')


def test_saved_readers_independent_scalar_integration():
    import os,json
    from pathlib import Path
    if not os.environ.get('PRAXIS_DISTANCE_BASE'):
        pytest.skip('Set PRAXIS_DISTANCE_BASE for frozen-artifact integration.')
    base=Path(os.environ['PRAXIS_DISTANCE_BASE']);folder=base/'bounded-distance-read-v1'
    cfg=json.loads((folder/'calibration.json').read_text());info=json.loads((folder/'complete.json').read_text())
    assert br.sha(folder/'calibration.json')==info['calibration']
    assert br.sha(folder/'assigned.npz')==info['assigned'] and br.sha(folder/'records.npz')==info['records']
    with np.load(base/'bounded-assigned-v2/assigned.npz') as f:local=f['local']
    rng=np.random.default_rng(616)
    with np.load(folder/'assigned.npz') as output,np.load(folder/'records.npz') as records:
        for bank,path in [('learned',base/'bounded-keys-v2/learned.npz'),('diagonal',base/'bounded-distance-v1/diagonal.npz')]:
            with np.load(path) as f:values,count=f['values'],f['count']
            for b,q,h in zip(rng.integers(648,size=100),rng.integers(11,size=100),rng.integers(2,size=100)):
                row=2*b+h;current=local[b,q,h]
                distance=np.array([np.mean(((v-current).ravel()-cfg['mean'])**2*cfg['weight']) for v in values[row]])
                occupied=np.flatnonzero(count[row]>0)
                for kind in ('hard','soft'):
                    label=bank+'_'+kind;p=np.zeros(9)
                    if kind=='hard':
                        nearest=occupied[np.argmin(distance[occupied])]
                        p[nearest if distance[nearest]<=cfg['threshold'] else 8]=1
                    else:
                        a,slope=cfg['logistic'];scores=[a-slope*distance[k]-np.log(len(occupied)) for k in occupied]+[0.]
                        scores=np.exp(np.array(scores)-max(scores));scores/=sum(scores)
                        p[occupied]=scores[:-1];p[-1]=scores[-1]
                    expected=p[-1]*current+sum((p[k]*values[row,k] for k in occupied),start=np.zeros((2,7)))
                    np.testing.assert_allclose(records['p_'+label][b,q,h],p,atol=2e-14,rtol=0)
                    np.testing.assert_allclose(output[label][b,q,h],expected,atol=2e-14,rtol=0)
