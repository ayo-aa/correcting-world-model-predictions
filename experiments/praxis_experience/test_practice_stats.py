"""Synthetic checks of paired arms, fixed family weights and crossed layouts."""
import json
import numpy as np
import pytest
import practice_stats as ps


def design(sizes=(36,36,36,36,36)):
    groups=np.repeat(np.arange(5),sizes)
    goals=np.concatenate([np.column_stack((np.arange(n)%108,(np.arange(n)+36)%108,
                                         (np.arange(n)+72)%108)) for n in sizes])
    return goals,groups


def test_weight_draws_keep_strata_and_layout_tasks_and_batch_invariance():
    goals,groups=design((36,72,108,36,72))
    def collect(batch):
        a,l=zip(*ps.iter_weights(groups,draws=31,seed=71,batch=batch))
        return np.concatenate(a),np.concatenate(l)
    a,l=collect(7);aa,ll=collect(13)
    np.testing.assert_array_equal(a,aa);np.testing.assert_array_equal(l,ll)
    for g in range(5):assert (a[:,groups==g].sum(1)==sum(groups==g)).all()
    assert (l.reshape(31,9,12).sum(2)==12).all()


def test_point_weights_do_not_follow_group_sample_sizes():
    goals,groups=design((36,72,108,36,72))
    x=np.broadcast_to(groups[:,None],goals.shape).astype(float)
    got=ps.summarize(x,goals,groups,draws=31,seed=2)
    for name,want in [('changed',1.5),('ordinary',4.),('offset',0.),('damping',1.),('both',2.5)]:
        row=got[name]
        assert row['mean']==want
        np.testing.assert_allclose(row['ci95'],want,atol=1e-14)
        np.testing.assert_allclose(row['crossed_ci95'],want,atol=1e-14)
        assert all(v==want for v in row['by_task'].values())
        assert all(v==want for v in row['omit_task'].values())
    assert got['changed']['group_weights']==[.25]*4
    assert got['both']['group_weights']==[.5,.5]
    assert got['changed']['arms']==252
    json.dumps(got,allow_nan=False)


def test_samples_match_separate_scalar_weighted_definition():
    goals,groups=design()
    rng=np.random.default_rng(331)
    x=rng.normal(size=(*goals.shape,3))
    fit=ps.Paired(goals,groups,draws=29,seed=91,batch=7)
    p,c=fit._samples(x)
    position=0
    for arm,layout in ps.iter_weights(groups,draws=29,seed=91,batch=11):
        for row in range(len(arm)):
            for g in range(5):
                ids=np.flatnonzero(groups==g)
                # Repeat whole arms to obtain the primary draw independently.
                repeated=np.repeat(ids,arm[row,ids])
                np.testing.assert_allclose(p[g,position],x[repeated].mean((0,1)),rtol=0,atol=1e-15)
                task_means=[]
                for task in range(9):
                    numerator=np.zeros(3);denominator=0
                    for i in ids:
                        for j in range(3):
                            if goals[i,j]//12==task:
                                weight=int(arm[row,i])*int(layout[row,goals[i,j]])
                                numerator+=weight*x[i,j];denominator+=weight
                    task_means.append(numerator/denominator if denominator else np.full(3,np.nan))
                np.testing.assert_allclose(c[g,position],np.mean(task_means,axis=0),rtol=0,atol=1e-15,equal_nan=True)
            position+=1


def test_equal_paired_effects_cancel_and_effect_columns_share_draws():
    goals,groups=design()
    r=np.random.default_rng(72);a=r.normal(size=goals.shape)
    effects=np.stack((a,-a,np.zeros_like(a),3*a),-1)
    fit=ps.Paired(goals,groups,draws=117,seed=151,batch=13)
    p,c=fit._samples(effects)
    np.testing.assert_allclose(p[:,:,0]+p[:,:,1],0,atol=0)
    np.testing.assert_array_equal(np.isfinite(c[:,:,0]),np.isfinite(c[:,:,1]))
    finite=np.isfinite(c[:,:,0])
    np.testing.assert_allclose((c[:,:,0]+c[:,:,1])[finite],0,atol=0)
    np.testing.assert_allclose(p[:,:,3],3*p[:,:,0],atol=1e-15)
    np.testing.assert_array_equal(p[:,:,2],0)
    got=fit.summarize(effects)
    for section in ps.SECTIONS:
        assert len(got[section])==4
        assert got[section][2]['ci95']==[0.,0.]
        np.testing.assert_allclose(got[section][1]['ci95'],-np.array(got[section][0]['ci95'])[::-1])


def test_three_targets_use_one_arm_multiplicity():
    goals,groups=design()
    x=np.repeat(np.arange(len(groups),dtype=float)[:,None],3,axis=1)
    fit=ps.Paired(goals,groups,draws=83,seed=10)
    primary,_=fit._samples(x[:,:,None])
    arm=np.concatenate([a for a,_ in ps.iter_weights(groups,draws=83,seed=10)])
    for g in range(5):
        ids=np.flatnonzero(groups==g)
        want=arm[:,ids]@x[ids,0]/len(ids)
        np.testing.assert_array_equal(primary[g,:,0],want)


def test_sparse_crossings_are_counted_and_missing_task_is_explicit():
    groups=np.repeat(np.arange(5),3)
    goals=np.tile(np.array([[0,12,24],[36,48,60],[72,84,96]]),(5,1))
    values=np.ones(goals.shape)
    report=ps.summarize(values,goals,groups,draws=500,seed=29)
    for section in ps.SECTIONS:
        row=report[section]
        assert 0<=row['crossed_valid']<500
        assert row['crossed_invalid']+row['crossed_valid']==500
        assert row['ci95']==[1.,1.]
        if row['crossed_valid']<2:assert row['crossed_ci95'] is None
    goals=goals.copy();goals[goals==96]=84
    report=ps.summarize(values,goals,groups,draws=30)
    assert report['changed']['crossed_valid']==0
    assert report['changed']['crossed_mean'] is None
    assert report['changed']['by_task'][ps.TASKS[-1]] is None
    json.dumps(report,allow_nan=False)


def test_omitting_a_task_preserves_group_and_equal_task_weights():
    goals,groups=design((36,72,108,36,72))
    x=(goals//12+2*groups[:,None]).astype(float)
    report=ps.summarize(x,goals,groups,draws=31)
    row=report['changed']
    assert row['mean']==7.
    for task,name in enumerate(ps.TASKS):
        assert row['by_task'][name]==task+3.
        assert row['omit_task'][name]==np.mean(np.delete(np.arange(9),task))+3.


def test_layout_sensitivity_detects_shared_layout_variation():
    # Every layout effect repeats across arms. Layout draws preserve that shared
    # variation while additional arms stabilize the fixed-layout primary mean.
    goals,groups=design((432,)*5)
    noise=np.random.default_rng(712).normal(size=108)
    x=noise[goals]
    fit=ps.Paired(goals,groups,draws=400,seed=312)
    p,c=fit._samples(x[:,:,None])
    assert c[:4,:,0].mean(0).std()>2*p[:4,:,0].mean(0).std()


def test_registered_design_without_reading_measurements():
    from practice_data import design as protocol
    d=protocol('evaluation');goals=d['schedule'][:,3:];groups=d['group']
    # Two arbitrary synthetic effects exercise the actual 2160-arm assignment.
    x=np.stack((goals/108,np.broadcast_to(groups[:,None]/4,goals.shape)),-1)
    out=ps.summarize(x,goals,groups,draws=31,seed=112,batch=7)
    assert out['design']['balanced_layouts_within_group']
    assert out['design']['group_counts']=={str(g):432 for g in range(5)}
    assert out['changed'][0]['arms']==1728 and out['changed'][0]['observations']==5184
    assert out['ordinary'][0]['arms']==432
    for section in ps.SECTIONS:
        for row in out[section]:
            assert row['crossed_valid']==31
            np.testing.assert_allclose(row['mean'],row['crossed_mean'],atol=1e-14)


def test_input_validation_and_immutability():
    goals,groups=design();x=np.zeros(goals.shape)
    saved=[a.copy() for a in (goals,groups,x)]
    ps.summarize(x,goals,groups,draws=3)
    for a,b in zip((goals,groups,x),saved):np.testing.assert_array_equal(a,b)
    for kwargs in ({'draws':1},{'draws':True},{'draws':3.5},{'seed':-1},{'batch':0}):
        with pytest.raises(ValueError):ps.summarize(x,goals,groups,**kwargs)
    for bad in (x[:3],np.full_like(x,np.nan),np.zeros((*x.shape,0)),x.astype(complex),np.zeros(len(groups))):
        with pytest.raises(ValueError):ps.summarize(bad,goals,groups,draws=3)
    for bad in (goals[:,:2],goals+108,goals.astype(float)):
        with pytest.raises(ValueError):ps.summarize(x,bad,groups,draws=3)
    for bad in (groups%4,groups.astype(float),groups[:,None]):
        with pytest.raises(ValueError):ps.summarize(x,goals,bad,draws=3)


def test_primary_bootstrap_variance_matches_multinomial_formula():
    goals,groups=design()
    a=np.sin(np.arange(len(groups)))
    x=np.repeat(a[:,None,None],3,axis=1)
    fit=ps.Paired(goals,groups,draws=20000,seed=931,batch=128)
    p,_=fit._samples(x)
    want=np.array([np.var(a[groups==g])/sum(groups==g) for g in range(5)])
    np.testing.assert_allclose(np.var(p[:,:,0],axis=1),want,rtol=.05,atol=0)
    np.testing.assert_allclose(np.var(p[:4,:,0].mean(0)),want[:4].sum()/16,rtol=.05,atol=0)


def test_full_statistics_are_stable_across_batch_sizes():
    goals,groups=design()
    x=np.random.default_rng(719).normal(size=(*goals.shape,2))
    a=ps.summarize(x,goals,groups,draws=71,seed=27,batch=1)
    b=ps.summarize(x,goals,groups,draws=71,seed=27,batch=24)
    for section in ps.SECTIONS:
        for aa,bb in zip(a[section],b[section]):
            np.testing.assert_allclose(aa['ci95'],bb['ci95'],rtol=0,atol=1e-14)
            np.testing.assert_allclose(aa['crossed_ci95'],bb['crossed_ci95'],rtol=0,atol=1e-14)
            assert aa['crossed_valid']==bb['crossed_valid']
