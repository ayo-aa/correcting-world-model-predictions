"""Tests for matched retained-memory priors and coherent conditional means."""
import numpy as np
import pytest
import os
import json
from pathlib import Path
import joint_recall_prior as prior
import joint_recall as original


@pytest.mark.parametrize('width',prior.WIDTHS)
def test_equal_likelihoods_recover_each_original_entry_prior(width):
    probability=prior.weights(np.zeros((3,width)),np.zeros(3))
    np.testing.assert_allclose(probability[:,:width],1/16,atol=1.e-15)
    np.testing.assert_allclose(probability[:,-1],1-width/16,atol=1.e-15)
    np.testing.assert_allclose(probability.sum(1),1.)


def test_full_bank_exactly_recovers_original_posterior():
    rng=np.random.default_rng(21);old=rng.normal(size=(12,8));new=rng.normal(size=12)
    np.testing.assert_allclose(prior.weights(old,new),np.exp(original.posterior(old,new)),rtol=0.,atol=2.e-15)


@pytest.mark.parametrize('width',(1,2,4))
def test_retained_memory_has_the_correct_odds_against_unfamiliar(width):
    p=prior.weights(np.full((1,width),np.log(4.)),np.zeros(1))
    expected=(width/16*4)/(1-width/16)
    assert p[0,:width].sum()/p[0,-1]==pytest.approx(expected)


def test_only_the_new_arm_component_changes_when_conditional_mean_changes():
    rng=np.random.default_rng(5);mem=rng.normal(size=(4,8,2,7))
    a=rng.normal(size=(4,2,7));b=rng.normal(size=(4,2,7))
    p=prior.weights(np.zeros((4,8)),np.zeros(4))
    np.testing.assert_allclose(prior.combine(p,mem,b)-prior.combine(p,mem,a),.5*(b-a),atol=1.e-15)


def test_cluster_ratio_interval_preserves_different_group_denominators():
    blocks=np.array([0,0,1,1,1,1]);mask=np.ones(6,bool);values=np.array([0.,0.,1.,1.,1.,1.])
    result=prior.interval(values,mask,blocks,replicates=100)
    assert result['mean']==pytest.approx(2/3)
    assert result['n']==6 and result['ci95']==[0.,1.]


def test_forgetting_changes_presence_labels_without_changing_history_labels():
    returning=np.tile([True,False],16);slot=np.repeat(np.arange(8),4)
    blocks=np.zeros(32,int);p=prior.weights(np.zeros((32,2)),np.zeros(32))
    out=prior.summarize(p,np.zeros(32),np.ones(32),returning,slot,blocks,2)
    assert out['detection']['return_full_history']['acceptance']['n']==16
    assert out['detection']['present_in_retained_bank']['acceptance']['n']==4
    assert out['detection']['absent_from_retained_bank']['acceptance']['n']==28
    assert out['forecasts']['return']['local_minus_recall_mrad']['mean']==1.


@pytest.mark.parametrize('width',[0,3,9])
def test_unsupported_widths_fail(width):
    with pytest.raises(ValueError):prior.weights(np.zeros((1,width)),np.zeros(1))


def test_saved_sensitivity_preserves_main_and_coherent_component_identity():
    if not os.environ.get('RECALL_PRIOR_T'):
        pytest.skip('Set RECALL_PRIOR_T for the exported sensitivity check')
    base=Path(os.environ['RECALL_PRIOR_T']);folder=base/'recall-prior-v2'
    report=json.loads((folder/'complete.json').read_text())
    assert original.sha(folder/'predictions.npz')==report['predictions']
    assert original.sha(base/'recall-assigned-v1/complete.json')==prior.MAIN
    with np.load(folder/'predictions.npz',allow_pickle=False) as z, np.load(base/'recall-assigned-v1/predictions.npz',allow_pickle=False) as old:
        np.testing.assert_allclose(z['k2_w8_sensor'],old['recall'],atol=3.e-13,rtol=0.)
        for k in prior.PREFIXES:
            for width in prior.WIDTHS:
                p=z[f'k{k}_w{width}_probability']
                np.testing.assert_allclose(p.sum(1),1.,atol=1.e-12,rtol=0.)
                delta=z[f'k{k}_w{width}_coherent']-z[f'k{k}_w{width}_sensor']
                expected=p[:,-1,None,None]*(z[f'k{k}_local_coherent']-z[f'k{k}_local_sensor'])
                np.testing.assert_allclose(delta,expected,atol=1.e-14,rtol=0.)
                if k==4:
                    entry=report['results']['4']['widths'][str(width)]['estimates']
                    for kind in ('sensor','coherent'):
                        assert entry[kind]['forecasts']==entry[kind]['common_tail_steps5_to12']
