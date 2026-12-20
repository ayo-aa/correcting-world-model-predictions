"""Synthetic and optional sealed-input integration checks for joint analysis."""
import json
import os
from pathlib import Path
import tempfile
import numpy as np
import pytest
import joint_scores as score


def test_schedule_is_balanced_and_disjoint_across_practice_tasks():
    a=score.assignment()
    assert a.shape==(54,25) and a.min()>=0 and a.max()<24
    np.testing.assert_array_equal((a>=12).sum(0),27)
    for block in a.reshape(9,6,25):
        np.testing.assert_array_equal((block>=12).sum(0),3)


def test_strata_keep_original_masses():
    labels=np.array(['offset']*6+['damping']*6+['both']*12)
    w=score.draw_weights(np.random.default_rng(4),labels,300)
    np.testing.assert_allclose(w.sum(1),1.)
    for label,mass in [('offset',.25),('damping',.25),('both',.5)]:
        np.testing.assert_allclose(w[:,labels==label].sum(1),mass)


def test_constant_and_paired_bootstrap_are_exact():
    data=np.ones((12,24,2,1)); data[:,:,1]=.4
    boot=score.bootstrap(data,['a']*6+['b']*6,['a']*6+['b']*6+['c']*12,100,batch=7)
    np.testing.assert_allclose(boot[:,:,0],[[1.,.4]]*100)
    report=score.compare(data,boot,['gru','original'],['success'])
    assert report['paired']['gru']['original']['success']['delta_pp']==pytest.approx(60.)


def test_crossed_resampling_varies_both_machine_and_layout_units():
    rng=np.random.default_rng(3)
    data=rng.normal(size=(12,1,1,1))+rng.normal(size=(1,24,1,1))
    b=score.bootstrap(data,['a']*6+['b']*6,['a']*6+['b']*6+['c']*12,300)
    assert b.std()>.1
    assert score.interval(b[:,0,0])[0]<data.mean()<score.interval(b[:,0,0])[1]


def test_success_counts_include_all_attempts_and_preserve_pairs():
    a=np.array([[[[1.],[0.]],[[0.],[1.]]],[[[1.],[0.]],[[0.],[0.]]]])
    b=score.bootstrap(a,['a','a'],['x','x'],200)
    s=score.compare(a,b,['gru','original'],['success'])['paired']['gru']['original']['success']
    assert (s['rescues'],s['harms'],s['pairs'],s['delta_pp'])==(2,1,4,25.)


def test_leave_one_machine_preserves_original_family_weights():
    a=np.zeros((54,25,3,1)); a[:,1:7,0]=1.
    s=score.sensitivity(a,['x']*27+['y']*27,['gru','best_gru','best_physical'],['success'])
    out=s['gru']['best_gru']['omit_machine_fixed_family_weights']
    assert all(v==[.25] for v in out.values())


@pytest.mark.parametrize('column,value',[(0,.5),(1,1.),(2,1.),(3,2.),(4,22.),(5,-1.),(8,1.1),(9,121.)])
def test_invalid_outcomes_fail_closed(column,value):
    a=np.zeros(12); a[4]=-1; a[column]=value
    with pytest.raises(ValueError): score.validate_values(a,100)


def test_late_success_is_separate_from_deadline_success():
    a=np.zeros(12); a[3]=1; a[4]=-1
    score.validate_values(a,100)
    a[0]=1; a[4]=99
    with pytest.raises(ValueError): score.validate_values(a,100)


def test_estimate_cache_keeps_current_task_delay_separate():
    a=np.zeros((25,15,2,7))
    assert score.expected_trials(a,[0,1])==4
    a[1,1,0,0]=.001
    assert score.expected_trials(a,[0,1])==5


def fixture(root):
    """Write small complete five-shard archives, removed by TemporaryDirectory."""
    targets=list(range(54)); tasks=np.array([f'task{i//6}' for i in targets])
    context=dict(targets=targets,tasks=tasks,rows={},original={},panel={},settings='settings',
                 cutoff=[100]*54,summaries=[dict(success=False,success_tick=None)]*54,
                 estimates=np.zeros((54,25,15,2,7)))
    for i in targets:
        name=f'test-{i}.npz'; task=tasks[i]
        context['rows'][i]=dict(sha='probe')
        context['original'][i]=dict(file=name,task=task,sha='source')
        context['panel'][name]=dict(sha='panel')
    for part in range(5):
        folder=root/f'joint-roll-{part}-v2'; folder.mkdir()
        conditions=list(range(part,25,5)); rows=[]
        for i in targets:
            name=f'test-{i}.npz'; path=folder/name
            row=dict(file=name,scene=i,task=str(tasks[i]),source='source',panel='panel',probe='probe',trials=10)
            data=np.zeros((5,15,12)); data[:,:,4]=-1
            nominal=np.zeros(12); nominal[4]=-1
            np.savez_compressed(path,**{k:v for k,v in row.items() if k!='file'},methods=score.METHODS,conditions=conditions,keys=score.KEYS,
                                values=data,nominal=nominal)
            rows.append(dict(row,sha=score.sha(path)))
        info=dict(format='joint-transfer-v1',reference=score.FORECAST,
                  programs={k:score.sha(score.HERE/k) for k in score.ROLLOUT_PROGRAMS},settings='settings',
                  part=part,total=5,conditions=conditions,methods=score.METHODS,fields=score.KEYS,rows=rows,
                  nominal=54,cells=54*5*15,branches=540)
        (folder/'complete.json').write_text(json.dumps(info))
    return context


def test_full_five_shard_loader_and_digest_failure():
    with tempfile.TemporaryDirectory(prefix='joint-score-test-') as name:
        root=Path(name); context=fixture(root)
        values,audit=score.load_rollouts(root,context)
        assert values.shape==(54,25,15,12)
        assert audit['native_replays']==270 and audit['scored_cells']==20250
        assert audit['executed_branches']==2700
        p=root/'joint-roll-4-v2/test-0.npz'
        with p.open('ab') as f: f.write(b'changed')
        with pytest.raises(ValueError,match='Changed rollout file'):
            score.load_rollouts(root,context)


@pytest.mark.parametrize('key,value',[('nominal',53),('branches',539),('conditions',[4,9,14,19]),('total',6)])
def test_incomplete_or_wrong_shards_are_rejected(key,value):
    with tempfile.TemporaryDirectory(prefix='joint-score-test-') as name:
        root=Path(name); context=fixture(root)
        path=root/'joint-roll-0-v2/complete.json'
        info=json.loads(path.read_text()); info[key]=value; path.write_text(json.dumps(info))
        with pytest.raises(ValueError): score.load_rollouts(root,context)


def test_locked_inputs_and_independently_recomputed_forecasts():
    if not os.environ.get('JOINT_SCORE_T'):
        pytest.skip('Set JOINT_SCORE_T for the sealed-input integration check')
    t=Path(os.environ['JOINT_SCORE_T'])
    context=score.load_seal(t/'runs',t/'joint-locked-v1',t/'joint-readout-v1')
    assert context['estimates'].shape==(54,25,15,2,7)
    assert context['active_equals_fixed']
    assert context['errors']['joint_prediction_mrad'].shape==(54,25,13)


def test_full_analysis_keeps_unchanged_and_all_families_separate():
    values=np.zeros((54,25,15,12)); values[:,:,:,4]=-1
    tasks=np.repeat([f'bowl{i}' for i in range(5)]+[f'stack{i}' for i in range(4)],6)
    errors={k:np.zeros((54,25,13)) for k in ('joint_prediction_mrad','inverse_edit_mrad')}
    report=score.analyze(values,dict(tasks=tasks,errors=errors),repetitions=20)
    assert report['groups']['changed']['machines']==24
    assert report['groups']['unchanged']['machines']==1
    assert report['groups']['bowls']['layouts']==30 and report['groups']['stacks']['layouts']==24
    s=report['groups']['changed']['paired']['gru']['original']['success']
    assert s['pairs']==1296 and s['rescues']==s['harms']==0
    assert 'local_gru' not in report['groups']['changed']['forecasts']['rates']
