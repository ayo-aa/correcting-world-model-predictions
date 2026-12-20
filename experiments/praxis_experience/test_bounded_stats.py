"""Validate both paired estimands using designed IDs and synthetic effects only."""
import json
import numpy as np
import pytest

from bounded_stats import Paired, TASKS


def test_direct_draw_by_draw_oracle_on_unbalanced_sparse_goals():
    goal = np.array([[0,0,1],[1,1,12],[12,12,0],[13,13,1]])
    x = np.arange(12).reshape(4,3).astype(float)
    x[:,1] *= -1
    stats = Paired(goal,replicates=412,seed=74,batch=13)
    selected,values = stats._data(x,None)
    p,c = stats._bootstrap(selected,values)
    history,layout = stats._draws()
    reference = []
    for i in range(stats.replicates):
        h,l = history[i],layout[i]
        direct = x[np.repeat(np.arange(4),h)].mean()
        assert p[i,0] == pytest.approx(direct)
        means = []
        for task in (0,1):
            subset = []
            for row in range(len(x)):
                for col in range(x.shape[1]):
                    gid = goal[row,col]
                    if gid//12 == task:
                        subset += [x[row,col]]*(int(h[row])*int(l[gid]))
            if subset:
                means.append(np.mean(subset))
        if len(means)==2:
            expect = np.mean(means)
            assert c[i,0] == pytest.approx(expect)
            reference.append(expect)
        else:
            assert np.isnan(c[i,0])
    result = stats.summarize(x)
    assert 2 < len(reference) == result["crossed_valid"] < stats.replicates
    np.testing.assert_allclose(result["crossed_ci95"],np.quantile(reference,[.025,.975]))
    assert result["mean"] == pytest.approx(x.mean())
    assert result["crossed_mean"] == pytest.approx(np.mean([x[goal//12==t].mean() for t in (0,1)]))
    assert result["mean"] != pytest.approx(result["crossed_mean"])
    assert result["omit_task"][TASKS[0]] == result["by_task"][TASKS[1]]
    assert result["omit_task"][TASKS[1]] == result["by_task"][TASKS[0]]
    json.dumps(result,allow_nan=False)


def test_every_pair_stays_together_after_reusing_layout():
    goal = np.array([[0,0,12,12],[1,1,12,12],[0,0,13,13],[1,1,13,13]])
    d = np.tile([1,-1,-1,1],(4,1))
    stats = Paired(goal,replicates=201)
    result = stats.summarize(d,binary=True)
    assert result["n"] == 16 and result["blocks"] == 4
    assert result["wins"] == result["losses"] == 8 and result["ties"] == 0
    assert result["ci95"] == result["crossed_ci95"] == [0.,0.]
    for index in ([0,1],[2,3]):
        item = stats.summarize(d,index,binary=True)
        assert item["mean"] == 0 and item["crossed_ci95"] == [0.,0.]
        assert list(item["omit_task"].values()) == [None]


def test_fixed_task_weights_despite_missing_intersections_and_task_imbalance():
    goal = np.array([[0,0,12],[1,0,12],[1,2,13],[1,1,12]])
    x = np.where(goal < 12,2.,6.)
    result = Paired(goal,replicates=200).summarize(x)
    assert result["mean"] == pytest.approx(10/3)
    assert result["crossed_mean"] == 4
    np.testing.assert_allclose(result["crossed_ci95"],[4.,4.])
    assert 0 < result["crossed_valid"] < result["replicates"]


def test_missing_intersections_cannot_silently_drop_a_task():
    goal = np.array([[0,12],[1,13]])
    stats = Paired(goal,replicates=8)
    _,layout = stats._draws()
    # Draw only the last slot in each task, which is absent in this tiny fixture.
    layout.fill(0)
    layout[:,11::12] = 12
    item = stats.summarize(np.ones_like(goal))
    assert item["crossed_valid"] == 0 and item["crossed_ci95"] is None
    assert item["ci95"] == [1.,1.]
    json.dumps(item,allow_nan=False)


def test_deterministic_subsets_effects_and_batch_boundaries():
    goal = np.random.default_rng(41).integers(0,24,(30,5))
    data = np.random.default_rng(83).integers(-1,2,(30,5))
    ids = [1,3,4]
    selected = data[:,ids]
    x = np.stack([data,-2.*data],axis=-1)
    a = Paired(goal,seed=3,replicates=137,batch=9)
    b = Paired(goal,seed=3,replicates=137,batch=63)
    pair = a.summarize(x,ids,binary=[True,False])
    assert pair[0] == a.summarize(selected,ids,binary=True)
    assert pair[0] == b.summarize(data,np.isin(np.arange(5),ids),binary=True)
    assert "wins" not in pair[1]
    for key in ("ci95","crossed_ci95"):
        np.testing.assert_allclose(pair[1][key],-2*np.array(pair[0][key][::-1]))
    one = a.summarize(data,1)
    assert one == a.summarize(data[:,1:2],slice(1,2))
    assert b.summarize(data[:,:1],0) == a.summarize(data,0)
    h,l = a._draws()
    np.testing.assert_array_equal(h.sum(1),np.full(137,30))
    np.testing.assert_array_equal(l.reshape(137,9,12).sum(2),np.full((137,9),12))


def test_registered_balance_and_full_replication_count():
    from bounded_stream import design
    goal = design()["goal"]
    stats = Paired(goal)
    assert stats.replicates == 20000
    for first,last in ((0,6),(6,8),(8,9),(9,10),(10,11)):
        balance = stats.balance(slice(first,last))
        assert balance["balanced_tasks"] and balance["balanced_layouts"]
        assert balance["n"] == 648*(last-first)
        assert balance["layout_counts"] == [6*(last-first)]*108
        assert balance["distinct_history_layout_pairs"] == 648*max(1,(last-first)//2)
        json.dumps(balance,allow_nan=False)
    binary = np.random.default_rng(23).integers(-1,2,goal.shape)
    summary = stats.summarize(binary,range(6),binary=True)
    assert summary["n"] == 3888 and summary["crossed_valid"] == 20000
    assert summary["mean"] == pytest.approx(summary["crossed_mean"])
    assert summary["wins"] - summary["losses"] == binary[:,:6].sum()
    assert stats.summarize(binary,8)["crossed_valid"] == 20000
    json.dumps(summary,allow_nan=False)


@pytest.mark.parametrize("columns", [[],[1,1],[-1],[2],np.array([True]),[.2]])
def test_invalid_columns(columns):
    with pytest.raises(ValueError):
        Paired([[0,1]],replicates=7).summarize([[1,0]],columns)


def test_invalid_goals_and_incomplete_or_ambiguous_effects():
    for value in ([[108]],[[-1]],[[1.]],[],[[]],[1,2]):
        with pytest.raises(ValueError):
            Paired(value)
    for config in ({"seed":-1},{"batch":0},{"replicates":1}):
        with pytest.raises(ValueError):
            Paired([[0]],**config)
    a = Paired([[0,1]],replicates=7)
    for delta in ([],[[np.nan,0]],[[1]],[[1,0],[0,1]]):
        with pytest.raises(ValueError):
            a.summarize(delta)
    with pytest.raises(ValueError):
        a.summarize([[2,0]],binary=True)
    with pytest.raises(ValueError):
        a.summarize([[1,0]],binary=[True,False])
