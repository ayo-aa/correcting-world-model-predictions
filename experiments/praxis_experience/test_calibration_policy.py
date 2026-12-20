import numpy as np
import pytest

from calibration_policy import Design,run,check_one,METHODS,path,TARGETS
from calibration_belief import metric
from calibration_probes import POSES,free_pose,name_for,SETS,SOURCES
from calibration_map import features,regime
from calibration_rollout import units,command


def problem():
    rng=np.random.default_rng(823)
    moves=np.stack([free_pose(*args)[-1,:12] for args in [(111,51,-16),*POSES]])
    x=features(moves)
    g=metric(x)
    return x,Design(g,7,(7,8),(8,7)),rng.normal(size=(3,len(x),2))


def test_no_access_to_unselected_experiments():
    x,d,y=problem()
    for method in METHODS[:-1]:
        outcome=check_one(method,x,y,d)
        changed=np.full_like(y,np.nan)
        for i,j in enumerate(outcome.probes):
            changed[i,j]=y[i,j]
        check=check_one(method,x,changed,d)
        np.testing.assert_equal(outcome.probes,check.probes)
        np.testing.assert_array_equal(outcome.beta,check.beta)
        assert len(outcome.probes)==len(path(method))
    with pytest.raises(ValueError):run("oracle",x,lambda j:np.zeros(2),d)


def test_future_observation_does_not_determine_selection():
    x,d,y=problem()
    for name in ("anchor_active","anchor_change","anchor_entropy","pair_active","three_active"):
        before=check_one(name,x,y,d)
        other=y.copy()
        other[1:]*=-4.
        after=check_one(name,x,other,d)
        assert before.probes[:2]==after.probes[:2]
    before=check_one("anchor_geometry",x,y,d)
    after=check_one("anchor_geometry",x,600.*y,d)
    assert before.probes==after.probes


def test_equal_memory_for_equal_sequence():
    x,d,y=problem()
    a=check_one("anchor_fixed",x,y,d)
    e=Design(d.metric,7,(0,7),d.three)
    b=check_one("pair_fixed",x,y,e)
    assert a.probes==b.probes
    np.testing.assert_allclose(a.beta,b.beta)


def test_target_crosses_task_and_scene():
    records=units("recorded",TARGETS)
    assert len(set(records))==len(records)==224
    for i,task,scene in records:
        source=SETS["test"][i]
        t,s=name_for(source,"test")
        assert t!=task and s!=scene and t in SOURCES
        assert scene not in TARGETS
    assert not set(SETS["test"])&set(SETS["develop"])


def test_perfect_inverse_is_nominal_after_roundoff():
    u=free_pose(140,-100,30)[:,:12]
    for key in ("normal","base","reach","wrist","mixed","radial"):
        b,r=regime(11916,key)
        actual,summary=command(u,b,r,b,True)
        assert summary[-1]==0 and summary[0]==0 and summary[1]==0
        np.testing.assert_array_equal(actual,u)


def test_regime_precedes_all_task_commands():
    pos=free_pose(139,-62,27)[:,:12]
    b,rad=regime(11903,"mixed")
    estimate=np.array([4.,-6.,1.,3.,4.,5.])
    full,_=command(pos,b,rad,estimate,False)
    for i in range(1,len(pos)+1):
        part,_=command(pos[:i],b,rad,estimate,False)
        np.testing.assert_array_equal(part,full[:i])
