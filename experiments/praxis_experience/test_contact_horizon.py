"""Check the common-action value and single scheduled change."""
from types import SimpleNamespace
import numpy as np
from contact_horizon import value,tape_panel
from contact_replan import Trial
from contact_panel import intervene


def test_an_outcome_change_need_not_alter_the_best_action():
    v=value([[[1,0],[1,1]],[[0,0],[0,1]],[[1,0],[0,1]],[[0,0],[0,0]]])
    assert v["changed"].tolist()==[True,True,True,False]
    assert v["gap"].tolist()==[0.,0.,.5,0.]
    assert v["available"].tolist()==[2,1,2,0]


def test_longer_observation_and_common_window_filter():
    rows=[dict(task="a",scene=1,first=21,
        rows=[dict(tick=21,remaining=98,hits=[[7,-1],[-1,20]]),
              dict(tick=33,remaining=86,hits=[[-1,-1],[76,-1]])])]
    assert tape_panel(rows,12,2)["disjoint"]==0
    assert tape_panel(rows,24,2)["disjoint"]==1
    assert tape_panel(rows,24,2,limit=96)["windows"]==1
    assert tape_panel(rows,None,2,first=True)["mean_gain"]==.5


def test_grip_and_friction_change_only_at_the_planned_step():
    sim=SimpleNamespace(task=SimpleNamespace(_pad_ids={1:"left",3:"right"}),
                        model=SimpleNamespace(geom_friction=np.ones((4,3))))
    intervention=Trial(sim,33,1,4)
    u=np.zeros((12,13),dtype=float)
    for t in (21,33,45):
        past=np.zeros((t,13))
        sent,k,*_=intervention.select("test",None,None,u,past,past,None,None,None)
        assert k==(4 if t==33 else 0)
        np.testing.assert_array_equal(sent,intervene(past[-6:],u)[k])
        expected=1. if t<33 else .35
        np.testing.assert_array_equal(sim.model.geom_friction[:,0],[1.,expected,1.,expected])
