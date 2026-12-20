"""Check nested menus, missing goals, decomposition signs, and information controls."""
import numpy as np

from choice_switch import ARMS,REPLACE,explain
from goal_offsets import join,relative
from margin_choice import action_scores
from goal_reference import compute


def test_union_and_arm_indices():
    a = np.broadcast_to(np.arange(25)[None,:,None,None],(2,25,3,3))
    b = np.broadcast_to(np.r_[0,25:47][None,:,None,None],(2,23,3,3))
    out = join(a,b,"all")
    np.testing.assert_array_equal(out[0,:,1,2],np.arange(47))
    np.testing.assert_array_equal(out[:,ARMS],join(a,b,"arms"))
    np.testing.assert_array_equal(REPLACE[ARMS],ARMS)
    assert set(REPLACE)==set(ARMS)


def test_unchanged_predictions_and_common_translation():
    rng = np.random.default_rng(75)
    pred = rng.normal(size=(7,47,3,3))
    shifted = pred+rng.normal(size=(7,1,3,3))
    np.testing.assert_allclose(relative(pred),relative(shifted),atol=1.e-10)
    mask = np.ones((7,3),bool)
    truth = rng.normal(size=pred.shape)
    for d in (5,15,30):
        a,b = [action_scores(p,truth,mask,d,True,{"never":1.e5}) for p in (pred,shifted)]
        for k in a:
            np.testing.assert_allclose(a[k],b[k],atol=1.e-10)
        np.testing.assert_array_equal(a["arms"],a["never"])
        np.testing.assert_array_equal(a["radius"],a["full" if d>12 else "arms"])


def test_computed_grip_contribution_and_identical_prediction_offset():
    # A target 5 mm to the right. The selected grip overshoots by 4 mm.
    pred = np.zeros((1,47,3,3))
    pred[:,1,:,0] = 3.
    pred[:,2,:,0] = 2.
    pred[:,20,:,0] = 5.
    truth = pred.copy()
    truth[:,20,:,0] = 9.
    mask = np.ones((1,3),bool)
    goal = np.broadcast_to([5.,0.,0.],(1,1,3,3))
    a = explain(pred,truth,goal,mask,np.ones((1,47),bool))
    assert a["arm"]==1. and a["fingers"]==1. and a["total"]==2.
    assert a["closed_loss"]==1. and a["open_loss"]==0.
    b = compute(pred,truth,goal,mask)
    assert b["grip_effect"]==1. and b["arm_effect"]==1.
    assert b["moving_contribution"]==0. and b["other_contribution"]==2.
