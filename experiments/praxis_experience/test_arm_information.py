import numpy as np
from arm_information import conditional,eval_choices


def test_information_changes_best_option():
    d=np.array([[[1.,4.],[5.,2.],[1.,4.],[5.,2.]]])
    unknown=eval_choices(d,[0,0,0,0])
    assert np.isclose(unknown.mean(),1.5)
    np.testing.assert_allclose(eval_choices(d,[1,3,1,3]),0.)
    np.testing.assert_allclose(eval_choices(d,[1,1,2,2]),unknown)
    assert conditional(d,[1,1,1,1]).shape==d.shape


def test_information_irrelevant_when_rank_is_unchanged():
    d=np.array([[[1.,2.,3.],[2.,4.,9.],[3.,4.,8.],[1.,6.,9.]]])
    np.testing.assert_allclose(eval_choices(d,[1,1,1,1]),0.)
