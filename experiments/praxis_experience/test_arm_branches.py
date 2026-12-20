"""Checks of the arm interventions independent of the checkpoint."""
import numpy as np
import pytest

from arm_branches import (PROBES,QUERY,MOVES,TICKS,DURATION,PHASE,RADIUS,
                          WORLDS,FIT,NOVEL,perturb,transmit)


def commands():
    p=np.arange(21*12,dtype=np.float32).reshape(21,12)*.0005
    p[:,3:]=np.tile(np.eye(3).reshape(1,9),(21,1))
    return p


def test_first_row_and_axis_changes():
    poses=commands()
    original=poses.copy()
    moves=perturb(poses)
    np.testing.assert_array_equal(poses,original)
    np.testing.assert_array_equal(moves[0],poses[:TICKS])
    np.testing.assert_array_equal(moves[:,0],np.tile(poses[0],(len(MOVES),1)))
    deltas=moves[:,DURATION:,:3]-moves[:1,DURATION:,:3]
    np.testing.assert_allclose(np.linalg.norm(deltas[1:9],axis=-1),RADIUS,atol=1.e-7)
    for i in (1,3,5,7):np.testing.assert_allclose(deltas[i]+deltas[i+1],0,atol=1.e-7)
    assert len(set(PROBES)&set(QUERY))==0
    assert len(np.unique(np.round(deltas[1:9,-1],5),axis=0))==8
    assert not set(FIT)&set(NOVEL) and len(WORLDS)==13


def test_delay_does_not_extrapolate():
    poses=commands()
    moves=perturb(poses)
    np.testing.assert_array_equal(moves[-2,-1],poses[TICKS-1+PHASE])
    np.testing.assert_array_equal(moves[-1,-1],poses[TICKS-1-PHASE])
    for d in (0,1,2,3,4):
        q=transmit(moves,d)
        np.testing.assert_array_equal(q[:,d:],moves[:,:TICKS-d])
        np.testing.assert_array_equal(q[:,:d],np.repeat(moves[:,:1],d,axis=1))
    with pytest.raises(AssertionError):perturb(poses[:TICKS])
    with pytest.raises(AssertionError):transmit(moves,-1)
