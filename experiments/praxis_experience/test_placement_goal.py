import numpy as np
from placement_goal import Goal, align_fingers
from response_design import deliver


def test_tower_has_no_prescribed_order():
    xyz=np.zeros((4,12,3,3))
    xyz[:,:,:,2]=[.125,.025,.075]
    touch=np.zeros(xyz.shape[:-1])
    touch[1,-4,0]=.6
    xyz[2,-3,2,1]=.04
    xyz[3,-1,:,2]+=.03
    g=Goal("stack_three_blocks",0.,4,(0,1,2),(.025,)*3)
    np.testing.assert_array_equal(g.evaluate(xyz,touch),[1,0,0,0])


def test_two_objects_both_free():
    xyz=np.zeros((4,12,2,3))
    xyz[:,:,:,2]=.031
    xyz[1,:,0,0]=.089
    touch=np.zeros(xyz.shape[:-1])
    touch[2,-3,1]=.8
    touch[3,-5,1]=.9
    g=Goal("two_blocks_in_bowl",0.,4,(0,1),(.025,.025),(0.,0.),.08)
    np.testing.assert_array_equal(g.evaluate(xyz,touch),[1,0,0,1])


def test_delayed_fingers_and_arm_match_requests_across_boundaries():
    original=np.random.default_rng(16).random((69,13))
    for delay in range(5):
        issued=original[:21].copy()
        actual=[]
        for t in (21,33,45,57):
            segment=align_fingers(original[t-6:t],original[t:t+12],delay)
            actual.append(deliver(issued[-6:],segment,delay))
            issued=np.vstack((issued,segment))
        np.testing.assert_array_equal(np.vstack(actual),original[21-delay:69-delay])
