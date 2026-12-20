import numpy as np
from timing_probe import M,phases
from timing_score import compare,summarize


def example():
    q=np.zeros((M,13))
    q[:,3:12]=np.eye(3).ravel()
    q[:,1]=np.arange(M)*.01
    a,b=q[phases()]
    return q,np.stack([q,a,b,q,q,a])


def test_ideal_timed_response_and_controls():
    q,u=example()
    out=compare(u,q,q)
    assert out["complete"] and out["exact_repeat"]
    assert out["request_net"]==out["recorded_net"]==1.
    assert out["sham"]["request"]["projection"]==0.
    assert out["cpu_vs_h100"]["mean_mm"]==0.
    assert np.isclose(compare(u[[0,2,1,3,4,2]],q,q)["request_net"],-1.)


def test_incomplete_pairs_are_visible_but_excluded():
    q,u=example()
    good=compare(u,q,q)
    row=compare(u[:3],q,q)
    assert not row["complete"] and "sham" not in row
    r=summarize({"first-1":good,"second-1":row,"first-2":good,"second-2":good})
    assert r["n_complete"]==3 and r["n_pairs"]==1
    assert r["request"]["by_scene"]=={"2":1.}
