"""Verify split, measurement and balancing assumptions used by the acquisition study."""
import numpy as np
import os
from pathlib import Path
import pytest
import practice_data as pc


def test_allocations():
    for role,(n,seed,width,start) in pc.ROLES.items():
        d=pc.design(role)
        s,t,g=d["schedule"],d["arm"],d["group"]
        assert np.all(s[:,1]==s[:,2]) and len(s)==n*5
        assert np.all(t[g==0,1]==0.) and np.all(t[g==1,0]==0.)
        assert np.all(t[g==4]==0.) and len(np.unique(t[g<4],axis=0))==n*4
        assert np.all(np.abs(t[:,0])<=.012)
        assert np.all((t[:,1]>=-.4)&(t[:,1]<=.6))
        if role=="evaluation":
            assert np.all(s[:,0]//12!=s[:,1]//12)
            assert all(len(set(a))==3 for a in s[:,3:]//12)
            for k in range(5):
                for j in range(6):
                    count=24 if j<3 else 108
                    np.testing.assert_array_equal(np.bincount(s[g==k,j]),np.full(count,n//count))
        else:
            assert all(len(set(a))==4 for a in s//width)


def test_disjoint_arms():
    distinct=set()
    for name in pc.ROLES:
        cases=pc.design(name)
        rows={x.tobytes() for x in cases["arm"][cases["group"]!=4]}
        assert not rows & distinct
        distinct.update(rows)


def test_archive_plan():
    if not os.environ.get("PRAXIS_PRACTICE_BASE"):
        pytest.skip("Supply a parent archive to verify the layout plan")
    seen=set()
    for role,count in zip(pc.ROLES,(96,24,132),strict=True):
        d,items=pc.plan(Path(os.environ["PRAXIS_PRACTICE_BASE"])/"runs",role)
        ids={r["scene"] for r,_ in items}
        assert not seen & ids and len(ids)==count
        seen.update(ids)
        visits=np.zeros_like(d["schedule"])
        for e,idx in items:
            visits[tuple(idx.T)]+=1
        assert (visits==1).all()
