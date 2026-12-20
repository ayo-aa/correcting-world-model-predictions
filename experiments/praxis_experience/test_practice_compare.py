"""Check contrasts against direct predictions and small resamples with reassigned rates."""
import numpy as np
import pytest
import practice_compare as pc
import practice_stats as ps
from practice_data import design


def test_ties_and_candidate_thresholds():
    x=np.array([1,2,2,3,1])
    np.testing.assert_array_equal(pc.upper(x,2),[0,.5,.5,1,0])
    np.testing.assert_array_equal(pc.upper(x,3),[0,1,1,1,0])
    np.testing.assert_array_equal(pc.upper(x,0),np.zeros(5))
    with pytest.raises(ValueError):
        pc.upper(x,6)
    np.testing.assert_array_equal(pc.probability([1,1,0,1,0],x),[.5,.5,.5,1,.5])


def test_layout_conditioning_preserves_visit_counts():
    d=design("evaluation")
    g=d["group"]
    s=d["schedule"][:,0]
    rng=np.random.default_rng(6174)
    score=rng.normal(size=(len(g),4))
    score[:,1]=s-11
    ask=score>0
    x=pc.matched(ask,score,g,s)
    for condition in (g<4,g==4):
        for i in range(24):
            keep=condition&(s==i)
            assert np.isclose(ask[keep,0].sum(),x["layout_random"][keep].sum())
            for j in (0,1,2,4):
                sub=keep&((g==j) if j!=2 else np.isin(g,[2,3]))
                assert np.isclose(ask[sub,0].sum(),x["family_random"][sub].sum())
        for k in pc.RULES[1:]:
            assert np.isclose(x["matched_"+k][condition].sum(),ask[condition,0].sum())
    out=rng.integers(0,2,size=(len(g),3,5))
    report=pc.describe(out,x,ps.Paired(d["schedule"][:,3:],g,draws=10),binary=True)
    for n in ("changed","ordinary"):
        cond=g<4 if n=="changed" else g==4
        b=(out[:,:,3]-out[:,:,1])[cond].mean(1)
        a=x["observed"][cond]-x["layout_random"][cond]
        z=report[n]["comparisons"]["observed_vs_layout_random"]["mean"]
        assert np.isclose(z,np.mean(a*b))
        assert "wins" not in report[n]["comparisons"]["observed_vs_layout_random"]


def test_resampled_rate_matches_direct_loop():
    d=design("evaluation")
    g=d["group"]
    q=d["schedule"][:,3:]
    v=d["schedule"][:,0]
    r=np.random.default_rng(441)
    a=r.random(len(g))<.39
    delta=r.normal(size=(len(g),3,2))
    actual=pc.rate_intervals(g,q,v,a,delta,draws=16,seed=323,batch=6)
    for n in ("changed","ordinary"):
        mask=g<4 if n=="changed" else g==4
        primary=[]
        crossed=[]
        for all_counts,layout in ps.iter_weights(g,draws=16,seed=323,batch=1):
            h=all_counts[0]
            rate=np.empty(len(g))
            for i in range(24):
                k=mask&(v==i)
                den=h[k].sum()
                rate[k]=np.dot(h[k],a[k])/den if den else 0.
            adjusted=delta[mask]*(a[mask]-rate[mask])[:,None,None]
            primary.append(np.average(adjusted.mean(1),axis=0,weights=h[mask]))
            per=[]
            for j in np.unique(g[mask]):
                for t in range(9):
                    wt=h[mask,None]*layout[0,q[mask]]*(g[mask,None]==j)*(q[mask]//12==t)
                    per.append((wt[...,None]*adjusted).sum((0,1))/wt.sum())
            crossed.append(np.mean(per,axis=0))
        for key,values in (("ci95",primary),("crossed_ci95",crossed)):
            expect=np.quantile(values,[.025,.975],axis=0).T
            np.testing.assert_allclose([u[key] for u in actual[n]],expect,rtol=0,atol=1e-13)
