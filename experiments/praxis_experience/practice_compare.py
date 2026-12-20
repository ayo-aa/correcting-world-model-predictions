"""Assess the incremental information in the decision to seek another observation.

The primary contrast uses the expectation from assigning the same number of
additional movements uniformly inside each initial practice layout. Every arm
retains both of its own potential outcomes and all three of its future goals.
"""
from __future__ import annotations
import numpy as np
import practice_stats as ps
from joint_response import require

RULES=("observed","commands","surprise","disagreement")
BASIC=("original","first","routine","deliberate")
TEST=(("observed","first"),("observed","original"),("observed","deliberate"),
      ("observed","routine"),("deliberate","routine"),("deliberate","first"),
      ("first","original"),("routine","first"),("deliberate","original"),
      ("observed","observed_routine"),("observed","global_random"),
      ("observed","layout_random"),("observed","family_random"),
      ("observed","matched_commands"),("observed","matched_surprise"),
      ("observed","matched_disagreement"),("observed","commands"),
      ("observed","surprise"),("observed","disagreement"))
STRONG=(("observed","wait"),("first","wait"),("deliberate","wait"),("wait","original"))


def probability(ask,layout):
    """The expected choice under uniform within-cell permutations without replacement."""
    x,g=np.asarray(ask),np.asarray(layout)
    require(x.ndim==g.ndim==1 and x.shape==g.shape and len(x) and np.isin(x,[0,1]).all(),
            "Supply one binary selection and one cell per arm")
    _,i=np.unique(g,return_inverse=True)
    return np.bincount(i,weights=x)[i]/np.bincount(i)[i]


def upper(scores,n):
    """Allocate n visits to largest scores in expectation. Split ties uniformly."""
    s=np.asarray(scores)
    require(np.isfinite(s).all() and s.ndim==1 and 0<=n<=len(s)
            and isinstance(n,(int,np.integer)),"Invalid selection count or scores")
    if n==0 or n==len(s):
        return np.full(len(s),float(n>0))
    v=np.partition(s,-n)[-n]
    a=(s>v).astype(float)
    a[s==v]=(n-a.sum())/np.sum(s==v)
    return a


def matched(ask,scores,g,prev):
    """Evaluation-only, known group labels never enter the actual gate."""
    require(ask.shape==scores.shape==(len(g),4) and prev.shape==g.shape
            and ask.dtype==bool and np.isfinite(scores).all(),"Invalid decisions")
    result={k:ask[:,i].astype(float) for i,k in enumerate(RULES)}
    result["observed_routine"]=result["observed"]
    extra=["layout_random","global_random","family_random",*["matched_"+k for k in RULES[1:]]]
    for k in extra:
        result[k]=np.full(len(g),np.nan)
    for changed in (True,False):
        mask=(g<4)==changed
        choice=ask[mask,0]
        origin=prev[mask]
        family=np.minimum(g[mask],2)
        n=choice.sum()
        result["global_random"][mask]=choice.mean()
        result["layout_random"][mask]=probability(choice,origin)
        result["family_random"][mask]=probability(choice,24*family+origin)
        for i,k in enumerate(RULES[1:],1):
            result["matched_"+k][mask]=upper(scores[mask,i],n)
        for k in extra:
            require(np.isclose(result[k][mask].sum(),n),"Mismatched practice frequency")
    return result


def accrued(values,choices):
    """Index potential results for actual policies and integrate the randomized controls."""
    a=np.asarray(values,dtype=float)
    require(a.ndim==3 and a.shape[1]==3 and a.shape[2] in (4,5)
            and np.isfinite(a).all(),"Expected an arm by goal by policy array")
    names=(*BASIC,"wait") if a.shape[-1]==5 else BASIC
    results={k:a[:,:,j] for j,k in enumerate(names)}
    for k,p in choices.items():
        extra=results["routine" if k=="observed_routine" else "deliberate"]
        results[k]=results["first"]+p[:,None]*(extra-results["first"])
    return results


def rate_intervals(groups,goals,initial,request,benefit,draws=ps.DRAWS,seed=ps.SEED,batch=128):
    """Recompute the primary matched rate for each resample of practice episodes.

    The random choice frequency is a property of the earlier observation, so it
    depends on arm multiplicities. The crossed check also resamples later target
    layouts and standardizes each group to the same task mixture.
    """
    require(goals.shape==(len(groups),3) and request.shape==initial.shape==groups.shape and
            np.isin(request,[0,1]).all() and benefit.shape[:2]==goals.shape and benefit.ndim==3
            and np.isfinite(benefit).all() and np.all(np.bincount(groups)==432),
            "Use the complete selective-practice design")
    idx=np.argsort(groups*24+initial,kind="stable")
    g,practice,ask=groups[idx],initial[idx],request[idx].astype(float)
    require(np.array_equal(g,np.repeat(np.arange(5),432)) and
            np.array_equal(practice,np.tile(np.repeat(np.arange(24),18),5)),"Unbalanced practice groups")
    layout=goals[idx]
    task=layout//12
    x=benefit[idx]
    h=x.mean(1)
    n=len(h)
    history={k:[] for k in ("changed","ordinary")}
    crossed={k:[] for k in history}
    for raw,weights in ps.iter_weights(groups,draws=draws,seed=seed,batch=batch):
        counts=raw[:,idx].astype(float)
        size=len(counts)
        residual=np.zeros_like(counts)
        for name,sl in (("changed",slice(0,4*432)),("ordinary",slice(4*432,n))):
            arms=counts[:,sl].reshape(size,-1,24,18)
            labels=ask[sl].reshape(1,-1,24,18)
            num=(arms*labels).sum((1,3))
            den=arms.sum((1,3))
            rate=num/np.maximum(1.,den)
            joint=arms*(labels-rate[:,None,:,None])
            residual[:,sl]=joint.reshape(size,-1)
            history[name].append((residual[:,sl]@h[sl])/len(h[sl]))
        means=np.zeros((5,size,x.shape[-1]))
        for j in range(5):
            start=j*432
            segment=slice(start,start+432)
            ids=task[segment].ravel()
            order=np.argsort(ids,kind="stable")
            require(np.array_equal(ids[order],np.repeat(np.arange(9),144)),"Unbalanced target tasks")
            lift=weights[:,layout[segment].ravel()[order]]
            arm=order//3+start
            w=counts[:,arm]*lift
            totals=w.reshape(size,9,144).sum(-1)
            valid=(totals>0).all(1)
            num=residual[:,arm]*lift
            norm=(num.reshape(size,9,144)/np.maximum(totals[:,:,None],1.)).reshape(size,-1)
            means[j]=norm@x[segment].reshape(-1,x.shape[-1])[order]/9.
            means[j,~valid]=np.nan
        crossed["changed"].append(means[:4].mean(0))
        crossed["ordinary"].append(means[4])
    out={}
    for name in history:
        a,b=map(np.concatenate,(history[name],crossed[name]))
        keep=np.isfinite(b).all(1)
        require(len(a)==len(b)==draws and keep.sum()>=draws*.99,"Insufficient supported draws")
        q,r=np.quantile(a,[.025,.975],axis=0),np.quantile(b[keep],[.025,.975],axis=0)
        out[name]=[dict(ci95=q[:,j].tolist(),crossed_ci95=r[:,j].tolist(),
                        bootstrap_mean=float(a[:,j].mean()),replicates=draws,valid=int(keep.sum()),seed=seed)
                   for j in range(x.shape[-1])]
    return out


def describe(values,choices,stats,*,loss=False,binary=False):
    results=accrued(values,choices)
    pairs=TEST+(STRONG if "wait" in results else ())
    direction=-1. if loss else 1.
    effect=np.stack([direction*(results[a]-results[b]) for a,b in pairs],-1)
    s=stats.summarize(effect)
    info={"scale":"positive is better","comparison":"first named policy relative to second",
          "recomputed_intervals":"Use rate_intervals for the primary within-layout comparison.",
          "design":s.pop("design")}
    for section,groups in ps.SECTIONS.items():
        mask=np.isin(stats.groups,groups)
        est={}
        for policy,y in results.items():
            z=y[mask]
            d=dict(mean=float(z.mean()),visits=len(z),targets=z.size)
            if policy in choices:
                rates=choices[policy][mask]
                d.update(rate=float(rates.mean()),requests=float(rates.sum()))
            if binary:
                d["expected_successes"]=float(z.sum())
                if np.isin(z,[0.,1.]).all() and not policy.startswith(("matched_","global_","family_","layout_")):
                    d["observed_successes"]=int(z.sum())
            est[policy]=d
        compare={}
        for j,(a,b) in enumerate(pairs):
            rec=s[section][j]
            require(np.isclose(rec["mean"],direction*(est[a]["mean"]-est[b]["mean"])),"Invalid estimate")
            if binary and all("observed_successes" in est[k] for k in (a,b)):
                diff=effect[mask,:,j]
                w,l=int((diff>0).sum()),int((diff<0).sum())
                require(w-l==est[a]["observed_successes"]-est[b]["observed_successes"],"Wrong pair count")
                rec.update(wins=w,losses=l,ties=diff.size-w-l)
            compare[a+"_vs_"+b]=rec
        info[section]=dict(totals=est,comparisons=compare)
    return info
