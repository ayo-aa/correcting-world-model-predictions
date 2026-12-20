"""Small conditional logistic control for pregrasp ranking.

Fit on six tasks. Choose the penalty by holding out all layouts of each task
in turn. All preprocessing uses only the training portion of the current fold.
The two outputs give hypothetical low and high surface probabilities of success.
"""
from __future__ import annotations

import numpy as np

from contact_panel import LABELS
from contact_scenes import plan
from grip_value import CHANNELS, DIRECT, TRIGGER

RIDGE = (.001, .01, .1, 1.)
# Indices in grip_value._encode before the path and discriminator channels.
FIELDS = {"initial_grip":2, "horizontal":3, "vertical":4, "closest":7,
          "end_height":10, "early_grip":12, "late_grip":13, "aligned":14,
          "peak_aligned":15}
A = len(LABELS)


def _fit_indices(rows):
    design = {(role,t,s) for role,t,s in plan() if role in ("fit","select")}
    if (len(rows)!=len(design) or [r["index"] for r in rows]!=list(range(len(rows)))
            or {(r["role"],r["task"],r["scene"]) for r in rows}!=design):
        raise ValueError("Expected the original 120 fit and 16 selection layouts in index order")
    keep = np.array([i for i,r in enumerate(rows) if r["role"]=="fit"])
    assert len(keep)==120 and all(rows[i]["role"]!="select" for i in keep)
    return keep


def _features(pack, rows=slice(None)):
    """Pool current target geometry with the fixed GripValue proximity weights."""
    def array(x):
        v = x[rows]
        if hasattr(v,"detach"):
            v = v.detach().cpu().numpy()
        return np.asarray(v)
    raw,valid,active = map(array,pack)
    if (raw.ndim!=5 or raw.shape[1:3]!=(A,2) or raw.shape[-1]!=CHANNELS
            or active.shape!=valid.shape or valid.shape!=raw.shape[:2]+raw.shape[3:4]):
        raise ValueError("Expected a direct feature pack")
    valid,active = valid.astype(bool),active.astype(bool)
    if (np.any(active & ~valid) or not active.any(-1).all() or not np.isfinite(raw).all()
            or np.any(raw[...,TRIGGER+DIRECT:]!=0)
            or not np.array_equal(raw[:,:,0],raw[:,:,1])):
        raise ValueError("Only direct pre-action inputs may enter the logistic control")
    z = raw[:,:,0].astype(np.float64)
    weight = np.exp(-.5*z[...,0]**2)*active
    weight /= weight.sum(-1,keepdims=True)
    return (weight[...,None]*z[...,list(FIELDS.values())]).sum(-2)


def _design(x, mean, scale):
    # Signed surface indicators create shared coefficients and shrunk deviations.
    z = (x-mean)/scale
    z = np.concatenate((np.ones((*z.shape[:-1],1)),z),axis=-1)
    z = np.repeat(z[:,:,None],2,axis=2)
    return np.concatenate((z,z*np.array([-1.,1.])[None,None,:,None]),axis=-1)


def _prob(logits):
    return np.exp(-np.logaddexp(0.,-logits))


def _solve(x, y, penalty):
    """Minimize mean binary log loss plus half the ridge times squared slopes."""
    mean,sd = x.mean((0,1)),x.std((0,1))
    scale = np.where(sd>1.e-6,sd,1.)
    design = _design(x,mean,scale)
    X = design.reshape(-1,design.shape[-1])
    target = y.ravel()
    n = len(target)
    beta = np.zeros(X.shape[1])
    reg = np.full_like(beta,penalty)
    reg[0] = 0.  # Penalize the surface effect and interactions, leave one intercept free.
    if target.min()==target.max():
        beta[0] = np.log((target.sum()+.5)/(n-target.sum()+.5))
        return mean,scale,beta

    def loss(v):
        logits = X@v
        return np.mean(np.logaddexp(0.,logits)-target*logits)+.5*reg@v**2

    for _ in range(50):
        p = _prob(X@beta)
        grad = X.T@(p-target)/n + reg*beta
        if np.max(abs(grad))<1.e-8:
            return mean,scale,beta
        curvature = X.T@(X*(p*(1-p))[:,None])/n + np.diag(reg)
        step = np.linalg.solve(curvature,grad)
        before = loss(beta)
        for j in range(24):
            update = step*(.5**j)
            if loss(beta-update) <= before-1.e-4*(grad@update):
                beta -= update
                break
        else:
            raise ArithmeticError("Ridge line search failed")
    raise ArithmeticError("Ridge logistic regression did not converge")


def _apply(model,x):
    mean,scale,beta = model
    return _prob(_design(x,mean,scale)@beta)


def _counts(y,p,baseline,geometry):
    """Count paired low/high successes. The shared choice sees equal prior odds."""
    n = len(y)
    idx = np.arange(n)
    fixed = np.broadcast_to(np.asarray(baseline),(n,))
    common = y[idx,p.mean(2).argmax(1)]
    aligned = y[idx,geometry.argmax(1)]
    constant = y[idx,fixed]
    informed = np.take_along_axis(y,p.argmax(1)[:,None,:],axis=1)[:,0]
    joint = y.sum(2).max(1)
    separate = y.max(1).sum(1)
    def paired(other):
        return dict(wins=int((common>other).sum()),losses=int((common<other).sum()))
    return dict(layouts=n,cases=2*n,constant=int(constant.sum()),geometry=int(aligned.sum()),
                shared=int(common.sum()),known=int(informed.sum()),
                shared_vs_constant=paired(constant),shared_vs_geometry=paired(aligned),
                mixed=int((y.max(1)!=y.min(1)).sum()),
                oracle_shared=int(joint.sum()),oracle_known=int(separate.sum()),
                friction_opportunity=int((separate-joint).sum()),
                brier=float(np.mean((p-y)**2)))


def predict(fit_pack, y, rows, target_pack):
    """Return [target layout, command, surface] probabilities and fit diagnostics.

    The validation rows remain excluded from scaling, regularization selection,
    coefficient estimation and diagnostics. Every training task has 20 layouts.
    """
    keep = _fit_indices(rows)
    if y.shape!=(len(rows),A,2) or any(len(x)!=len(rows) for x in fit_pack):
        raise ValueError("Input and outcome row counts must match the design")
    x = _features(fit_pack,keep)
    labels = np.asarray(y[keep],dtype=float)
    if not np.isin(labels,[0.,1.]).all():
        raise ValueError("Expected binary labels on fit layouts")
    tasks = np.array([rows[i]["task"] for i in keep])
    by_task = np.unique(tasks)
    assert len(by_task)==6 and all((tasks==name).sum()==20 for name in by_task)
    # Geometry matches the direct rule in grip_value.rule_score.
    geometry = x[...,list(FIELDS).index("aligned")]
    grid = []
    constants = np.empty(len(x),dtype=int)
    for ridge in RIDGE:
        oof = np.empty_like(labels)
        folds = {}
        for name in by_task:
            held = tasks==name
            train = ~held
            constants[held] = labels[train].sum((0,2)).argmax()
            p = _apply(_solve(x[train],labels[train],ridge),x[held])
            oof[held] = p
            prob = np.where(labels[held]>0,p,1.-p)
            folds[str(name)] = float(-np.log(prob.clip(1.e-15,1.)).mean())
        grid.append(dict(ridge=ridge,log_loss=float(np.mean(list(folds.values()))),
                         by_task=folds,counts=_counts(labels,oof,constants,geometry)))
    chosen = min(range(len(grid)),key=lambda j:(grid[j]["log_loss"],-RIDGE[j]))
    model = _solve(x,labels,RIDGE[chosen])
    counts = labels.sum((0,2)).astype(int)
    best = int(counts.argmax())
    diagnostic = dict(ridge=RIDGE[chosen],criterion="mean held-task log loss",grid=grid,
                      features=list(FIELDS),parameters=len(model[2]),actions=list(LABELS),
                      fit_scenes=[int(rows[i]["scene"]) for i in keep],
                      constant_hits=counts.tolist(),constant_action=LABELS[best],
                      geometry_rule="target-weighted mean closure near the object",
                      in_sample=_counts(labels,_apply(model,x),best,geometry),
                      held_task=grid[chosen]["counts"],
                      fold_constant={str(t):LABELS[constants[tasks==t][0]] for t in by_task},
                      mean=model[0].tolist(),scale=model[1].tolist(),coefficients=model[2].tolist())
    return _apply(model,_features(target_pack)),diagnostic
