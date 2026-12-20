"""Marginalize one predictive noise scale shared across seven joints and a prefix.

Each old hypothesis uses a fixed stored point estimate. The unfamiliar
hypothesis integrates the physical mixture over offsets and damping. Every
hypothesis uses the same prior over noise scales. The executable reproduces
an exploratory comparison on the opened two-sample recognition experiment.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp

import joint_prefix as prefix

SCALES = tuple(t/1000 for t in (1., 1.5, 2., 2.5, 3., 4., 6., 8., 12., 18.))
SENSOR = .001
HERE = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _array(value, name):
    a = np.asarray(value)
    require(a.dtype.kind in "fiu", f"Expected real numeric {name}.")
    a = a.astype(np.float64, copy=False)
    require(np.isfinite(a).all(), f"Expected finite {name}.")
    return a


def _simplex(value, n, length, name):
    p = _array(value, name)
    require(p.shape in ((length,), (n,length)) and np.all(p >= 0.)
            and np.allclose(p.sum(-1), 1., rtol=0., atol=1e-7),
            f"Supply {name} as one probability vector of length {length} or one per row.")
    return np.broadcast_to(p/p.sum(-1, keepdims=True), (n,length))


def _log(p):
    return np.log(p, out=np.full_like(p, -np.inf), where=p > 0.)


def posterior(log_memory, log_new, *, recurrence=.5, prior=None):
    """Reweight the evidence without recomputing trajectories.

    A scalar or length-N recurrence divides mass equally among the B entries.
    An explicit probability vector of length B+1 or shape [N,B+1] replaces
    that prior. Its last component denotes an unfamiliar setting. Zero weights
    exclude hypotheses. An empty bank assigns all probability to unfamiliar.
    """
    old = _array(log_memory, "memory evidence")
    new = _array(log_new, "novel evidence")
    require(old.ndim == 2 and len(old) and new.shape == (len(old),), "Incompatible log evidence.")
    n,b = old.shape
    if prior is None:
        r = _array(recurrence, "recurrence")
        require(r.shape in ((),(n,)) and np.all((r >= 0.) & (r <= 1.)),
                "Recurrence must be a probability or one probability per row.")
        if not b:
            return np.ones((n,1))
        r = np.broadcast_to(r, (n,))
        p = np.column_stack((np.broadcast_to((r/b)[:,None], (n,b)), 1.-r))
    else:
        p = _simplex(prior,n,b+1,"prior")
    logits = np.column_stack((old,new)) + _log(p)
    logits -= np.max(logits,axis=1,keepdims=True)
    return np.exp(logits - logsumexp(logits,axis=1,keepdims=True))


def combine(probability, memories, local):
    """Mix a local estimate with fixed stored estimates, preserving row alignment."""
    mem = _array(memories, "memories")
    loc = _array(local, "local estimates")
    require(mem.ndim == 4 and mem.shape[2:] == (2,7) and len(mem) and loc.shape == (len(mem),2,7),
            "Expected memories [N,B,2,7] and local estimates [N,2,7].")
    p = _simplex(probability,len(mem),mem.shape[1]+1,"posterior")
    return p[:,-1,None,None]*loc + np.einsum("bi,bijk->bjk",p[:,:-1],mem)


def recall(command, observed, memories, *, recurrence=.5, prior=None, scales=SCALES,
           scale_prior=None, nodes=161):
    """Score [N,B,2,7] stored estimates using [N,K,7] commands and observations.

    The exact initial angle occupies row 0. Supply 1 to 12 completed transitions.
    Noise scales are standard deviations in radians. scale_prior is a vector
    over scales or a matrix with one such vector per query. Each scale applies
    jointly to the entire prefix. The sensor local fit uses 0.001 rad. The
    coherent local fit averages the conditional means under the unfamiliar
    hypothesis, using its posterior over scales. Both use the same recognition.
    """
    q = _array(command, "commands")
    y = _array(observed, "measurements")
    mem = _array(memories, "memories")
    n = q.shape[0] if q.ndim else 0
    require(n and q.ndim == 3 and q.shape == y.shape and q.shape[2] == 7 and 2 <= q.shape[1] <= 13,
            "Expected matched nonempty prefixes [N,K,7], 2 <= K <= 13.")
    require(mem.ndim == 4 and mem.shape == (n,mem.shape[1],2,7) and np.all(mem[:,:,1] > -1.),
            "Supply [N,B,2,7] estimates with positive physical damping.")
    require(isinstance(nodes,(int,np.integer)) and nodes >= 16, "Use at least 16 quadrature nodes.")
    grid = _array(scales, "scales")
    require(grid.ndim == 1 and len(grid) and (grid > 0).all(), "Expected positive scales in radians.")
    prior_scale = (np.full((n,len(grid)), 1./len(grid)) if scale_prior is None else
                   _simplex(scale_prior,n,len(grid),"scale_prior"))
    log_scale = _log(prior_scale)
    # The paired-bank design gives two identical copies of each query.
    # Deduplicate only the local evidence. Memory candidates remain per row.
    _, ids, back = np.unique(np.concatenate((q,y),axis=1).reshape(n,-1), axis=0,
                             return_index=True, return_inverse=True)
    back = back.reshape(-1)
    uq,uy = q[ids],y[ids]
    local_sensor = None
    new = np.empty((n,len(grid)))
    means = np.empty((n,len(grid),2,7))
    log_old = np.full(mem.shape[:2], -np.inf)
    dimensions = 7*(q.shape[1]-1)
    # A fixed stored hypothesis predicts one trajectory at every noise scale.
    # Obtain its quadratic term once, then restore the normalizer at each scale.
    if mem.shape[1]:
        likelihood = prefix.candidate_log_likelihood(q,y,mem,noise=SENSOR)
        half = np.maximum(-dimensions*np.log(SENSOR*np.sqrt(2*np.pi))-likelihood,0.)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for j,sigma in enumerate(grid):
            estimate, evidence = prefix.infer(uq,uy,noise=float(sigma),nodes=nodes,return_log=True)
            means[:,j] = estimate[back]
            new[:,j] = evidence[back]+log_scale[:,j]
            if sigma == SENSOR:
                local_sensor = estimate[back]
            if mem.shape[1]:
                old = -dimensions*np.log(sigma*np.sqrt(2*np.pi))-half*(SENSOR/sigma)**2
                log_old = np.logaddexp(log_old, old+log_scale[:,j,None])
        if local_sensor is None:
            local_sensor = prefix.infer(uq,uy,noise=SENSOR,nodes=nodes)[back]
        log_new = logsumexp(new,axis=1)
        scale_probability = np.exp(new - log_new[:,None])
        coherent = np.einsum("ns,nsij->nij",scale_probability,means)
        p = posterior(log_old,log_new,recurrence=recurrence,prior=prior)
        return dict(log_memory=log_old,log_new=log_new,probability=p,
                    scale_probability=scale_probability,
                    local_sensor=local_sensor,local_coherent=coherent,
                    recall_sensor=combine(p,mem,local_sensor),
                    recall_coherent=combine(p,mem,coherent))


def _diagnose(base, role, config, archive):
    """Use labels and noiseless future angles only for scoring frozen estimates."""
    import joint_identify as motor
    import joint_recall as original
    from joint_recall_prior import interval
    _, memories, queries, sources, targets = original.inputs(base,role)
    q, y = original.prefix_pair(queries,2)
    proposed = recall(q,y,memories)
    original_est, local, _, old = original.recall(q,y,memories,config)
    np.testing.assert_allclose(proposed["local_sensor"],local,atol=1e-12,rtol=0.)
    if role == "test":
        with np.load(archive/"predictions.npz",allow_pickle=False) as saved:
            for name,value in (("recall",original_est), ("local",local), ("probability",old),
                               ("targets",targets), ("sources",sources)):
                np.testing.assert_allclose(saved[name],value,atol=3e-13,rtol=0.)
    command = queries[0].repeat(2,axis=0)
    truth = queries[2].repeat(2,axis=0)
    returning,slot = original.labels(len(memories))
    blocks = np.arange(len(memories))//96
    require(len(memories) == (2592 if role == "test" else 768), "Unexpected number of queries.")
    expected = np.where(returning,slot,8)
    def recognition(p):
        mass = 1.-p[:,-1]
        hit = mass > .5
        return dict(nll=float(-np.log(p[np.arange(len(p)),expected]).mean()),
                    brier=float(np.mean((mass-returning)**2)),
                    correct=int((hit & returning & (p[:,:8].argmax(1)==slot)).sum()),
                    false_accepts=int((hit & ~returning).sum()),
                    extreme_false_accepts=int(((mass > .999) & ~returning).sum()))
    def error(theta):
        pred = motor.predict(command,truth[:,0],theta)
        return 1000*np.abs(pred[:,2:]-truth[:,3:]).mean((1,2))

    losses = dict(original=error(original_est))
    for key in ("recall_sensor","recall_coherent","local_sensor","local_coherent"):
        losses[key] = error(proposed[key])
    # Post-hoc controls from the exploratory inspection. No model selection.
    matched = recall(q,y,memories,scales=(.002,))
    losses["equal_2mrad"] = error(matched["recall_sensor"])
    density = prefix.candidate_log_likelihood(q,y,memories,noise=.003).max(1)
    rms = .003*np.sqrt(np.maximum(0., -2.*(density/14+np.log(.003*np.sqrt(2*np.pi)))))
    losses["fallback_6mrad"] = np.where(rms <= .006, losses["original"],losses["local_sensor"])
    stats = {}
    for name,mask in (("return",returning),("novel",~returning)):
        means = {k:float(v[mask].mean()) for k,v in losses.items()}
        comparisons = {}
        for convention in ("sensor","coherent"):
            recall_loss = losses["recall_"+convention]
            for reference in ("local_"+convention,"original"):
                comparisons[reference+"_minus_recall_"+convention] = interval(losses[reference]-recall_loss,
                                                                               mask,blocks)
        stats[name] = dict(n=int(mask.sum()),means_mrad=means,comparisons_mrad=comparisons)
    harm = losses["original"]-losses["local_sensor"]
    extreme = (~returning) & (old[:,-1] < .001)
    report = dict(pairs=int(blocks[-1])+1,original=recognition(old),
                  shared=recognition(proposed["probability"]),forecasts=stats,
                  original_extreme_novel_net_harm_share=(float(harm[extreme].sum()/harm[~returning].sum())
                                                         if harm[~returning].sum() else None),
                  original_extreme_novel_median_rms_mrad=float(np.median(rms[extreme])*1000)
                  if extreme.any() else None)
    report["recurrence_sensitivity"] = {}
    for value in (.5,.1,.01):
        p = posterior(proposed["log_memory"],proposed["log_new"],recurrence=value)
        gain = losses["local_sensor"] - error(combine(p,memories,proposed["local_sensor"]))
        a,b = float(gain[returning].mean()),float(gain[~returning].mean())
        report["recurrence_sensitivity"][str(value)] = dict(return_gain_mrad=a, novel_gain_mrad=b,
                                                             weighted_gain_mrad=value*a+(1-value)*b)
    return report,dict(**proposed,sources=sources,targets=targets)


def run(base, output):
    """Reproduce the exploratory two-tick diagnostics without altering the original study."""
    import scipy
    import torch
    import joint_recall as original
    import joint_recall_prior as prior
    from joint_model import sha
    require(not output.exists(),"Choose a new output folder.")
    torch.set_num_threads(1)
    calibration = base/"recall-cal-v1.json"
    archive = base/"recall-assigned-v1"
    source = archive/"complete.json"
    require(sha(calibration)==prior.CALIBRATION and sha(source)==prior.MAIN,"Changed original analysis.")
    cfg = json.loads(calibration.read_text())
    baseline = json.loads(source.read_text())
    require(cfg["files"]=={k:sha(HERE/k) for k in original.VERSIONS}
            and cfg["source"]==baseline["models"]==original.LOCK and cfg["files"]==baseline["programs"]
            and baseline["calibration"]==prior.CALIBRATION
            and baseline["predictions"]==sha(archive/"predictions.npz"), "Original inputs or code changed.")
    files = {role:sha(base/f"runs/joint-stream-{role}-v1/complete.json") for role in ("select","test")}
    require(files["select"] == cfg["validation"] and files["test"] == baseline["measurements"],
            "Original measured trajectories changed.")
    programs = {k:sha(HERE/k) for k in (*original.VERSIONS,"joint_recall_prior.py","joint_scales.py")}
    report = dict(format="joint-shared-scales-v1",status="Exploratory analysis after opening the 27 bank pairs.",
                  calibration=prior.CALIBRATION, original=prior.MAIN, measurements=files, programs=programs,
                  models=sha(base/"fit-joint-cpu/complete.json"), source=original.LOCK,
                  versions=dict(python=sys.version.split()[0],torch=str(torch.__version__),
                                scipy=scipy.__version__,numpy=np.__version__),
                  prefix=2,scales_rad=SCALES,scale_prior="uniform",recurrence=.5,quadrature_nodes=161,
                  sensor_noise_rad=SENSOR,bootstrap=dict(seed=prior.SEED,replicates=20000,unit="paired banks"),
                  notes=["The scale prior applies jointly to all fourteen measured angles.",
                         "Local sensor uses the original measurement scale. Local coherent averages means conditional on the new-arm hypothesis.",
                         "Both controllers share the same recognition probabilities.",
                         "Forecast error averages absolute joint deviations over unseen ticks three through twelve.",
                         "Recurrence sensitivity reweights the existing observations. It does not simulate a new exposure stream.",
                         "Intervals are descriptive and condition on the observed layout set."],
                  results={})
    for role in ("select","test"):
        result,arrays = _diagnose(base,role,cfg["config"]["2"],archive)
        report["results"][role] = result
        if role=="select":
            np.testing.assert_allclose(result["original"]["nll"],cfg["config"]["2"]["loss"],rtol=0.,atol=1e-10)
        else:
            for name in ("return","novel"):
                means = result["forecasts"][name]["means_mrad"]
                old = baseline["results"]["2"][name]["means"]
                np.testing.assert_allclose([means["original"],means["local_sensor"]],
                                           [old["recall"],old["local"]],rtol=0.,atol=1e-10)
    require(sha(calibration)==prior.CALIBRATION and sha(source)==prior.MAIN
            and all(sha(HERE/k)==v for k,v in programs.items()), "Analysis inputs changed during reproduction.")
    output.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(output/"predictions.npz",**arrays)
    report["predictions"] = sha(output/"predictions.npz")
    (output/"complete.json").write_text(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+"\n")
    print(sha(output/"complete.json"),report["results"]["test"]["shared"])
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base",type=Path)
    cli.add_argument("output",type=Path)
    run(**vars(cli.parse_args()))
