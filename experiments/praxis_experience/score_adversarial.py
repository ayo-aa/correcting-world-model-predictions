"""Audit matched adversarial fits and score conditional motion on existing panels.

The interval resamples paired layouts within each fixed task. Seeds, commands,
surfaces, overlapping observations and model variants travel with each layout.
All distances are computed before averaging. Negative error changes favor GAN.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from adversarial_contact import MotionDiscriminator
from collect_response import sha
from contact_model import SurfaceMotion, combined, target
from contact_panel import LABELS, TASKS
from contact_probe import models
from contact_results import batch, read, tensors
from contact_scenes import plan
import fit_adversarial as fit
from fit_contact import TRAIN_SEEDS, partitions, sample


def check(condition, message):
    if not condition:
        raise ValueError(message)


def manifest(folder):
    return json.loads((folder/"complete.json").read_text())


def settings(folder):
    info = manifest(folder)
    check(sha(folder/"settings.json") == info["settings"], "Settings digest mismatch")
    setup = json.loads((folder/"settings.json").read_text())
    check(setup["programs"] == fit.version(), "Fit program version mismatch")
    expected = dict(selection="path_mm", validation_actions=6, contrast_weight=0.,
                    jitter_mm=fit.JITTER_MM, warmup=fit.WARMUP,
                    full_weight_at=fit.FULL_WEIGHT_AT, max_weight=fit.MAX_WEIGHT)
    check(all(setup[k] == v for k,v in expected.items()), "Unexpected training design")
    return setup, info["fits"]


def checked_report(folder, variant, seed):
    setup, fits = settings(folder)
    check(variant in fit.VARIANTS, "Unknown arm")
    records = [f for f in fits if (f["variant"],f["seed"]) == (variant,seed)]
    check(len(records) == 1, "Missing or duplicate checkpoint")
    root = folder/f"{variant}-{seed}"
    report = manifest(root)
    check({k:v for k,v in report.items() if k != "validation"} == records[0],
          "Fit report disagrees with root")
    rows = report["validation"]
    steps = list(range(0,report["steps"],setup["interval"])) + [report["steps"]]
    check([r["step"] for r in rows] == steps, "Incomplete validation schedule")
    for row in rows:
        check(row["score"] == row["path_mm"] and np.isfinite(row["score"]),
              "Expected finite path selection")
        check(row["adversarial_weight"] == fit.weight(variant,row["step"]),
              "Incorrect feedback schedule")
    best = min(rows, key=lambda x:x["score"])
    check((best["step"],best["score"]) == (report["best_step"],report["best_score"]),
          "Checkpoint is not the first validation minimum")
    for label in ("best","last"):
        check(sha(root/f"{label}.pt") == report[label+"_sha"], f"{label} checkpoint digest mismatch")
    return root, report


def _load(folder, variant, seed, device, label):
    root, report = checked_report(Path(folder),variant,seed)
    state = torch.load(root/f"{label}.pt",map_location="cpu",weights_only=True)
    step = report["best_step" if label=="best" else "steps"]
    check((state["variant"],state["seed"],state["step"]) == (variant,seed,step),
          "Checkpoint identity mismatch")
    with torch.random.fork_rng(devices=[]):
        g,d = SurfaceMotion(),MotionDiscriminator()
    for net, key, count in ((g,"weights","parameters"), (d,"discriminator","discriminator_parameters")):
        net.load_state_dict(state[key],strict=True)
        check(sum(p.numel() for p in net.parameters()) == report[count], "Wrong model size")
        check(all(torch.isfinite(v).all() for v in net.state_dict().values()), "Nonfinite checkpoint")
        net.requires_grad_(False).eval().to(device)
    return g,d


def load_pair(folder, variant, seed, device="cpu"):
    """Load the validation-selected generator and discriminator without changing RNG."""
    return _load(folder,variant,seed,device,"best")


def audit(runs, folder, baseline=None, *, full=True):
    """Replay training indices and check selection, data provenance and arm matching."""
    setup, fits = settings(folder)
    names = ["contact-training-v1","contact-fit-v1"]
    panels = [runs/name for name in names]
    check(list(setup["panels"]) == names, "Unexpected input order")
    for path in panels:
        check(sha(path/"complete.json") == setup["panels"][path.name], "Training panel mismatch")
        info = manifest(path)
        if path == panels[1]:
            source = runs/"contact-scenes-v1"
            check(info["paths"] == sha(source/"complete.json") and info["roles"] == ["fit","select"],
                  "Wrong episode collection")
        else:
            source = runs/"experience-loop-v2"
            if not source.exists():
                source = runs.parent/"experience-loop-v2"
        for row in info["rows"]:
            with np.load(path/row["file"],allow_pickle=False) as z:
                check(str(z["source"]) == sha(source/row["file"]), "Training source digest mismatch")
    train, val = partitions(panels)  # Verifies branch digests and source disjointness.
    for data,key in ((train,"training"),(val,"validation")):
        details = dict(ticks=len(data["tick"]),scenes=np.unique(data["scene"]).tolist(),
                       tasks=np.unique(data["task"]).tolist())
        check(details == setup[key], "Partition mismatch")
    seeds = sorted({r["seed"] for r in fits})
    check(seeds and len(fits) == 2*len(seeds), "Expected two fits per seed")
    if full:
        check(seeds == list(TRAIN_SEEDS) and setup["interval"] == 100 and
              all((f["batch"],f["steps"]) == (96,1800) for f in fits), "Incomplete experiment")
    nets, diagnostics = {}, {}
    valid = tensors(val,"cpu")
    for seed in seeds:
        pair = [checked_report(folder,name,seed)[1] for name in fit.VARIANTS]
        a,b = pair
        check(all(a[k]==b[k] for k in ("batch","steps","draws","initial")), "Unmatched training")
        draws = sample(train,seed,a["steps"],a["batch"],"cpu")
        digest = hashlib.sha256(b"".join(x.numpy().tobytes() for x in draws)).hexdigest()
        check(a["draws"] == digest, "Sample replay mismatch")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            initial = fit.initial_digest(SurfaceMotion(),MotionDiscriminator())
        # Accelerator kernels can differ by a few ulps. Record warm-up drift.
        drift = max(abs(r["path_mm"]-s["path_mm"]) for r,s in zip(
            a["validation"],b["validation"],strict=True) if r["step"]<=fit.WARMUP)
        check(a["initial"] == initial, "Initialization replay mismatch")
        diagnostics[seed] = dict(initial=initial,draws=digest,warmup_max_path_mm=drift)
        for report in pair:
            name = report["variant"]
            g,d = load_pair(folder,name,seed)
            replay = fit.validate(g,d,valid)
            check(abs(replay["path_mm"]-report["best_score"]) < .001, "Validation replay mismatch")
            diagnostics[seed][name] = dict(step=report["best_step"],path_mm=report["best_score"],
                                           replay_mm=replay["path_mm"],disc_accuracy=replay["disc_accuracy"])
            nets[name,seed] = g.eval()
            nets[name+"_last",seed] = _load(folder,name,seed,"cpu","last")[0]
    if baseline is not None:
        prior = json.loads((baseline/"settings.json").read_text())
        check(all(prior[k]==setup[k] for k in ("panels","training","validation")),
              "Baseline uses different panels")
        old = models(baseline,seeds)
        for r in manifest(baseline)["fits"]:
            name,seed = r["variant"],r["seed"]
            check(r["draws"] == diagnostics[seed]["draws"], "Baseline sample mismatch")
            if name in ("path","contrast"):
                nets["old_"+name,seed] = old[name,seed].requires_grad_(False)
            if name == "path":
                weights = torch.load(baseline/f"path-{seed}"/"last.pt",weights_only=True,
                                     map_location="cpu")["weights"]
                diff = max((weights[k]-v).abs().max().item()
                           for k,v in nets["supervised_last",seed].state_dict().items())
                diagnostics[seed]["old_path_last_max_weight_difference"] = diff
    return nets, seeds, diagnostics


def panel(runs, role):
    """Verify the 54 test and 18 replication layouts against their original episodes."""
    check(role in ("test","confirm"),"Unknown panel")
    path = runs/f"contact-{role}-v1"
    info = manifest(path)
    check(not info["training"],"Expected held tasks")
    if role == "test":
        source = runs/"contact-scenes-v1"
        design = {(t,n) for r,t,n in plan() if r=="test"}
        check(info["roles"] == ["test"] and info["paths"] == sha(source/"complete.json"),
              "Test lineage mismatch")
        for key,file in (("specification","CONTACT_TRANSFER.md"),("collector","contact_branches.py")):
            check(info[key] == sha(Path(__file__).with_name(file)), "Test collector mismatch")
    else:
        source = runs/"placement-repeat-v1"
        design = {(t,n+j) for j,t in enumerate(TASKS) for n in (23100,23200)}
    records = read(path)
    check(len(records)==len(design) and {(str(a["task"]),int(a["scene"])) for a in records}==design,
          "Layout panel mismatch")
    for r,z in zip(info["rows"],records,strict=True):
        original = source/r["file"]
        check(sha(original) == str(z["source"]), "Wrong source episode")
        with np.load(original,allow_pickle=False) as src:
            meta = json.loads(str(src["metadata"]))
            check((meta["task"],meta["scene"],meta["world"],meta["method"]) ==
                  (str(z["task"]),int(z["scene"]),0,"native"), "Source identity mismatch")
            u = src["physical"]
            np.testing.assert_array_equal(u,src["original"])
            np.testing.assert_array_equal(z["tick"],np.arange(21,len(u)-11,12))
            starts = z["tick"][:,None]
            np.testing.assert_array_equal(z["past"],u[starts+np.arange(-6,0)].astype(np.float32))
            np.testing.assert_array_equal(z["requested"][:,0],u[starts+np.arange(12)].astype(np.float32))
    return batch(records)


COLUMNS = ("path_mm","low_mm","high_mm","contrast_mm","signal_mm","predicted_mm",
           "path_mse","contrast_mse","zero_contrast_mse","bias_z_mm")
MENUS = {"original":slice(0,2),"additional":slice(2,6),"all":slice(0,6)}


def errors(prediction, truth, mask):
    """Distances for one command, retaining both surfaces until after subtraction."""
    check(prediction.shape == truth.shape and truth.shape[1]==2,"Expected low and high paths")
    def average(z):
        return (z*mask[:,None,:]).sum((1,2))/(z.shape[1]*mask.sum(1))
    p,y = prediction.double()*50.,truth.double()*50.
    err = p-y
    observed = y[:,1]-y[:,0]
    forecast = p[:,1]-p[:,0]
    contrast = forecast-observed
    low,high = (average(e.norm(dim=-1)) for e in err.unbind(1))
    return torch.stack(((low+high)/2,low,high,average(contrast.norm(dim=-1)),
                        average(observed.norm(dim=-1)),average(forecast.norm(dim=-1)),
                        average(err.square().sum(-1).mean(1)),average(contrast.square().sum(-1)),
                        average(observed.square().sum(-1)),average(contrast[...,2])),-1)


@torch.inference_mode()
def score(a,nets,seeds):
    """Return [seed, decision, command, metric] arrays. Score each model separately."""
    data = tensors(a,"cpu")
    out = {k:[] for k in nets}
    n = len(LABELS)
    for rows in torch.arange(len(a["scene"])).split(32):
        idx, action = rows.repeat_interleave(n),torch.arange(n).repeat(len(rows))
        x,_,truth,_ = target(data,idx,action)
        for key,g in nets.items():
            vals = errors(combined(g(x)),truth,x[4])
            out[key].append(vals.reshape(len(rows),n,-1).numpy())
    result = {name:np.stack([np.concatenate(out[name,s]) for s in seeds])
              for name in sorted({k[0] for k in nets})}
    check(all(np.isfinite(x).all() for x in result.values()), "Nonfinite forecasts")
    return result


def blocks(a):
    """Return ordered layout keys and the corresponding decision indices."""
    task,scene = a["task"],a["scene"]
    keys = sorted(set(zip(task.tolist(),scene.tolist(),strict=True)))
    return keys,[np.flatnonzero((task==t)&(scene==s)) for t,s in keys]


def layout_weights(keys, repeats=20000, seed=91371):
    """Resample whole layouts within task, conditional on the observed tasks."""
    rng = np.random.default_rng(seed)
    tasks = np.array([t for t,_ in keys])
    names = np.unique(tasks)
    weights = np.zeros((repeats,len(tasks)))
    for t in names:
        which = np.flatnonzero(tasks==t)
        n = len(which)
        weights[:,which] = rng.multinomial(n,np.full(n,1/n),size=repeats)/(n*len(names))
    return weights


def describe(values,keys,seeds,weights=None):
    """Summarize [seed, layout, column] levels or paired differences."""
    tasks = np.array([t for t,_ in keys])
    names = np.unique(tasks)
    by_task = np.stack([values[:,tasks==t].mean(1) for t in names],1)
    mean_layout = values.mean(0)
    result = {}
    if weights is not None:
        ci = np.quantile(weights@mean_layout,[.025,.975],axis=0)
    for j,col in enumerate(COLUMNS):
        per_task = by_task[:,:,j].mean(0)
        entry = dict(mean=float(per_task.mean()),by_seed=dict(zip(map(str,seeds),
                     by_task[:,:,j].mean(1).tolist(),strict=True)),
                     by_task=dict(zip(names.tolist(),per_task.tolist(),strict=True)))
        if weights is not None:
            entry.update(interval=ci[:,j].tolist(),lower_layouts=int((mean_layout[:,j]<0).sum()),
                         higher_layouts=int((mean_layout[:,j]>0).sum()),
                         lower_tasks=int((per_task<0).sum()),higher_tasks=int((per_task>0).sum()),
                         lower_seeds=int((by_task[:,:,j].mean(1)<0).sum()))
        result[col] = entry
    return result


def summarize(a,raw,seeds,repeats=20000):
    keys,indices = blocks(a)
    weights = layout_weights(keys,repeats)
    result = dict(windows=len(a["scene"]),layouts=len(keys),layout_order=keys,
                  decisions_per_layout=[len(i) for i in indices],menus={})
    for name,sl in MENUS.items():
        values = {v:np.stack([x[:,i,sl,:].mean((1,2)) for i in indices],1)
                  for v,x in raw.items()}
        levels = {v:describe(x,keys,seeds) for v,x in values.items()}
        pairs = [("adversarial","supervised"),("adversarial_last","supervised_last")]
        if "old_path" in values:
            pairs += [("adversarial","old_path"),("adversarial","old_contrast"),
                      ("supervised","old_path")]
        differences = {f"{x}_minus_{y}":describe(values[x]-values[y],keys,seeds,weights)
                       for x,y in pairs}
        result["menus"][name] = dict(actions=LABELS[sl],levels=levels,paired=differences)
    return result


def run(runs,folder,dest=None,baseline=None):
    if not __debug__:
        raise RuntimeError("Panel integrity checks require Python assertions")
    torch.set_num_threads(2)
    nets,seeds,audits = audit(runs,folder,baseline)
    sources = [folder,runs/"contact-scenes-v1",runs/"contact-test-v1",runs/"contact-confirm-v1"]
    if baseline is not None:
        sources.append(baseline)
    setup = settings(folder)[0]
    results = dict(inputs={p.name:sha(p/"complete.json") for p in sources},
                   programs={**fit.version(),**{n:sha(Path(__file__).with_name(n)) for n in
                             ("score_adversarial.py","contact_probe.py","contact_scenes.py")}},
                   panels=setup["panels"],seeds=seeds,audit=audits,columns=COLUMNS,
                   interval="Paired percentile 95%, 20000 layout resamples within each fixed task, seed 91371",
                   selection="Best path_mm over six validation commands. Last compares equal update counts.",
                   baseline="Old path and contrast select on contrast_mm over two commands.",
                   interpretation="Errors use both true surface identities. No probe or goal enters the score.")
    used = set(setup["training"]["scenes"]+setup["validation"]["scenes"])
    arrays = {}
    for name in ("test","confirm"):
        data = panel(runs,name)
        check(used.isdisjoint(data["scene"]),"Repeated scene across partitions")
        used.update(data["scene"])
        raw = score(data,nets,seeds)
        results[name] = summarize(data,raw,seeds)
        for key in ("task","scene","tick"):
            arrays[name+"_"+key] = data[key]
        arrays.update({name+"_"+key:v for key,v in raw.items()})
        for menu,block in results[name]["menus"].items():
            diff = block["paired"]["adversarial_minus_supervised"]
            for metric in ("path_mm","contrast_mm"):
                x = diff[metric]
                print(name,menu,metric,x["mean"],x["interval"],x["by_seed"],flush=True)
    if dest is not None:
        dest.mkdir(exist_ok=False)
        np.savez_compressed(dest/"errors.npz",**arrays)
        results["arrays"] = sha(dest/"errors.npz")
        (dest/"summary.json").write_text(json.dumps(results,allow_nan=False,indent=2)+"\n")
    return results


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("runs","folder","dest"):
        p.add_argument(arg,type=Path)
    p.add_argument("--baseline",type=Path)
    run(**vars(p.parse_args()))
