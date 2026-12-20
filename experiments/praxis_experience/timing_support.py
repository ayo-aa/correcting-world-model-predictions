"""Replay an offline bank of candidate calibration movements at five arm delays.

The gate uses the ordinary measured prefix and current proposal only. Earlier
windows are available because this is selection from saved requests. Each trial
restarts from the original state with one changed delay and ordinary friction.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np

from collect_response import (SETTINGS_SHA, execute, names_for, reset_branch, sensors,
                              sha, snapshot)
from contact_panel import LABELS, LEVELS, source_history
from contact_scenes import plan
from contact_tape import first_probe
from response_design import HISTORY, HORIZON as H, MAX_OBJECTS as K, deliver

DELAYS = tuple(range(5))
INPUTS = ("past","prior_hand","prior_obj","size","mask","requested")
CANDIDATES = ("tick","already","prior_hand","prior_obj","requested","past")
SHAPES = dict(past=(HISTORY,13),requested=(H,13),prior_hand=(HISTORY+1,11),
              prior_obj=(HISTORY+1,K,3),size=(K,3),mask=(K,),
              hand=(len(DELAYS),H,11),obj=(len(DELAYS),H,K,3))


def separation(past, requested):
    """Minimum RMS distance in mm between any two delayed wrist command paths.

    Use the four sample times observed by the GRU arm update. The first few
    commands at positive delay come from the actual preceding request queue.
    """
    paths = np.stack([deliver(past,requested,d)[2::3,:3] for d in DELAYS]).astype(np.float64)
    i,j = np.triu_indices(len(DELAYS),1)
    return float(1000*np.sqrt(np.square(paths[i]-paths[j]).sum(-1).mean(-1).min()))


def prefix(a):
    """Stop at the first eligible pregrasp proposal. Return its tick and all scores."""
    scores = []
    trigger = -1
    for i,t in enumerate(a["tick"]):
        if a["already"][i]:
            break
        if t != 21+i*H:
            raise ValueError("Expected a complete sequence starting at tick 21")
        plan0 = a["requested"][i,0]
        scores.append(separation(a["past"][i],plan0))
        if first_probe(t,False,a["prior_hand"][i,-1],a["prior_obj"][i,-1],plan0):
            trigger = int(t)
            break
    if not scores or not np.isfinite(scores).all():
        raise ValueError("Missing or invalid calibration prefix")
    return trigger,np.asarray(scores)


def indices(a):
    """Rows per policy in ascending scene order. Uniform uses every row per scene.

    Marginalize losses over the uniform row list within each scene. A missing
    trigger falls back to the first request and remains marked by trigger=-1.
    """
    first,pregrasp,informative,uniform = [],[],[],[]
    for s in np.unique(a["scene"]):
        ix = np.flatnonzero(a["scene"]==s)
        ix = ix[np.argsort(a["tick"][ix])]
        stop = a["trigger"][ix[0]]
        if (not np.array_equal(a["tick"][ix],21+np.arange(len(ix))*H)
                or not np.all(a["trigger"][ix]==stop) or stop not in (-1,a["tick"][ix[-1]])):
            raise ValueError("Ambiguous prefix or missing tick")
        first.append(ix[0])
        pregrasp.append(ix[-1] if stop>=0 else ix[0])
        informative.append(ix[np.argmax(a["score_mm"][ix])])
        uniform.append(ix)
    return dict(first=np.asarray(first),pregrasp=np.asarray(pregrasp),
                informative=np.asarray(informative),uniform=uniform)


def sample(a, rows, delay, device="cpu"):
    """Return x and (hand, objects) as in PhysicalGRU.observe and lag_fit.

    Broadcast row indices against delays and flatten in row-major order. The
    delay selects a measured outcome and never enters the network inputs.
    """
    import torch
    ix,d = (v.reshape(-1) for v in np.broadcast_arrays(rows,delay))
    if (ix.dtype.kind not in "iu" or d.dtype.kind not in "iu" or
            np.any(ix<0) or np.any(ix>=len(a["tick"])) or np.any(d<0) or np.any(d>=len(DELAYS))):
        raise IndexError("Invalid calibration row or delay")
    def tensor(v):
        return torch.as_tensor(v,dtype=torch.float32,device=device)
    x = tuple(tensor(a[k][ix]) for k in INPUTS)
    delta = tensor(a["hand"][ix,d])-x[1][:,-1:]
    hand = torch.cat((delta[...,4:7]*20.,delta[...,3:4]),-1)
    obj = (tensor(a["obj"][ix,d])-x[2][:,-1:])*20.
    return x,(hand,obj)


def version():
    files = ("timing_support.py","collect_response.py","contact_panel.py","contact_tape.py",
             "contact_scenes.py","response_design.py","local_branches.py","praxis_factorial.py")
    return {f:sha(Path(__file__).with_name(f)) for f in files}


def validate(a):
    expected = {(t,s) for r,t,s in plan() if r=="practice"}
    assert set(zip(a["task"].tolist(),a["scene"].tolist(),strict=True)) == expected
    assert len(np.unique(a["source"])) == len(expected)
    n = len(a["tick"])
    for key in ("source","task","scene","tick","trigger","score_mm",*SHAPES):
        assert a[key].shape == (n,*SHAPES.get(key,())), key
        if a[key].dtype.kind=="f":
            assert np.isfinite(a[key]).all()
    assert np.all(a["mask"].sum(1)==1) and np.all(a["mask"][:,0])
    for ix in indices(a)["uniform"]:
        assert len(np.unique(a["source"][ix])) == 1
    score = [separation(p,u) for p,u in zip(a["past"],a["requested"],strict=True)]
    np.testing.assert_allclose(score,a["score_mm"],rtol=1.e-12)


def load(folder):
    """Read the verified row bank. Raw position channels use meters."""
    path = Path(folder)
    info = json.loads((path/"complete.json").read_text())
    if (not info["verified"] or info["code"]!=version() or info["settings"]!=SETTINGS_SHA
            or info["sha"]!=sha(path/"data.npz") or tuple(info["delays"])!=DELAYS):
        raise ValueError("Unverified support data or changed code")
    with np.load(path/"data.npz",allow_pickle=False) as z:
        a = dict(z)
    validate(a)
    assert len(a["tick"])==info["windows"]
    return a


def padded(values):
    values = np.asarray(values,dtype=np.float32)
    shape = list(values.shape)
    shape[-2] = K
    result = np.zeros(shape,np.float32)
    result[...,:values.shape[-2],:] = values
    return result


def evaluate(env, src, panel):
    """Fix candidate membership before reading realized outcomes or replaying."""
    with np.load(panel,allow_pickle=False) as z:
        candidates = {k:z[k] for k in CANDIDATES}
        trigger, scores = prefix(candidates)
        n = len(scores)
        assert str(z["source"])==sha(src) and tuple(z["menu"])==LABELS
        assert tuple(z["settings"])==LEVELS
        nominal = {k:z[k][:n,0,0] for k in ("hand","obj","touch","flags")}
        size = z["size"]
        scene,task = int(z["scene"]),str(z["task"])
    meta,u,ticks,(q,v) = source_history(src)
    assert (meta["role"],meta["scene"],meta["task"])==("practice",scene,task)
    assert ticks==candidates["tick"].tolist()
    times = ticks[:n]
    obs = env.reset(scene)
    assert (env.prompt,env.task.name)==(meta["prompt"],task)
    names = names_for(env)
    assert len(names)==1
    bodies = [env.model.body(name).id for name in names]
    geom = {env.model.geom(name).id:i for i,name in enumerate(names)}
    pads = {int(g):(1 if "left" in s else 2) for g,s in env.task._pad_ids.items()}
    ids = sorted(pads)
    assert len(ids)==4 and min(env.model.geom_priority[ids])>max(env.model.geom_priority[list(geom)])
    ordinary = env.model.geom_friction[ids,0].copy()
    np.testing.assert_array_equal(size,env.model.geom_size[list(geom)])
    snapshots,hand,objects = {},[],[]
    for t in range(len(u)+1):
        np.testing.assert_array_equal(q[t],env.data.qpos)
        np.testing.assert_array_equal(v[t],env.data.qvel)
        h,x = sensors(env,obs,bodies)
        hand.append(h)
        objects.append(x)
        if t in times:
            snapshots[t] = snapshot(env)
        if t<len(u):
            obs = env.step(u[t,:12],float(u[t,12]))
    assert env.summary()==meta["summary"]
    checked,ik = 0,0
    rows = []
    for i,t in enumerate(times):
        past,requested = u[t-HISTORY:t],u[t:t+H]
        prior_hand,prior_obj = hand[t-HISTORY:t+1],objects[t-HISTORY:t+1]
        for key,val in (("past",past),("requested",requested),
                        ("prior_hand",prior_hand),("prior_obj",prior_obj)):
            wanted = candidates[key][i]
            np.testing.assert_array_equal(np.asarray(val,dtype=wanted.dtype),
                                          wanted[0] if key=="requested" else wanted)
        ref = snapshots[t]
        future_h,future_x = [],[]
        for d in DELAYS:
            commands = deliver(past,requested,d)
            np.testing.assert_array_equal(commands[:,12],requested[:,12])
            np.testing.assert_array_equal(commands[:,:12],u[t-d:t+H-d,:12])
            reset_branch(env,ref)
            h,x,touch,flags,count = execute(env,commands,pads,geom,bodies,ref[0])
            assert not flags[3]
            checked += count
            ik += int(flags[2])
            if d==0:
                np.testing.assert_array_equal(h,hand[t+1:t+H+1])
                np.testing.assert_array_equal(x,objects[t+1:t+H+1])
                for key,value in (("hand",h),("obj",x),("touch",touch),("flags",flags)):
                    np.testing.assert_array_equal(value.astype(nominal[key].dtype),nominal[key][i])
            future_h.append(h)
            future_x.append(x)
        reset_branch(env,ref)
        again = execute(env,requested,pads,geom,bodies,ref[0])
        for key,value in zip(("hand","obj","touch","flags"),again[:-1],strict=True):
            np.testing.assert_array_equal(value.astype(nominal[key].dtype),nominal[key][i])
        np.testing.assert_array_equal(again[0],future_h[0])
        np.testing.assert_array_equal(again[1],future_x[0])
        np.testing.assert_array_equal(env.model.geom_friction[ids,0],ordinary)
        rows.append(dict(past=past.astype("f4"),requested=requested.astype("f4"),
                         prior_hand=np.asarray(prior_hand,dtype="f4"),prior_obj=padded(prior_obj),
                         size=padded(size),mask=np.arange(K)<len(names),tick=t,
                         hand=np.asarray(future_h,dtype="f4"),obj=padded(future_x)))
    data = {key:np.stack([r[key] for r in rows]) for key in rows[0]}
    data.update(task=np.repeat(task,n),scene=np.repeat(scene,n),trigger=np.repeat(trigger,n),
                score_mm=scores,source=np.repeat(sha(src),n))
    info = dict(task=task,scene=scene,trigger=trigger,ticks=times,checked=checked,
                ik_windows=ik,source=sha(src),panel=sha(panel),file=src.name,
                informative=times[int(scores.argmax())])
    return data,info


def worker(args):
    from praxis_sim.config import SimConfig,from_dict
    from praxis_sim.env import SimEnv
    cfg,task,src,panel = args
    config = from_dict(SimConfig,cfg)
    config.task.name = task
    config.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    spec = config.env_config()
    spec.render = False
    with SimEnv(spec) as env:
        data,row = evaluate(env,src,panel)
    print(task,row["scene"],len(row["ticks"]),row["trigger"],row["informative"],flush=True)
    return data,row


def jobs(source,panel):
    design = [(t,s) for role,t,s in plan() if role=="practice"]
    episodes = json.loads((source/"complete.json").read_text())
    panel_info = json.loads((panel/"complete.json").read_text())
    assert panel_info["roles"]==["practice"] and panel_info["training"]
    assert panel_info["paths"]==sha(source/"complete.json")
    assert panel_info["settings"]==episodes["settings"]==SETTINGS_SHA
    for key,name in (("program","contact_panel.py"),("collector","contact_branches.py"),
                     ("specification","CONTACT_TRANSFER.md"),("design","CONTACT_EVALUATION.md")):
        assert panel_info[key]==sha(Path(__file__).with_name(name))
    source_rows = [r for r in episodes["rows"] if r["role"]=="practice"]
    assert [(r["task"],r["scene"]) for r in source_rows]==design and len(design)==24
    by_file = {r["file"]:r["sha"] for r in panel_info["rows"]}
    assert len(by_file)==len(panel_info["rows"])==len(source_rows)
    for r in source_rows:
        name = r["file"]
        assert sha(source/name)==r["sha"] and sha(panel/name)==by_file[name]
        yield r["task"],source/name,panel/name


def run(settings,source,panel,dest,workers):
    if not __debug__:
        raise RuntimeError("Replay checks require Python assertions")
    assert not os.environ.get("SLURM_JOB_GPUS") and sha(settings)==SETTINGS_SHA
    assert 0<workers<=int(os.environ.get("SLURM_CPUS_PER_TASK",workers))
    cfg = json.loads(settings.read_text())["config"]
    items = [(cfg,*job) for job in jobs(source,panel)]
    dest.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=min(workers,len(items))) as pool:
        result = list(pool.map(worker,items))
    arrays = {k:np.concatenate([a[k] for a,_ in result]) for k in result[0][0]}
    validate(arrays)
    rows = [r for _,r in result]
    np.savez_compressed(dest/"data.npz",**arrays)
    info = dict(rows=rows,verified=True,sha=sha(dest/"data.npz"),delays=DELAYS,
                scenes=len(rows),windows=len(arrays["tick"]),settings=SETTINGS_SHA,
                checked=sum(r["checked"] for r in rows),job=os.environ.get("SLURM_JOB_ID"),
                source=sha(source/"complete.json"),panel=sha(panel/"complete.json"),code=version())
    (dest/"complete.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
    print("Calibration windows",info["windows"],"in",len(rows),"scenes",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("settings","source","panel","dest"):
        p.add_argument(arg,type=Path)
    p.add_argument("--workers",type=int,default=4)
    run(**vars(p.parse_args()))
