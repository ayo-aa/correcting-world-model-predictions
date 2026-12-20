"""Check recorded Praxis trajectories and extract a compact, timing-explicit panel.

The simulator check compares every recorded joint position and velocity to a
new execution. We separately measure visual disagreement. No runtime labels
after the decision boundary belong in the inputs to any prospective model.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import time
import numpy as np

HORIZONS = (3, 6, 12, 18)
MAX_OBJECTS = 8


def thumbnail(image):
    # Keep the exterior and wrist halves separate. A 16x16 window never spans them.
    return np.rint(image.reshape(14, 16, 52, 16, 3).mean((1, 3))).astype("uint8")


def tiles(a):
    return a.reshape(len(a), 224, 2, 416, 3).transpose(0, 2, 1, 3, 4)


def padded(x):
    if len(x) > MAX_OBJECTS:
        raise ValueError("Too many object labels")
    z = np.zeros((MAX_OBJECTS, 3), np.float32)
    z[:len(x)] = x
    return z


def replay(item):
    from praxis_sim.config import SimConfig, from_dict
    from praxis_sim.env import SimEnv

    folder, config, output = item
    r = json.loads((folder / "summary.json").read_text())
    task, seed = r["task"], r["scene_seed"]
    cfg = from_dict(SimConfig, config)
    cfg.task.name = task
    params = cfg.env_config()
    params.render = False
    sim = SimEnv(params)
    tick, err, n, first_success = 0, 0., 0, None
    samples = []
    first_drift = None
    state_max = [0.,0.,0.]
    source = hashlib.sha256()
    try:
        obs = sim.reset(seed)
        if sim.prompt != r["prompt"]:
            raise ValueError((folder.name, sim.prompt, r["prompt"]))
        body_ids = [sim.model.body(k).id for k in r["object_names"]]
        for k in range(r["calls"]):
            path = folder / f"call_{k:03d}.npz"
            with np.load(io.BytesIO(path.read_bytes()),allow_pickle=False) as x:
                rows = x["executed_row"]
                length = len(rows)
                assert length > 0
                np.testing.assert_array_equal(rows, np.arange(length))
                np.testing.assert_array_equal(x["observed_tick"],np.arange(tick,tick+length+1))
                np.testing.assert_array_equal(x["pre_step_tick"],np.arange(tick,tick+length))
                np.testing.assert_array_equal(x["post_step_tick"],np.arange(tick+1,tick+length+1))
                arrays = [x[key] for key in ("qpos","qvel","object_xyz","proposed_pose",
                         "proposed_grip","observed_pose","observed_grip","encoder_features")]
                q,v,o,pose,grip,hand,hgrip,feat = arrays
                if not all(np.isfinite(a).all() for a in arrays):
                    raise ValueError(f"Nonfinite data in {path}")
                for value in (pose,grip,q,v):
                    source.update(np.ascontiguousarray(value).tobytes())
                for i in range(length+1):
                    if i:
                        obs=sim.step(pose[i-1],float(grip[i-1]))
                        tick+=1
                        if sim.task.status.success and first_success is None:
                            first_success=tick
                    assert obs.tick==tick
                    for state_index,(ref,live) in enumerate(((q[i],sim.data.qpos),(v[i],sim.data.qvel),
                                     (o[i],sim.data.xpos[body_ids]))):
                        if ref.size:
                            delta=np.abs(ref-live).max()
                            if not np.isfinite(delta):
                                raise ValueError(f"Nonfinite replay {folder.name} {tick}")
                            if delta>1e-8 and first_drift is None:
                                first_drift=[tick,state_index,float(delta)]
                            state_max[state_index]=max(state_max[state_index],float(delta))
                            err=max(err,delta)
                pred,actual=x["predicted_canvas"], x["observed_canvas"]
                assert pred.shape==(length,224,832,3) and actual.shape==(length+1,224,832,3)
                assert pred.dtype==actual.dtype==np.uint8
                n+=length
                # No frames beyond the executed prefix. Use a fixed, complete horizon.
                if length<=max(HORIZONS):
                    continue
                h=np.array(HORIZONS)
                command=np.column_stack([pose,grip])
                pair=tiles(pred[h]).astype(np.int16)
                before=tiles(actual[h]).astype(np.int16)
                after=tiles(actual[h+1]).astype(np.int16)
                mae=lambda a,b:np.abs(a-b).mean(axis=(2,3,4)).astype('f4')
                taps=feat[-1].mean(axis=0)
                samples.append(dict(call=k,tick=tick-length,seed=int(x["seed"]),
                    commands=command[:max(h)].astype('f4'), hand0=np.r_[hand[0],hgrip[0]].astype('f4'),
                    hand=np.column_stack([hand[h],hgrip[h]]).astype('f4'),
                    object0=padded(o[0]),objects=np.stack([padded(o[i]) for i in h]),
                    start=thumbnail(actual[0]),observed=np.stack([thumbnail(actual[i]) for i in h]),
                    imagined=np.stack([thumbnail(pred[i]) for i in h]),
                    tap_mean=taps.mean(axis=0).astype("f4"),tap_change=(taps[-1]-taps[0]).astype('f4'),
                    mae_pre=mae(pair,before),mae_post=mae(pair,after),
                    mae_persist=mae(before,tiles(actual[:1]).astype(np.int16))))
        if tick!=r["ticks"] or not samples:
            raise ValueError((folder.name,tick,r["ticks"]))
        success_match=bool(sim.summary()["success"])==bool(r["simulator"]["success"])
        passed=first_drift is None and success_match and first_success==r["success_tick"]
    finally:
        sim.close()
    meta=dict(name=folder.name,task=task,scene=seed,offset=r["sampler_offset"],split=r["split"],
              calls=r["calls"],ticks=n,eligible=len(samples),success=bool(r["simulator"]["success"]),
              first_success=first_success,maximum_error=float(err),digest=source.hexdigest(),
              passed=passed,first_drift=first_drift,state_max=state_max,success_match=success_match,
              original_success_tick=r["success_tick"],
              names=r["object_names"],gpu=r.get("gpu"),job=r["job_id"])
    dest=output/(folder.name+".npz")
    with dest.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(f,metadata=json.dumps(meta),horizons=HORIZONS,
                     **{key:np.stack([s[key] for s in samples]) for key in samples[0]})
    dest.with_suffix(".partial").replace(dest)
    return meta


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--allow-partial",action="store_true")
    args=p.parse_args()
    args.output.mkdir(exist_ok=False,parents=True)
    manifest=json.loads((args.source/"settings.json").read_text())
    paths=sorted(x.parent for x in args.source.glob("*/summary.json") if not x.parent.name.startswith("."))
    expected={f"{c['task']}-{c['seed']}" for c in manifest["cases"]}
    found={x.name for x in paths}
    if not paths or found-expected or (not args.allow_partial and expected!=found):
        raise ValueError(f"Invalid list of records {len(paths)}/{len(expected)}")
    start=time.time()
    import mujoco
    print("Starting recorded scene checks",len(paths),np.__version__,mujoco.__version__,flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=[]
        for result in pool.map(replay,((f,manifest["config"],args.output) for f in paths)):
            rows.append(result)
            print(len(rows),result["name"],result["ticks"],result["maximum_error"],flush=True)
    summary=dict(episodes=len(rows),expected=len(expected),calls=sum(r["calls"] for r in rows),
                 ticks=sum(r["ticks"] for r in rows),eligible=sum(r["eligible"] for r in rows),
                 worst_error=max(r["maximum_error"] for r in rows),wall_seconds=time.time()-start)
    summary.update(passed=sum(r["passed"] for r in rows),success_matches=sum(r["success_match"] for r in rows),
                   numpy=np.__version__,mujoco=mujoco.__version__)
    print(summary,flush=True)
    (args.output/"audit.json").write_text(json.dumps(dict(summary=summary,episodes=rows),indent=2))
    if summary["passed"]!=len(rows):
        raise RuntimeError("Exact replay gate failed. See the original-record panel and per-scene errors in audit.json")


if __name__=="__main__":
    main()
