"""Replay the four arm and gripper combinations from a paired native lift probe."""
from pathlib import Path
import argparse
import json
from itertools import product

import numpy as np

from collect_response import sha


def record(path):
    m = json.loads((path/"metadata.json").read_text())
    with np.load(path/"arrays.npz", allow_pickle=False) as f:
        a = {k:f[k] for k in ("command_pose","command_grip","scene_state","scene_q_cmd",
              "history_pose","history_grip","history_tick","sampling_video_rng","sampling_action_rng",
              "sampling_anchor","target_xyz","final_native_target_xyz","contact")}
    assert (m["task"], m["scene_scheme"], m["sampling_seed"], m["native_horizon"]) == (
           "lift","source-v1",1,21)
    return m, a


def run(folder):
    from nndl_research.environments import TransferEnv
    raw = [folder/"work"/name/"raw" for name in ("0000/lift","probe")]
    (m,a), (n,b) = (record(f) for f in raw)
    assert m["adapter_revision"]=="frozen" and n["adapter_revision"]!="frozen"
    for key in ("start_id","base_checkpoint","sampler_settings","scene_revision"):
        assert m[key] == n[key]
    for key in ("scene_state","scene_q_cmd","history_pose","history_grip","history_tick",
                "sampling_video_rng","sampling_action_rng","sampling_anchor"):
        np.testing.assert_array_equal(a[key],b[key])
    data = (a,b)
    results = []
    env = TransferEnv("lift",1,render=False,scene_scheme="source-v1")
    try:
        start = env.snapshot()
        start.update(state=a["scene_state"], q_cmd=a["scene_q_cmd"])
        for i,j in product((0,1),repeat=2):
            env.restore(start)
            z0 = env.xyz()[2]
            initial = env.observe()
            path = [env.step(p,g) for p,g in zip(data[i]["command_pose"],
                                                  data[j]["command_grip"],strict=True)]
            assert len(path) == 21
            before = [initial]+path[:-1]
            if i==j:
                np.testing.assert_allclose(data[i]["target_xyz"],[o["target_xyz"] for o in before],
                                           atol=1.e-7,rtol=0.)
                np.testing.assert_array_equal(data[i]["contact"],[o["contact"] for o in before])
            lift = 1000.*(path[-1]["target_xyz"][2]-z0)
            final = env.finish()
            results.append(dict(updated_reach=bool(i),updated_grip=bool(j),native_mm=float(lift),
                                pre_action_contacts=int(sum(o["contact"] for o in before)),
                                scripted_mm=float(final["lift_m"]*1000.),success=bool(final["success"])))
    finally:
        env.close()
    return dict(archive=[sha(path/"arrays.npz") for path in raw], rows=results)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    print(json.dumps(run(**vars(p.parse_args())),indent=2,allow_nan=False))
