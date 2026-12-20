"""Rebuild live joint responses using CPU physics and independent servo commands.

Replay consumes stored policy requests. It verifies the physical trajectory and
intervention clocks. It does not reproduce the neural policy or render images.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from closed_loop import initial_hash
from loop_plan import SETTINGS_SHA, sha

SWITCH, LOCAL, FOLLOW = 21, 33, 15
HERE = Path(__file__).resolve().parent


def require(ok, note):
    if not ok:
        raise ValueError(note)


def same(got, expected, field, tick=None):
    if not np.array_equal(got, expected):
        at = "" if tick is None else f" at tick {tick}"
        raise ValueError(f"Replay mismatch in {field}{at}.")


def _parameters(theta):
    value = np.asarray(theta, dtype=np.float64)
    require(value.shape == (2, 7) and np.isfinite(value).all() and (np.abs(value[0]) <= .04).all()
            and (value[1] >= -.75).all() and (value[1] <= 1.).all(), "Invalid servo parameters.")
    return value


@contextmanager
def _drive(arm, truth, estimate, activate, *, advance=None):
    """Execute the raw motor ramp while keeping the desired IK state untouched."""
    if advance is None:
        import mujoco
        advance = mujoco.mj_step
    model, data, ids = arm.model, arm.data, arm.act_ids
    truth, estimate = _parameters(truth), _parameters(estimate)
    old = model.actuator_biasprm[ids].copy()
    kp = model.actuator_gainprm[ids, 0].copy()
    require(arm.feedforward and len(ids) == 7 and arm.substeps > 0 and np.all(kp > 0)
            and np.all(model.actuator_gaintype[ids] == 0) and np.all(model.actuator_biastype[ids] == 1),
            "Expected seven affine, velocity-compensated servos.")
    same(old[:, 0], np.zeros(7), "initial motor bias")
    same(old[:, 1], -kp, "position gain")
    same(-old[:, 2]/kp, np.full(7, .1), "velocity gain")
    same(arm.kv_over_kp, np.full(7, .1), "nominal feedforward")
    require(activate in (SWITCH, LOCAL), "Unsupported intervention clock.")
    shifted = old.copy()
    shifted[:, 0] = kp*truth[0]
    shifted[:, 2] = old[:, 2]*(1.+truth[1])
    lo, hi = model.actuator_ctrlrange[ids].T
    history = []

    def step(a, b):
        tick = len(history)
        if tick == SWITCH:
            model.actuator_biasprm[ids] = shifted
        same(model.actuator_biasprm[ids], old if tick < SWITCH else shifted, "servo coefficients", tick)
        same(model.actuator_gainprm[ids, 0], kp, "motor gain", tick)
        same(arm.q_cmd, a, "previous nominal request", tick)
        if history:
            same(history[-1][1], a, "IK request continuity", tick)
        q0 = data.qpos[arm.qpos_adr].copy()
        delta = b-a
        edit = np.zeros_like(a)
        if tick >= activate:
            edit = np.clip(-estimate[0] + estimate[1]*.1*15*delta, -.12, .12)
        n = arm.substeps
        endpoint = np.stack((a+delta/n, b)) + edit + .1*delta*15
        limited = ((endpoint < lo) | (endpoint > hi)).any(0)
        # The native substep function subtracts the edited endpoints before
        # adding feedforward. Preserve that order for exact floating-point replay.
        start, end = (a+edit, b+edit) if np.any(edit) else (a, b)
        ramp = end-start
        ff = .1*ramp*15.
        data.ctrl[arm.grip_act] = 255.*arm.grip_cmd
        for sub in range(1, n+1):
            data.ctrl[ids] = start+ramp*(sub/n)+ff
            advance(model, data)
        data.ctrl[ids] = end
        history.append((a.copy(), b.copy(), edit, q0, data.qpos[arm.qpos_adr].copy(), limited))

    try:
        with patch.object(arm, "run_substeps", step):
            yield history
    finally:
        model.actuator_biasprm[ids] = old

LOCAL_METHODS = ("local", "local_physical", "local_gru")


def _commands(meta, d):
    """Check the complete proposal stream, its executed prefix and final hold."""
    stop = meta["stop"]
    require(meta["shift"] == SWITCH and meta["extra"] == FOLLOW and LOCAL <= stop <= meta["deadline"],
            "Unexpected clock or intervention boundary.")
    total = stop+FOLLOW
    shapes = {"request": (total, 13), "joint": (total+1, 7), "observed": (total+1, 7),
              "edit": (total, 7), "issued": (total, 2, 7), "limited": (total, 7),
              "conditions": (total+1,), "success": (total+1,), "done": (total+1,)}
    for key, shape in shapes.items():
        require(d[key].shape == shape, f"Unexpected {key} dimensions.")
    for key, value in d.items():
        if value.dtype.kind == "f":
            require(np.isfinite(value).all(), f"Nonfinite {key}.")
    steps = []
    pos = 0
    while pos < stop:
        count = min(21 if not pos else 24, stop-pos)
        steps.append((pos, count, int(pos > 0), meta["seed"]+len(steps)))
        pos += count
    same(d["steps"], steps, "proposal clock")
    calls = len(steps)
    require(d["proposal"].shape == (21+24*(calls-1), 13)
            and all(len(d[k]) == calls for k in ("images", "inputs", "prefix", "latent", "timing", "checks"))
            and d["timing"].shape == (calls, 3) and np.all(d["timing"] >= 0.)
            and np.isin(d["timing"][:, 2], (0, 1)).all(), "Incomplete proposal records.")
    require(d["steps"].dtype.kind in "iu" and d["images"].shape == (calls, 144, 512, 3)
            and d["images"].dtype == np.uint8 and d["latent"].shape[1:3] == (1, 6)
            and d["latent"].ndim == 4 and d["latent"].shape[-1] >= 40
            and d["latent"].shape[-1] % 4 == 0, "Unexpected observation or token shape.")
    same(d["request"][:stop], d["proposal"][:stop], "native proposal")
    same(d["request"][stop:], np.repeat(d["request"][stop-1:stop], FOLLOW, 0), "final hold")
    active = LOCAL if meta["method"] in LOCAL_METHODS else SWITCH
    require(meta["active_from"] == active and not np.any(d["edit"][:active]),
            "The controller changed an earlier request.")
    same(d["issued"], np.stack([d["joint"][:-1], d["joint"][1:]], axis=1)+d["edit"][:, None],
         "edited ramp endpoints")
    changed = np.flatnonzero(d["edit"].any(1))
    require(meta["first_change"] == (int(changed[0]) if len(changed) else None), "Incorrect first edit.")
    return active


def _history(d):
    """Retain a compact signature per full observation prefix for cache checks."""
    from closed_loop import array_hash
    prior = ""
    signatures = []
    for k, (tick, count, depth, seed) in enumerate(d["steps"]):
        stamp = str(d["inputs"][k])
        require(len(stamp) == 64 and all(c in "0123456789abcdef" for c in stamp),
                "Invalid observation digest.")
        prior = array_hash(prior, stamp)
        require(prior == d["prefix"][k], "Observation history mismatch.")
        rows = d["proposal"][tick:tick+(24 if k else 21)]
        end = tick+count
        check = array_hash(rows, d["latent"][k], *d["qpos"][tick:end+1], *d["qvel"][tick:end+1],
                           *d["joint"][tick:end+1], *d["edit"][tick:end])
        require(check == d["checks"][k], "A cached trajectory checksum changed.")
        signatures.append((prior, array_hash(d["images"][k], d["latent"][k], rows)))
    return signatures


def _local(theta, method, q, observed, supplied, seed, noise, nets):
    """Reconstruct the estimate with exactly the thirteen available states."""
    require(q.shape == observed.shape == (13, 7), "Local inference requires twelve completed ticks.")
    noisy = observed.copy()
    noisy[1:] += np.random.default_rng(seed).normal(0., noise, (12, 7))
    same(supplied, noisy, "causal local sensor window")
    if method == "local_gru":
        import joint_model
        require(nets is not None, "Missing GRU ensemble.")
        expected = joint_model.infer(nets, q, noisy)
    else:
        from joint_identify import infer
        expected = infer(q, noisy, noise=noise)
    same(theta, expected, "local estimate")


def _outcomes(meta, d, stop_summary, after):
    stop = meta["stop"]
    require(meta["summary"] == stop_summary and meta["after"] == after and
            not stop_summary["bad_rows"] and not after["bad_rows"], "Simulator summary differs.")
    require(stop_summary["ticks"] == stop and after["ticks"] == stop+FOLLOW, "Replay clock drifted.")
    hit = stop_summary["success_tick"]
    final_hit = after["success_tick"]
    expected_stop = meta["deadline"] if hit is None else min(meta["deadline"], hit+FOLLOW)
    require(stop == expected_stop and meta["hit"] == (-1 if hit is None else hit)
            and bool(stop_summary["success"]) == (hit is not None), "Incorrect first completion or stop.")
    extension = -1 if final_hit is None or final_hit <= stop else final_hit
    require(meta["extension_first_hit_tick"] == extension, "Incorrect extension status.")
    continuous = hit is not None and bool(d["conditions"][hit:hit+FOLLOW+1].all())
    confirmed = hit is not None and bool(d["conditions"][hit+FOLLOW])
    require(meta["confirmed"] == confirmed and meta["continuous"] == continuous
            and meta["late"] == (hit is not None and hit+FOLLOW > stop), "Incorrect follow-up label.")


def replay(sim, meta, d, row, decode, nets=None):
    """Audit each command before stepping the robot, including every hold tick."""
    from collect_response import contacts, names_for, sensors
    from joint_probes import machines
    active = _commands(meta, d)
    for key in ("index", "scene", "task", "method", "machine", "seed", "noise_seed"):
        require(row[key] == meta[key], f"Unexpected {key} in this episode.")
    machine = row["machine"]
    require(0 <= machine < 25, "Unknown motor setting.")
    truth = machines("test")[machine]
    same(d["truth"], truth, "motor setting")
    if active == SWITCH:
        same(d["theta"], row["theta"], "prescribed controller")
        require(d["local_input"].shape == (0, 7), "Unexpected local observation.")
        if row["method"] == "original":
            same(d["theta"], np.zeros((2, 7)), "original controller")
    else:
        require(row["theta"] is None and d["local_input"].shape == (13, 7), "Leaked local estimate.")
    obs = sim.reset(row["scene"])
    require(sim.prompt == meta["prompt"] and sim.task.name == meta["task"]
            and sim.max_ticks == meta["deadline"] and initial_hash(sim) == meta["initial"],
            "Unexpected reset, prompt or deadline.")
    names = names_for(sim)
    bodies = [sim.model.body(k).id for k in names]
    geom = {sim.model.geom(k).id: i for i, k in enumerate(names)}
    pads = {int(g): (1 if "left" in name else 2) for g, name in sim.task._pad_ids.items()}
    same(d["objects"], names, "objects")
    same(d["size"], sim.model.geom_size[list(geom)], "geometry")
    same(d["ratio"], sim.arm.kv_over_kp, "nominal feedforward")
    require(sim.arm.substeps == meta["substeps"], "Simulation rate changed.")
    total = meta["stop"]+FOLLOW
    calls = dict(zip(d["steps"][:, 0], range(len(d["steps"])), strict=True))
    ncontacts = 0
    for key in ("qpos", "qvel", "hand", "position", "touch"):
        require(len(d[key]) == total+1, f"Incomplete {key} history.")
    with _drive(sim.arm, truth, d["theta"], active) as trace:
        for t in range(total+1):
            require(obs.tick == t and len(trace) == t, "The physical and command clocks diverged.")
            hand, position = sensors(sim, obs, bodies)
            touch, n = contacts(sim, pads, geom)
            ncontacts += n
            if t in calls:
                k = calls[t]
                proposal = decode(d["latent"][k], obs, min(k, 1))
                same(d["proposal"][t:t+(24 if k else 21)], proposal, "native token decoding", t)
            for name, measured in (("qpos", sim.data.qpos), ("qvel", sim.data.qvel),
                                   ("observed", sim.data.qpos[sim.arm.qpos_adr]), ("joint", sim.arm.q_cmd),
                                   ("hand", hand), ("position", position), ("touch", touch),
                                   ("conditions", bool(sim.task.condition(sim.data, obs.grip))),
                                   ("done", bool(sim.done())), ("success", bool(obs.status.success))):
                same(d[name][t], measured, name, t)
            if t:
                a, b, edit, _, _, limited = trace[-1]
                same(d["edit"][t-1], edit, "inverse correction", t-1)
                same(d["limited"][t-1], limited, "limit flag", t-1)
                same(d["issued"][t-1], np.stack([a+edit, b+edit]), "motor targets", t-1)
            if t == LOCAL and active == LOCAL:
                # Derive inputs from the independent replay, excluding all later data.
                window = trace[SWITCH:LOCAL]
                q = np.stack([window[0][0]]+[r[1] for r in window])
                measured = np.stack([window[0][3]]+[r[4] for r in window])
                _local(d["theta"], meta["method"], q, measured, d["local_input"],
                       row["noise_seed"], meta["noise"], nets)
            if t == meta["stop"]:
                summary = sim.summary()
            if t < total:
                command = d["request"][t]
                obs = sim.step(command[:12], float(command[12]))
    require(ncontacts == meta["contact_checks"], "Unexpected contact count.")
    _observations(meta, d)
    _outcomes(meta, d, summary, sim.summary())
    return _history(d)


def _observations(meta, d):
    """Verify optional full camera stacks and every policy input fingerprint."""
    from closed_loop import observation_hash
    keys = meta["observation_keys"]
    names = sorted(["descriptor", "grip", "image.exterior", "image.wrist", "robot_state.ee_pose"])
    require(not keys or keys == [names]*len(d["steps"]), "Incomplete sensor inputs.")
    expected = {f"obs_{k:03d}_{j}" for k in range(len(keys)) for j in range(len(names))}
    require(expected == {key for key in d if key.startswith("obs_")}, "Unexpected observation entries.")
    previous = {}
    for k, row in enumerate(keys):
        tick, _, _, seed = d["steps"][k]
        obs = {name: d[f"obs_{k:03d}_{j}"] for j, name in enumerate(row)}
        require(obs["descriptor"].shape == () and str(obs["descriptor"]) == "praxis.sim",
                "Wrong coordinate convention.")
        stack = d["hand"][max(0, tick-24):tick+1]
        same(obs["grip"], stack[:, 3:4].astype(np.float32), "policy grip", tick)
        same(obs["robot_state.ee_pose"], stack[:, [0,1,2,7,8,9,10]].astype(np.float32), "policy pose", tick)
        sides = []
        for name in ("image.exterior", "image.wrist"):
            video = obs[name]
            require(video.dtype == np.uint8 and video.shape == (len(stack), 288, 512, 3),
                    "Malformed camera history.")
            if k:
                same(previous[name], video[0], "overlapping camera frame", tick)
            previous[name] = video[-1]
            sides.append(video[-1, ::2, ::2])
        same(d["images"][k], np.concatenate(sides, axis=1), "saved camera pair", tick)
        require(observation_hash(obs, meta["prompt"], int(seed)) == d["inputs"][k],
                "Policy input differs from stored observations.")


def _decoder(config):
    """Recompose absolute poses from saved normalized tokens and replayed wrist poses."""
    from praxis import single_arm as arm
    import torch
    require(config["embodiment"] == "single_arm", "Expected the single-arm DROID normalization.")
    stats = arm.NormStats(**{k: np.asarray(config["normalization"][k], dtype=np.float32)
                            for k in ("action_q01", "action_q99", "proprio_mean", "proprio_std")})
    frame = arm.rig_frame({"descriptor": "praxis.sim"})
    dims = arm.q99_dims(config)

    def decode(tokens, obs, depth):
        anchor = arm.pose8_to_model(np.r_[obs.ee_pose, obs.grip].astype(np.float32), frame)
        _, relative = arm.decode_actions(torch.from_numpy(tokens), stats, depth, dims)
        wire = arm.rel10_to_wire(relative, anchor, frame=frame)
        return np.column_stack(arm.wire_to_arrays(wire))
    return decode


# Hash the actual installed modules used for IK, physics, scoring and token conversion.
RELEASE = {
    "robot.py": "1a3d6d20295f281be1a38870964c31121aeaaa87ec27eb3a906f3d1c1c70555c",
    "env.py": "d22ba8bc173d9e63655bb757f80fcf59a3c69aad573be6828b2cc9cda797e8e8",
    "tasks.py": "e24de686ff24627b548c2c761f044b135433ef0a931e0429b4baf0dfba1ff0c3",
    "pose.py": "ec2e9d1c48effdf479a6aef2cecc7c496811ab2230b1e6245420c8e200c08e5f",
    "scene.py": "8f6b3d1887c5b8af62ecbd64439bacbeee0d626de85cf0459bb0e1139feb7bd2",
    "single_arm.py": "1d5b29842b80ed829f7ffe924ebefe21c9d7e56ddab24b098cc65326d34b95cb",
    "robot_io.py": "98980387dad36ae9fcb8a06eede9a4b291c8512b81899bb7ed26c467bb59fddc",
    "loop.py": "9c89a88efa39704fdd924053d21ba7d3fdddc4bb01e705148940283bc07a3ed2",
}


def _release():
    from praxis import single_arm, robot_io
    from praxis_sim import env, robot, pose, scene, tasks
    import mujoco
    paths = [Path(m.__file__) for m in (env, robot, pose, scene, tasks, single_arm, robot_io)]
    paths.append(Path(single_arm.__file__).parent/"sim/loop.py")
    for path in paths:
        require(sha(path) == RELEASE[path.name], f"Different simulator or policy release at {path.name}.")
    return dict(mujoco=mujoco.__version__, numpy=np.__version__, vendor=RELEASE)


def _match(anchors, memo, row, meta, d, signatures):
    from closed_loop import array_hash
    common = array_hash(meta["initial"], meta["prompt"], meta["renderer"], d["qpos"][:22],
                        d["qvel"][:22], d["joint"][:22], d["observed"][:22], d["images"][:2],
                        d["inputs"][:2], d["latent"][:2], d["proposal"][:45])
    require(common == row["prefix21"] == anchors.setdefault("start", common), "Unequal paired starts.")
    if meta["method"] in (*LOCAL_METHODS, "original"):
        segment = array_hash(d["qpos"][:34], d["qvel"][:34], d["request"][:33])
        require(anchors.setdefault(meta["machine"], segment) == segment, "Unequal calibration movements.")
    for key, signature in signatures:
        # A resumed first branch can hit its own checked partial cache.
        require(memo.setdefault(key, signature) == signature, "Conflicting samples for one sensor history.")


def _worker(args):
    from praxis_sim.config import SimConfig, from_dict
    from praxis_sim.env import SimEnv
    cfg, normalization, case, rows, protocol, platform, noise, observations, models = args
    config = from_dict(SimConfig, cfg)
    config.task.name = rows[0]["task"]
    config.scene.download = False
    config.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    opts = config.env_config()
    opts.render = opts.render_overview = False
    opts.scene.overview_width = opts.scene.overview_height = 0
    decode = _decoder(normalization)
    nets = None
    if any(r["method"] == "local_gru" for r in rows):
        import joint_model
        nets = joint_model.load(models, "gru")
    anchors, memo, result = {}, {}, []
    with SimEnv(opts) as sim:
        for row in rows:
            file = case/row["file"]
            require(not file.is_symlink() and sha(file) == row["sha"], f"Changed archive {file.name}.")
            with np.load(file, allow_pickle=False) as z:
                meta = json.loads(str(z["metadata"]))
                d = {k: z[k] for k in z.files if k != "metadata"}
            require(meta["protocol"] == protocol and meta["platform"] == platform
                    and meta["noise"] == noise and bool(meta["observation_keys"]) == observations
                    and meta["job"] == row["job"] and len(d["steps"]) == row["calls"],
                    f"Protocol mismatch in {file.name}.")
            try:
                signatures = replay(sim, meta, d, row, decode, nets)
                _match(anchors, memo, row, meta, d, signatures)
            except ValueError as e:
                raise ValueError(f"{file.name}: {e}") from e
            result.append(dict(file=file.name, index=row["index"], sha=row["sha"],
                               calls=len(signatures), ticks=len(d["request"]), states=len(d["qpos"])))
            del d
    return result


def _plan(case, schedule, models, versions):
    from joint_live import programs, schedule as planned
    from joint_probes import machines
    plan = json.loads((case/"plan.json").read_text())
    protocol = sha(case/"plan.json")
    finished = json.loads((case/"complete.json").read_text())
    require(plan["format"] == finished["format"] == "joint-live-v1" and finished["protocol"] == protocol
            and plan["settings"] == SETTINGS_SHA and plan["schedule"] == sha(schedule)
            and plan["backend"] == finished["backend"] and plan["platform"] == finished["platform"]
            and plan["programs"] == programs(plan["backend"]), "Changed acquisition protocol.")
    require((plan["switch"], plan["window"], plan["extra"]) == (SWITCH, LOCAL-SWITCH, FOLLOW)
            and plan["noise"] == .001 and type(plan["observations"]) is bool,
            "Expected the registered clocks and one milliradian of measurement noise.")
    same(plan["machines"], machines("test"), "test motor table")
    require(all(plan["versions"][k] == versions[k] for k in ("mujoco", "numpy")),
            "Physics or NumPy version changed.")
    expected = planned(schedule, plan["part"], plan["total"])
    require(plan["rows"] == expected and len(expected) == len(finished["rows"])
            and {r["file"] for r in expected} == {p.name for p in case.glob("*.npz")}, "Wrong shard contents.")
    if any(r["method"] == "local_gru" for r in expected):
        require(models is not None and sha(models/"complete.json") == plan["models"], "Missing or changed GRU.")
    else:
        require(plan["models"] is None, "Unexpected fitted model.")
    groups = {}
    for row, saved in zip(expected, finished["rows"], strict=True):
        require(all(saved[k] == v for k,v in row.items()), "Completed row differs from plan.")
        groups.setdefault((row["scene"], row["task"], row["seed"]), []).append(saved)
    return plan, protocol, list(groups.values())


def run(root, schedule, case, output, workers=4, models=None):
    """Verify a completed shard without camera rendering or policy inference."""
    require(__debug__ and not any(os.environ.get(k) for k in ("SLURM_JOB_GPUS", "SLURM_STEP_GPUS"))
            and 0 < workers <= int(os.environ.get("SLURM_CPUS_PER_TASK", workers)), "Check CPU allocation.")
    require(not output.exists(), "Supply a new audit directory.")
    if case.parent == Path("."):
        case = root/"runs"/case
    settings = root/"runs/option-b-capture-v2/settings.json"
    require(sha(settings) == SETTINGS_SHA, "Unexpected simulator settings.")
    cfg = json.loads(settings.read_text())["config"]
    config = root/"models/praxis-1-droid/config.json"
    digest = sha(config)
    checksums = config.with_name("SHA256SUMS")
    if checksums.exists():
        listed = [line.split()[0] for line in checksums.read_text().splitlines() if line.split()[-1:] == ["config.json"]]
        require(not listed or listed == [digest], "Checkpoint normalization changed.")
    normalization = json.loads(config.read_text())
    versions = _release()
    source = sha(case/"complete.json")
    plan, protocol, groups = _plan(case, schedule, models, versions)
    jobs = [(cfg, normalization, case, group, protocol, plan["platform"], plan["noise"],
             plan["observations"], models) for group in groups]
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            batches = list(pool.map(_worker, jobs))
    else:
        batches = list(map(_worker, jobs))
    rows = sorted((item for b in batches for item in b), key=lambda r: r["index"])
    require(sha(case/"complete.json") == source and sha(case/"plan.json") == protocol
            and sha(schedule) == plan["schedule"] and sha(config) == digest, "Audit inputs changed.")
    result = dict(format="joint-live-audit-v1", source=source, protocol=protocol, schedule=plan["schedule"],
                  part=plan["part"], total=plan["total"], backend=plan["backend"], platform=plan["platform"],
                  versions=versions, settings=SETTINGS_SHA, normalization=digest, models=plan["models"],
                  observations=plan["observations"], program=sha(Path(__file__)), rows=rows, count=len(rows),
                  calls=sum(r["calls"] for r in rows), states=sum(r["states"] for r in rows),
                  ticks=sum(r["ticks"] for r in rows), job=os.environ.get("SLURM_JOB_ID"))
    output.mkdir(parents=True, exist_ok=False)
    (output/"complete.json").write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
    print("Verified", len(rows), "branches and", result["states"], "states.")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "schedule", "case", "output"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--models", type=Path)
    cli.add_argument("--workers", type=int, default=4)
    run(**vars(cli.parse_args()))
