"""Collect native Praxis replans under seven changed joint servos.

Each scheduled branch starts with a fresh simulator reset and policy session.
The arm changes at tick 21. A local estimate waits for twelve measured
transitions. Every later policy call checks the entire observation history.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from closed_loop import array_hash, frame, initial_hash, observation_hash
from collect_response import contacts, names_for, sensors, SETTINGS_SHA, sha
from critic_rollouts import output_lock, write_json, save_rollout
from joint_probes import machines
from joint_response import controller, mechanics, inverse, valid, require, ZERO

FORMAT = "joint-live-v1"
SWITCH, WINDOW, EXTRA = 21, 12, 15
LOCAL = ("local", "local_physical", "local_gru")
HERE = Path(__file__).resolve().parent
BACKENDS = dict(cpu=("cpu_live_device.py", "sequential_weights.py"), gpu=(),
                a6000=("single_device.py", "pair_device.py", "sequential_weights.py"))
SHARED = ("joint_live.py", "joint_response.py", "joint_probes.py", "joint_identify.py", "joint_model.py",
          "opening_probe.py", "closed_loop.py", "placement_loop.py", "collect_response.py", "critic_rollouts.py",
          "cpu_praxis.py", "praxis_device.py", "loop_plan.py", "response_design.py", "software_views.py")
CACHE_KEYS = ("inputs", "prefix", "latent", "proposal", "steps", "checks")


def programs(backend):
    return {key: sha(HERE / key) for key in (*SHARED, *BACKENDS[backend])}


def group(row):
    return row["scene"], row["task"], row["seed"]


def schedule(path, part=0, total=1):
    """Assign whole scene and policy seed groups. Original indices identify branch files."""
    data = json.loads(Path(path).read_text())
    raw = data["rows"] if isinstance(data, dict) else data
    require(isinstance(raw, list) and raw, "Supply a nonempty schedule.")
    rows, groups = [], {}
    for i, value in enumerate(raw):
        scene, task, machine = value["scene"], value["task"], value["machine"]
        method = value.get("method", "supplied")
        require(type(scene) is int and scene >= 0 and type(machine) is int and 0 <= machine < 25
                and isinstance(task, str) and task and isinstance(method, str) and method,
                "Invalid scene, task, machine or method.")
        seed = value.get("seed", scene * 1000)
        require(type(seed) is int and 0 <= seed < 2**63 - 1000, "Invalid policy seed.")
        noise_seed = value.get("noise_seed", seed + 919273)
        require(type(noise_seed) is int and noise_seed >= 0, "Invalid measurement seed.")
        theta = value.get("theta")
        if method in LOCAL:
            require(theta is None, "Local methods must measure their own response.")
        else:
            if method == "original":
                require(theta is None or not valid(theta).any(), "Original control requires zero correction.")
                theta = ZERO
            require(theta is not None, "Supply a two-by-seven estimate for this method.")
            theta = valid(theta).tolist()
        row = dict(index=i, scene=scene, task=task, machine=machine, method=method, seed=seed,
                   noise_seed=noise_seed, theta=theta, file=f"{i:06d}.npz")
        groups.setdefault(group(row), len(groups))
        rows.append(row)
    require(0 <= part < total <= len(groups), "Use a zero-based shard and one or more whole groups per shard.")
    return [r for r in rows if groups[group(r)] % total == part]


def estimate(method, requested, observed, noise, noise_seed, networks=None):
    """Fit solely from thirteen causally available commanded and measured joint positions."""
    require(method in LOCAL and requested.shape == observed.shape == (WINDOW+1, 7)
            and np.isfinite(noise) and noise >= 0., "Invalid local fit.")
    values = observed.astype(float, copy=True)
    values[1:] += np.random.default_rng(noise_seed).normal(0., noise, (WINDOW, 7))
    if method == "local_gru":
        import joint_model
        require(networks is not None, "Local GRU inference requires a model directory.")
        theta = joint_model.infer(networks, requested, values)
    else:
        import joint_identify
        theta = joint_identify.infer(requested, values, noise=noise)
    return valid(theta), values


def _seed(data, memo):
    """Restore a verified branch's native samples using complete input histories."""
    prefix, offset = "", 0
    require(len(data["steps"]) == len(data["latent"]) == len(data["checks"])
            == len(data["prefix"]) == len(data["inputs"]), "Incomplete cached calls.")
    for i, (start, n, depth, seed) in enumerate(data["steps"]):
        width = 24 if i else 21
        prefix = array_hash(prefix, str(data["inputs"][i]))
        require(prefix == data["prefix"][i] and depth == min(1, i) and start == offset and 0 < n <= width,
                "Invalid cache prefix or action count.")
        latent, proposal = data["latent"][i].copy(), data["proposal"][offset:offset+width].copy()
        require(proposal.shape == (width, 13) and np.isfinite(latent).all() and np.isfinite(proposal).all(),
                "Invalid cached proposal.")
        if prefix in memo:
            np.testing.assert_array_equal(memo[prefix][0], latent)
            np.testing.assert_array_equal(memo[prefix][1], proposal)
        memo[prefix] = latent, proposal
        offset += width
    require(offset == len(data["proposal"]), "Unexpected proposal suffix.")


def _partial(path, identity, memo):
    if path is None or not path.exists():
        return []
    with np.load(path, allow_pickle=False) as file:
        require(json.loads(str(file["metadata"])) == identity, "The interrupted episode has a different identity.")
        data = {k: file[k] for k in CACHE_KEYS}
    _seed(data, memo)
    return list(zip(data["prefix"], data["checks"], strict=True))


def _packed(log):
    return {k: np.concatenate(v, axis=0) if k == "proposal" else np.asarray(v) for k, v in log.items()}


def episode(env, pipe, row, memo, protocol, *, platform="CPU", noise=.001, networks=None,
            checkpoint=None, end=float("inf"), observations=False):
    """Run one branch. Return None after a completed batch if the job needs to resume."""
    from praxis.sim.loop import FrameCheck, History
    from placement_loop import cached_call

    began = time.monotonic()
    obs = env.reset(row["scene"])
    require(env.task.name == row["task"] and obs.tick == 0, "The task reset changed.")
    initial = initial_hash(env)
    identity = dict(protocol=protocol, index=row["index"], initial=initial, prompt=env.prompt,
                    renderer=env.cameras.renderer, platform=platform)
    saved = _partial(checkpoint, identity, memo)
    truth = machines("test")[row["machine"]]
    fresh = row["method"] in LOCAL
    start = SWITCH + WINDOW if fresh else SWITCH
    theta = ZERO.copy() if fresh else valid(row["theta"])
    local_input = np.empty((0, 7))
    session = pipe.session(prompt=env.prompt, seed=row["seed"], control_mode="droid_impedance",
                           max_context_chunks=1, exec_horizon=24, skip_last_video=True)
    session.overlap_expert = session.pair_cfg = False
    hist, check = History(), FrameCheck()
    names = names_for(env)
    bodies = [env.model.body(name).id for name in names]
    geometry = {env.model.geom(name).id: j for j, name in enumerate(names)}
    pads = {int(g): 1 if "left" in name else 2 for g, name in env.task._pad_ids.items()}
    log = {k: [] for k in (*CACHE_KEYS, "timing", "images", "request", "joint", "observed", "qpos",
                           "qvel", "hand", "position", "touch", "conditions", "success", "done")}
    raw, observation_keys = {}, []
    stop = int(env.max_ticks)
    contact_checks = 0

    def observe():
        nonlocal contact_checks
        check(obs)
        hist.push(obs)
        require(obs.tick == len(log["request"]) and not check.bad_ticks, "Camera or task clock failure.")
        hand, xyz = sensors(env, obs, bodies)
        touch, count = contacts(env, pads, geometry)
        contact_checks += count
        log["joint"].append(env.arm.q_cmd.copy())
        log["observed"].append(env.data.qpos[env.arm.qpos_adr].copy())
        log["qpos"].append(env.data.qpos.copy())
        log["qvel"].append(env.data.qvel.copy())
        log["hand"].append(hand)
        log["position"].append(xyz)
        log["touch"].append(touch)
        log["conditions"].append(bool(env.task.condition(env.data, obs.grip)))
        log["success"].append(bool(obs.status.success))
        log["done"].append(bool(env.done()))

    def apply(a, b, measurement, ratio):
        # The pending step has one fewer completed response than logged requests.
        return np.zeros_like(a) if len(records) < start else inverse(theta, b-a, ratio)

    def step(command):
        nonlocal obs, theta, local_input
        t = obs.tick
        if t == SWITCH:
            stack.enter_context(mechanics(env.arm, truth))
        log["request"].append(command.copy())
        obs = env.step(command[:12], float(command[12]))
        require(len(records) == t+1, "The inverse kinematics call skipped a servo ramp.")
        observe()
        if fresh and obs.tick == start:
            require(len(records) == start and all(not r[2].any() for r in records),
                    "The calibration movement contains an edit.")
            theta, local_input = estimate(row["method"], np.stack(log["joint"][SWITCH:]),
                                          np.stack(log["observed"][SWITCH:]), noise, row["noise_seed"], networks)

    observe()
    with ExitStack() as stack:
        records = stack.enter_context(controller(env.arm, policy=apply))
        prefix = ""
        while obs.tick < stop:
            if time.time() >= end:
                return None
            k, first = len(log["steps"]), obs.tick
            seed, t0 = row["seed"] + k, time.monotonic()
            inputs = hist.obs_dict()
            fingerprint = observation_hash(inputs, env.prompt, seed)
            expected = array_hash(prefix, fingerprint)
            if k < len(saved):
                require(saved[k][0] == expected, "An interrupted policy call received different observations.")
            if observations:
                observation_keys.append(sorted(inputs))
                for j, name in enumerate(sorted(inputs)):
                    array = np.asarray(inputs[name])
                    require(array.dtype != object, "An observation is missing numeric data.")
                    raw[f"obs_{k:03d}_{j}"] = array.copy()
            log["images"].append(frame(hist.latest))
            prefix, latent, proposal, depth, cached = cached_call(session, inputs, seed, prefix, memo)
            require(prefix == expected and depth == min(k, 1) and session.state.chunk_index == k+1
                    and proposal.shape == (24 if k else 21, 13), "Inconsistent native sampler history.")
            sampled = time.monotonic()
            for command in proposal:
                if obs.tick >= stop:
                    break
                step(command)
                if obs.status.success:
                    stop = min(stop, obs.tick + EXTRA)
            stamp = array_hash(proposal, latent, *log["qpos"][first:], *log["qvel"][first:],
                               *log["joint"][first:], *[r[2] for r in records[first:]])
            if k < len(saved):
                require(saved[k][1] == stamp, "The interrupted physical trajectory changed.")
            log["steps"].append((first, obs.tick-first, depth, seed))
            log["prefix"].append(prefix)
            log["inputs"].append(fingerprint)
            log["latent"].append(latent)
            log["proposal"].append(proposal.copy())
            log["checks"].append(stamp)
            log["timing"].append((sampled-t0, time.monotonic()-sampled, int(cached)))
            if checkpoint is not None and len(log["steps"]) > len(saved):
                save_rollout(checkpoint, identity, _packed({key: log[key] for key in CACHE_KEYS}))
            print("Branch", row["index"], "call", k, "tick", obs.tick, "cached", int(cached),
                  "seconds", round(sampled-t0, 2), flush=True)
        require(len(log["steps"]) >= len(saved) and stop >= SWITCH + WINDOW, "Incomplete intervention window.")
        summary = env.summary()
        hit = -1 if summary["success_tick"] is None else int(summary["success_tick"])
        require(stop == summary["ticks"] == obs.tick and summary["success"] == (hit >= 0)
                and not summary["bad_rows"] and stop == min(env.max_ticks, hit+EXTRA if hit >= 0 else env.max_ticks),
                "The official deadline or first hit changed.")
        last = log["request"][-1]
        for _ in range(EXTRA):
            step(last)
        after = env.summary()
        require(after["ticks"] == stop+EXTRA and not after["bad_rows"] and
                (hit < 0 or after["success_tick"] == hit), "Follow-up changed the original hit or clock.")
    data = _packed(log)
    a, b, edits, before, observed, limited = map(np.stack, zip(*records, strict=True))
    for actual, expected in ((a, data["joint"][:-1]), (b, data["joint"][1:]),
                             (before, data["observed"][:-1]), (observed, data["observed"][1:]),
                             (data["request"][:stop], data["proposal"][:stop])):
        np.testing.assert_array_equal(actual, expected)
    data.update(raw, edit=edits, limited=limited, issued=np.stack((a+edits, b+edits), axis=1),
                theta=theta, truth=truth, local_input=local_input, ratio=env.arm.kv_over_kp.copy(),
                size=env.model.geom_size[list(geometry)].copy(), objects=np.asarray(names))
    require(all(np.isfinite(z).all() for z in data.values() if np.issubdtype(z.dtype, np.number))
            and not edits[:start].any(), "Invalid measurement or premature joint edit.")
    changed = np.flatnonzero(edits.any(1))
    later = -1 if hit >= 0 or after["success_tick"] is None else int(after["success_tick"])
    condition = data["conditions"]
    meta = dict(identity, scene=row["scene"], task=row["task"], seed=row["seed"], machine=row["machine"],
                method=row["method"], noise=noise, noise_seed=row["noise_seed"], deadline=int(env.max_ticks),
                stop=stop, shift=SWITCH, active_from=start, extra=EXTRA, hit=hit, late=hit >= 0 and hit+EXTRA > stop,
                confirmed=bool(hit >= 0 and condition[hit+EXTRA]),
                continuous=bool(hit >= 0 and condition[hit:hit+EXTRA+1].all()), extension_first_hit_tick=later,
                summary=summary, after=after, contact_checks=contact_checks, observation_keys=observation_keys,
                first_change=int(changed[0]) if len(changed) else None, duration=time.monotonic()-began,
                job=os.environ.get("SLURM_JOB_ID"), substeps=int(env.arm.substeps))
    return meta, data


@contextmanager
def _runtime(root, rows, cfg, backend, threads, render_threads):
    """Select the renderer before importing MuJoCo. Each process owns one policy."""
    if backend == "cpu":
        from cpu_live_device import cpu_loading
        with cpu_loading(root, threads, render_threads) as load:
            yield "CPU", load, None
        return
    from praxis_sim import gl
    gl.prepare(backend="egl", cache_dir=Path(os.environ["XDG_CACHE_HOME"]))
    import torch
    import praxis_device as device
    torch.set_num_threads(1)
    torch.manual_seed(81792)
    with ExitStack() as scope:
        scope.enter_context(torch.inference_mode())
        platform = torch.cuda.get_device_name(0)
        state = None
        if backend == "a6000":
            from single_device import single_loading
            from placement_loop import environment
            require(platform == "NVIDIA RTX A6000", "Select the RTX A6000 backend on its designated device.")
            prompts = []
            for task in dict.fromkeys(r["task"] for r in rows):
                with environment(cfg, task, render=False) as env:
                    for scene in dict.fromkeys(r["scene"] for r in rows if r["task"] == task):
                        env.reset(scene)
                        prompts.append(env.prompt)
            state = scope.enter_context(single_loading(prompts))
        device.verify()
        yield platform, device.load, state


def _match(row, meta, data, protocol, platform, memo, anchors):
    require(meta["protocol"] == protocol and meta["platform"] == platform
            and all(meta[key] == row[key] for key in ("scene", "task", "method", "machine", "index", "seed", "noise_seed")),
            "Branch identity differs from the sealed plan.")
    _seed(data, memo)
    np.testing.assert_array_equal(data["truth"], machines("test")[row["machine"]])
    if row["theta"] is not None:
        np.testing.assert_array_equal(data["theta"], row["theta"])
    require(len(data["request"]) == meta["stop"] + EXTRA == len(data["joint"])-1
            and len(data["steps"]) >= 2, "An archived branch ended prematurely.")
    key = group(row)
    common = array_hash(meta["initial"], meta["prompt"], meta["renderer"], data["qpos"][:SWITCH+1],
                        data["qvel"][:SWITCH+1], data["joint"][:SWITCH+1], data["observed"][:SWITCH+1],
                        data["images"][:2], data["inputs"][:2], data["latent"][:2], data["proposal"][:45])
    require(anchors.setdefault(key, common) == common, "Paired branches differ before the servo intervention.")
    if row["method"] in (*LOCAL, "original"):
        end = SWITCH + WINDOW
        local = array_hash(data["qpos"][:end+1], data["qvel"][:end+1], data["joint"][:end+1],
                           data["observed"][:end+1], data["request"][:end])
        require(anchors.setdefault((*key, row["machine"]), local) == local, "Calibration movements differ.")
    return common


def _read(path):
    return json.loads(path.read_text())


def _plan(out, plan):
    path = out / "plan.json"
    if path.exists():
        require(_read(path) == plan, "The schedule, device, estimator or collector changed.")
    else:
        require(all(p.name in ("run.lock", "plan.partial") for p in out.iterdir()),
                "Use a separate output directory for each run and shard.")
        write_json(path, plan)
    protocol = sha(path)
    previous = out / ("complete.json" if (out / "complete.json").exists() else "progress.json")
    previous_rows = []
    if previous.exists():
        progress = _read(previous)
        previous_rows = progress["rows"]
        require(progress["protocol"] == protocol and len(previous_rows) <= len(plan["rows"])
                and (previous.name != "complete.json" or len(previous_rows) == len(plan["rows"])),
                "A previous run references another plan.")
        for original, row in zip(plan["rows"], previous_rows):
            require(all(row[k] == v for k, v in original.items()) and sha(out / row["file"]) == row["sha"],
                    "An archived result changed.")
    valid = {row["file"] for row in plan["rows"][:len(previous_rows)+1]}
    require(all(file.name in valid and not file.is_symlink() for file in out.glob("*.npz")),
            "Unexpected trajectory in the output directory.")
    return protocol, len(previous_rows)


def _collect(root, out, plan, load, models, end):
    from placement_loop import environment
    protocol, completed = _plan(out, plan)
    result = dict(format=FORMAT, protocol=protocol, backend=plan["backend"], platform=plan["platform"], rows=[])
    (out / "state").mkdir(exist_ok=True)
    anchors, banks = {}, {}
    pipe = networks = None
    for order, row in enumerate(plan["rows"]):
        path = out / row["file"]
        checkpoint = out / "state" / row["file"]
        memo = banks.setdefault(group(row), {})
        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                meta = json.loads(str(z["metadata"]))
                data = {k: z[k] for k in z.files if k != "metadata" and not k.startswith("obs_")}
            if order >= completed:
                require(checkpoint.is_file(), "A branch lacks its progress record and checkpoint.")
                with np.load(checkpoint, allow_pickle=False) as pending:
                    require(json.loads(str(pending["metadata"]))["protocol"] == protocol, "Checkpoint plan changed.")
                    for key in CACHE_KEYS:
                        np.testing.assert_array_equal(data[key], pending[key])
        else:
            if time.time() >= end:
                return None
            if pipe is None:
                pipe, cfg = load(root)
                if plan["models"] is not None:
                    import joint_model
                    import torch
                    with torch.random.fork_rng(devices=[]):
                        networks = joint_model.load(models, "gru")
            with environment(cfg, row["task"]) as sim:
                value = episode(sim, pipe, row, memo, protocol, platform=plan["platform"],
                                noise=plan["noise"], networks=networks, checkpoint=checkpoint,
                                end=end, observations=plan["observations"])
            if value is None:
                return None
            meta, data = value
        common = _match(row, meta, data, protocol, plan["platform"], memo, anchors)
        if not path.exists():
            save_rollout(path, meta, data)
        result["rows"].append(dict(row, sha=sha(path), prefix21=common, job=meta["job"], calls=len(data["steps"])))
        if order >= completed:
            write_json(out / "progress.json", result)
        checkpoint.unlink(missing_ok=True)
        del data
    require(programs(plan["backend"]) == plan["programs"], "A collector dependency changed mid-run.")
    if (out / "complete.json").exists():
        require(result == _read(out / "complete.json"), "Completed metadata changed.")
    else:
        write_json(out / "complete.json", result)
    (out / "progress.json").unlink(missing_ok=True)
    if not any((out / "state").iterdir()):
        (out / "state").rmdir()
    return result


def run(root, schedule_file, output, *, backend="cpu", threads=40, render_threads=4, models=None,
        part=0, total=1, noise=.001, stop=180., observations=False):
    require(__debug__ and backend in BACKENDS, "Enable assertions and select a supported backend.")
    require(np.isfinite(noise) and noise >= 0. and np.isfinite(stop) and stop >= 0., "Invalid noise or stop margin.")
    root, schedule_file, out = map(Path, (root, schedule_file, output))
    if out.parent == Path("."):
        out = root / "runs" / out
    require(not out.is_symlink(), "Use a separate output directory.")
    settings = root / "runs/option-b-capture-v2/settings.json"
    require(sha(settings) == SETTINGS_SHA, "Expected the original simulator and policy settings.")
    cfg = _read(settings)["config"]
    rows = schedule(schedule_file, part, total)
    model_hash = None
    if any(row["method"] == "local_gru" for row in rows):
        require(models is not None, "Supply --models for the local GRU.")
        models = Path(models)
        model_hash = sha(models / "complete.json")
    end = float(os.environ.get("SLURM_JOB_END_TIME", "inf")) - stop
    with output_lock(out), _runtime(root, rows, cfg, backend, threads, render_threads) as (platform, load, state):
        import mujoco
        import torch
        plan = dict(format=FORMAT, schedule=sha(schedule_file), programs=programs(backend),
                    models=model_hash, settings=SETTINGS_SHA, part=part, total=total, rows=rows,
                    backend=backend, platform=platform, noise=noise, observations=observations,
                    threads=threads if backend == "cpu" else 1, render_threads=render_threads if backend == "cpu" else None,
                    versions=dict(python=sys.version.split()[0], torch=str(torch.__version__),
                                  cuda=torch.version.cuda, numpy=np.__version__, mujoco=mujoco.__version__),
                    machines=machines("test").tolist(), switch=SWITCH, window=WINDOW, extra=EXTRA)
        try:
            return _collect(root, out, plan, load, models, end)
        finally:
            if state is not None and state.slot is not None:
                state.report.update(traffic=state.slot.traffic(), peak_allocated=torch.cuda.max_memory_allocated())
                write_json(out / ("device-" + os.environ.get("SLURM_JOB_ID", "local") + ".json"), state.report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "schedule_file", "output"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--backend", choices=BACKENDS, default="cpu")
    cli.add_argument("--threads", type=int, default=40)
    cli.add_argument("--render-threads", type=int, default=4)
    cli.add_argument("--models", type=Path)
    cli.add_argument("--part", type=int, default=0)
    cli.add_argument("--total", type=int, default=1)
    cli.add_argument("--noise", type=float, default=.001)
    cli.add_argument("--stop", type=float, default=180., help="Reserve these seconds before the job ends.")
    cli.add_argument("--observations", action="store_true", help="Save every exact policy input alongside camera previews.")
    raise SystemExit(0 if run(**vars(cli.parse_args())) is not None else 75)
