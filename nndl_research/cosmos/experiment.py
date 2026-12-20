"""Run the source-only Cosmos correction pilot and preassigned paired LIBERO tests."""

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .simulator import CHUNK, RESET_SEED, SETTLE, TASKS, LiberoSimulator, digest, init_libero_environment

SOURCES = {"both": ("pickup", "push"), "pickup": ("pickup",), "push": ("push",)}
METRICS = ("loss", "latent_mse", "proprio_mse")
COMPARISON = {
    "scene_key": ["task", "index", "initial_sha256"],
    "repeated_measures": (
        "Adapter seeds and training regimes reuse the same test starts and frozen rollout. "
        "Count each task and initial state once when combining runs."
    ),
    "forecasts": (
        "Each policy executes its own commands. Both policies receive the same first observation. "
        "Later observations can differ."
    ),
    "matched_means": (
        "The frozen and corrected means use the same complete 16-command intervals in each scene. "
        "Each eligible scene has equal weight. Deltas subtract frozen error from corrected error."
    ),
    "full_rollout": (
        "Each policy contributes all its complete intervals. Scene counts can differ by policy. "
        "Success rates include every paired scene."
    ),
}


@dataclass(frozen=True)
class Plan:
    train_scenes: int = 20
    validation_scenes: int = 5
    test_scenes: int = 25
    max_updates: int = 128
    seeds: tuple = (0, 1, 2)
    regimes: tuple = tuple(SOURCES)
    sampling_seed: int = 195
    num_steps: int = 5
    learning_rate: float = 1e-4

    def allocation(self, states):
        if min(self.train_scenes, self.validation_scenes, self.test_scenes, self.max_updates) <= 0:
            raise ValueError("Each split and the update cap must be positive")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds) or min(*self.seeds, self.sampling_seed) < 0:
            raise ValueError("Use distinct nonnegative training seeds and a nonnegative sampling seed")
        if not self.regimes or len(set(self.regimes)) != len(self.regimes) or not set(self.regimes) <= SOURCES.keys():
            raise ValueError("Choose distinct regimes from both, pickup and push")
        if self.max_updates < max(len(SOURCES[r]) for r in self.regimes):
            raise ValueError("Each source needs at least one training update")
        if self.num_steps < 1 or self.num_steps == 2 or not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Use a positive learning rate and either one or at least three denoising steps")
        start = self.train_scenes + self.validation_scenes
        stop = start + self.test_scenes
        assignments, used = {}, set()
        for name in TASKS:
            if len(states[name]) < stop:
                raise ValueError(f"{name} requires {stop} native starts, found {len(states[name])}")
            splits = {"test": range(start, stop)}
            if name != "drawer":
                splits.update(train=range(self.train_scenes), validation=range(self.train_scenes, start))
            assignments[name] = {}
            for split, indices in splits.items():
                rows = []
                for index in indices:
                    state = np.asarray(states[name][index], dtype="<f8")
                    key = digest(state)
                    if state.ndim != 1 or not np.isfinite(state).all() or key in used:
                        raise ValueError(f"Invalid or duplicate native initial state {name}/{index}")
                    used.add(key)
                    rows.append({"index": index, "sha256": key})
                assignments[name][split] = rows
        return assignments


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def locked_json(path, value):
    if path.exists():
        if read(path) != json.loads(json.dumps(value)):
            raise ValueError(f"Existing allocation or checkpoint differs at {path}")
    else:
        write_json(path, value)


def scalar_metrics(metrics):
    values = {key: float(value) for key, value in metrics.items()}
    if not all(np.isfinite(list(values.values()))):
        raise ValueError("The backend returned a nonfinite metric")
    return values


def means(rows):
    return {key: float(np.mean([r[key] for r in rows])) for key in METRICS} if rows else None


def save_checkpoint(backend, path):
    tmp = path.with_suffix(".tmp.pt")
    backend.save(tmp)
    tmp.replace(path)


def checksum(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            result.update(block)
    return result.hexdigest()


@contextmanager
def movie(path, shape, fps):
    """Encode the recorded RGB samples at the declared rate without an audio stream."""
    binary = shutil.which("ffmpeg")
    if binary is None:
        from imageio_ffmpeg import get_ffmpeg_exe
        binary = get_ffmpeg_exe()
    height, width = shape
    cmd = [binary, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
           "-threads", "2", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        def append(frame):
            rgb = np.asarray(frame)
            if rgb.shape != (height, width, 3) or rgb.dtype != np.uint8:
                raise ValueError("The recorded RGB frame has an unexpected shape or dtype")
            proc.stdin.write(rgb.tobytes())
        try:
            yield append
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"FFmpeg could not encode {path}")


def panel(base, corrected, step):
    """Pair both forecasts with their own executed endpoints in the model's camera crop."""
    w, h = 512, 256
    result = Image.new("RGB", (w * 2, 2 * (h + 36)), "#17212b")
    draw = ImageDraw.Draw(result)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    for row, (arm, data) in enumerate((("Frozen", base), ("Corrected", corrected))):
        for col, stem in enumerate(("future", "target")):
            x, y = col * w, row * (h + 36)
            label = "forecast" if not col else "execution"
            draw.text((x + 8, y + 7), f"{arm} {label} at step {step}    |    Main and wrist", font=font, fill="white")
            for i, name in enumerate(("main", "wrist")):
                image = Image.fromarray(data[f"{stem}_{name}"])
                result.paste(image.resize((w // 2, h)), (x + i * w // 2, y + 36))
    return result


def paired_report(base_dir, corrected_dir):
    base, corrected = [read(d / "episode.json") for d in (base_dir, corrected_dir)]
    for key in ("task", "index", "sampling_seed", "initial_sha256", "settled_sha256", "observation_sha256"):
        if base[key] != corrected[key]:
            raise ValueError(f"Unmatched rollout starts: {key}")
    out = corrected_dir / "pair.json"
    if out.exists():
        return read(out)
    n = min(base["complete_chunks"], corrected["complete_chunks"])
    deltas, differences, frozen_rows, corrected_rows = [], [], [], []
    if n:
        with movie(corrected_dir / "paired_endpoints.mp4", (584, 1024), fps=2) as append:
            for i in range(n):
                record = f"chunk_{i:03d}/record.json"
                frozen_row = read(base_dir / record)["metrics"]
                adjusted_row = read(corrected_dir / record)["metrics"]
                frozen_rows.append(frozen_row)
                corrected_rows.append(adjusted_row)
                differences.append({key: adjusted_row[key] - frozen_row[key] for key in METRICS})
                filename = f"chunk_{i:03d}/arrays.npz"
                with np.load(base_dir / filename) as a, np.load(corrected_dir / filename) as b:
                    for arm in (a, b):
                        if not np.array_equal(arm["executed_actions"], arm["actions"]):
                            raise ValueError(f"Incomplete command sequence in matched interval {i}")
                    frame = panel(a, b, (i + 1) * CHUNK)
                    append(frame)
                    if i == 0:
                        frame.save(corrected_dir / "paired_first_endpoint.png")
                    deltas.append(float(np.abs(a["actions"] - b["actions"]).mean()))
    sb, sc = base["success"], corrected["success"]
    result = dict(task=base["task"], index=base["index"], frozen_success=sb, corrected_success=sc,
                  initial_sha256=base["initial_sha256"], sampling_seed=base["sampling_seed"],
                  success_delta=int(sc) - int(sb), matched_full_chunks=n, command_mae_by_chunk=deltas,
                  matched_metric_delta=means(differences),
                  frozen_metrics=means(frozen_rows), corrected_metrics=means(corrected_rows),
                  first_chunk=dict(frozen=frozen_rows[0], corrected=corrected_rows[0],
                                   delta=differences[0]) if n else None,
                  full_rollout=dict(frozen=base["mean"], corrected=corrected["mean"],
                                    frozen_chunks=base["complete_chunks"],
                                    corrected_chunks=corrected["complete_chunks"]),
                  frozen_steps=base["steps"], corrected_steps=corrected["steps"])
    write_json(out, result)
    return result


class Pause(Exception):
    """The next call can resume from the latest completed action chunk."""


class Experiment:
    def __init__(self, root, sim, backend, plan, *, stop=lambda: False, identity=None):
        self.root = Path(root)
        self.sim = sim
        self.backend = backend
        self.plan = plan
        self.stop = stop
        self.splits = plan.allocation(sim.states)
        locked_json(self.root / "manifest.json", dict(
            plan=asdict(plan), tasks={name: asdict(task) for name, task in TASKS.items()},
            allocation=self.splits, identity=identity, reset_seed=RESET_SEED, settle_steps=SETTLE,
            comparison=COMPARISON,
            chunk_size=CHUNK, pilot="First training start of the first source",
            selection="Lowest task-balanced validation loss among halfway and final trained checkpoints",
            training="Spread each source's equal share of attempted updates across scenes and the native horizon",
            scope="LIBERO held out from correction only. The base checkpoint trained on all four suites.",
        ))

    def guard(self):
        if self.stop():
            raise Pause

    def status(self, **details):
        write_json(self.root / "status.json", details)
        print(json.dumps(details), flush=True)

    def collect(self, episode, prediction, update, path):
        start_obs = episode.observation
        result = episode.step(prediction.actions)
        endpoint = episode.observation
        arrays = dict(actions=prediction.actions, states=result.states,
                      executed_actions=prediction.actions[:len(result.frames)],
                      future_main=prediction.future_main, future_wrist=prediction.future_wrist,
                      future_proprio=prediction.future_proprio,
                      **{f"input_{k}": v for k, v in start_obs.items()},
                      **{f"actual_{k}": v for k, v in endpoint.items()})
        if not all(np.isfinite(a).all() for a in arrays.values()):
            raise ValueError("The model or simulator produced nonfinite data")
        report = dict(executed=len(result.frames), success=result.success, censored=result.reason,
                      metrics=None, update=None)
        if result.complete:
            arrays["target_wrist"], arrays["target_main"] = self.backend.prepare_images(endpoint)
            if update:
                report["update"] = scalar_metrics(self.backend.train_step(prediction.replay, endpoint))
                report["metrics"] = {key: report["update"][key] for key in METRICS}
                save_checkpoint(self.backend, path / "adapter.pt")
            else:
                report["metrics"] = scalar_metrics(self.backend.evaluate(prediction.replay, endpoint))
            if not set(METRICS) <= report["metrics"].keys():
                raise ValueError("Missing endpoint metrics")
        np.savez_compressed(path / "arrays.npz", **arrays)
        write_json(path / "record.json", report)
        return result

    def rollout(self, folder, name, index, *, corrected, updates=(), pilot=False):
        done = folder / "episode.json"
        if done.exists() and not pilot:
            return read(done)
        self.guard()
        folder.mkdir(parents=True, exist_ok=True)
        self.status(status="running", episode=str(folder.relative_to(self.root)))
        with self.sim.start(name, index) as episode, movie(folder / "execution.mp4", (256, 512), 20) as append:
            obs = episode.observation
            meta = dict(task=name, index=index, corrected=corrected, sampling_seed=self.plan.sampling_seed,
                        initial_sha256=digest(self.sim.states[name][index]), settled_sha256=digest(episode.state()),
                        observation_sha256={key: digest(value) for key, value in obs.items()})
            locked_json(folder / "start.json", meta)
            np.save(folder / "initial.npy", self.sim.states[name][index])
            records = []
            while not episode.finished:
                self.guard()
                i = len(records)
                path = folder / f"chunk_{i:03d}"
                if episode.seed_step:
                    episode.seed_step(RESET_SEED)
                if path.exists() and not pilot:
                    # Recreate the simulator controller's hidden state as well as MuJoCo's state.
                    with np.load(path / "arrays.npz") as old:
                        result = episode.step(old["actions"])
                        if not np.array_equal(result.states, old["states"]) or any(
                            not np.array_equal(value, old[f"actual_{key}"])
                            for key, value in episode.observation.items()
                        ):
                            raise RuntimeError(f"Simulator diverged while resuming {path}")
                    if i in updates and result.complete:
                        self.backend.load(path / "adapter.pt")
                else:
                    prediction = self.backend.predict(episode.observation, TASKS[name].name.replace("_", " "),
                                                      self.plan.sampling_seed, corrected=corrected)
                    with TemporaryDirectory(dir=folder) as tmp:
                        staging = Path(tmp) / "chunk"
                        staging.mkdir()
                        result = self.collect(episode, prediction, i in updates, staging)
                        if path.exists():
                            # A repeated pilot must regenerate the exact source observation and commands.
                            with np.load(path / "arrays.npz") as previous:
                                if not np.array_equal(previous["actions"], prediction.actions):
                                    raise RuntimeError("The pilot commands changed on resume")
                        else:
                            staging.rename(path)
                record = read(path / "record.json")
                if record["success"] != result.success or record["censored"] != result.reason:
                    raise RuntimeError(f"Simulator termination changed while resuming {path}")
                records.append(record)
                for frame in result.frames:
                    append(np.hstack((frame["primary_image"], frame["wrist_image"])))
                if pilot:
                    break
            metrics = [r["metrics"] for r in records if r["metrics"] is not None]
            meta.update(success=episode.success, steps=episode.steps, complete_chunks=len(metrics),
                        updates=sum(r["update"] is not None for r in records), mean=means(metrics),
                        censored=records[-1]["censored"], episode_finished=episode.finished)
            if updates:
                save_checkpoint(self.backend, folder / "trained.pt")
            if pilot:
                probe_input = prediction, episode.observation
        write_json(done, meta)
        return probe_input if pilot else meta

    def qualify(self):
        path = self.root / "pilot"
        if (path / "qualified.json").exists():
            return
        self.backend.reset(seed=self.plan.seeds[0])
        source = SOURCES[self.plan.regimes[0]][0]
        stock, _ = self.rollout(path / "stock", source, 0, corrected=False, pilot=True)
        zero, endpoint = self.rollout(path / "zero", source, 0, corrected=True, pilot=True)
        pair = paired_report(path / "stock", path / "zero")
        if pair["matched_full_chunks"] != 1:
            raise RuntimeError("The source pilot needs a complete 16-command endpoint")
        for key in ("actions", "future_main", "future_wrist", "future_proprio"):
            if not np.array_equal(getattr(stock, key), getattr(zero, key)):
                raise RuntimeError(f"The zero adapter changed {key}")
        with np.load(path / "stock/chunk_000/arrays.npz") as a, np.load(path / "zero/chunk_000/arrays.npz") as b:
            if any(not np.array_equal(a[key], b[key]) for key in a.files):
                raise RuntimeError("The zero-adapter execution differed from the stock execution")
        if hasattr(stock.replay, "latent"):
            import torch
            if any(not torch.equal(getattr(stock.replay, name), getattr(zero.replay, name))
                   for name in ("latent", "noise", "sigma")):
                raise RuntimeError("The zero adapter changed the final denoiser input or stock latent")
        self.guard()
        probe = scalar_metrics(self.backend.probe(zero.replay, endpoint))
        if (probe["frozen_base"] != 1 or probe["zero_replay_max_abs_delta"] != 0
                or min(probe[k] for k in ("grad_norm", "up_weight_norm", "action_max_abs_delta")) <= 0):
            raise RuntimeError("The pilot failed the gradient, parity, frozen-base or action-coupling check")
        self.backend.reset(seed=self.plan.seeds[0])
        write_json(path / "qualified.json", dict(task=source, index=0, zero_parity=True, probe=probe))

    def validation(self, directory, sources, *, corrected):
        scores = {}
        for name in sources:
            rows = []
            for scene in self.splits[name]["validation"]:
                index = scene["index"]
                episode = self.rollout(directory / name / str(index), name, index, corrected=corrected)
                if episode["mean"] is None:
                    raise RuntimeError("Validation has no complete endpoint for an assigned scene")
                rows.append(episode["mean"])
            scores[name] = means(rows)
        return {"by_task": scores, "mean": means(list(scores.values()))}

    def update_indices(self, name, index, sources):
        # Divide each task's cap over its starts. An early terminal may censor a scheduled update.
        task_cap = self.plan.max_updates // len(sources)
        count, extra = divmod(task_cap, self.plan.train_scenes)
        count += int(index < extra)
        full = TASKS[name].horizon // CHUNK
        count = min(count, full)
        return tuple(k * full // count for k in range(count))

    def train(self, regime, seed):
        directory = self.root / regime / f"seed_{seed}"
        choice = directory / "selection.json"
        sources = SOURCES[regime]
        if not choice.exists():
            self.backend.reset(seed=seed)
            attempts = {name: 0 for name in sources}
            completed = {name: 0 for name in sources}
            candidates = []
            halfway = (self.plan.train_scenes + 1) // 2
            for index in range(self.plan.train_scenes):
                for name in sources:
                    updates = self.update_indices(name, index, sources)
                    folder = directory / "train" / name / str(index)
                    row = self.rollout(folder, name, index, corrected=True, updates=updates)
                    if updates:
                        self.backend.load(folder / "trained.pt")
                    attempts[name] += len(updates)
                    completed[name] += row["updates"]
                if index + 1 not in (halfway, self.plan.train_scenes):
                    continue
                if not all(completed.values()):
                    raise RuntimeError("A source produced no usable training updates")
                if candidates and candidates[-1]["updates"] == completed:
                    continue
                candidate = directory / f"after_{index+1}_scenes"
                candidate.mkdir(parents=True, exist_ok=True)
                checkpoint = candidate / "adapter.pt"
                if not checkpoint.exists():
                    save_checkpoint(self.backend, checkpoint)
                self.backend.load(checkpoint)
                scores = self.validation(candidate / "validation", sources, corrected=True)
                record = dict(scores, updates=completed.copy(), attempts=attempts.copy(),
                              checkpoint=str(checkpoint.relative_to(directory)), sha256=checksum(checkpoint))
                locked_json(candidate / "scores.json", record)
                candidates.append(record)
            baseline = self.validation(self.root / "stock" / "validation", sources, corrected=False)
            best = min(candidates, key=lambda x: x["mean"]["loss"])
            write_json(choice, dict(regime=regime, seed=seed, candidates=candidates, selected=best,
                                    frozen=baseline, selected_minus_frozen=best["mean"]["loss"] - baseline["mean"]["loss"],
                                    total_updates=completed, total_attempts=attempts))
        selected = read(choice)["selected"]
        checkpoint = directory / selected["checkpoint"]
        if checksum(checkpoint) != selected["sha256"]:
            raise ValueError("The selected adapter checkpoint changed")
        self.backend.load(checkpoint)
        return directory

    def test(self, directory, regime):
        if not (directory / "selection.json").exists():
            raise RuntimeError("Seal source-only checkpoint selection before running tests")
        selection = read(directory / "selection.json")
        first = {"both": "drawer", "pickup": "push", "push": "pickup"}[regime]
        tasks = [first, *(name for name in TASKS if name != first)]
        paired = {name: [] for name in tasks}
        # Interleave tasks so that every transfer direction has early paired records.
        results = directory / "results.json"
        previous = read(results) if results.exists() else {}
        if previous.get("complete"):
            return
        recorded = sum(task["scenes"] for task in previous.get("by_task", {}).values())
        for i in range(self.plan.test_scenes):
            for name in tasks:
                index = self.splits[name]["test"][i]["index"]
                stock = self.root / "stock" / "test" / name / str(index)
                corrected = directory / "test" / name / str(index)
                self.rollout(stock, name, index, corrected=False)
                self.rollout(corrected, name, index, corrected=True)
                paired[name].append(paired_report(stock, corrected))
                if sum(map(len, paired.values())) < recorded:
                    continue
                summaries = {task: summarize(rows) for task, rows in paired.items() if rows}
                write_json(results, dict(
                    regime=regime, adapter_seed=selection["seed"], sampling_seed=self.plan.sampling_seed,
                    comparison=COMPARISON,
                    planned_per_task=self.plan.test_scenes, by_task=summaries,
                    complete=all(len(items) == self.plan.test_scenes for items in paired.values()),
                ))

    def run(self, stage):
        self.qualify()
        if stage != "pilot":
            for seed in self.plan.seeds:
                for regime in self.plan.regimes:
                    self.guard()
                    directory = self.train(regime, seed)
                    if stage == "all":
                        self.test(directory, regime)
        self.status(status="complete", stage=stage)


def summarize(rows):
    counts = {(a, b): sum((row["frozen_success"], row["corrected_success"]) == (a, b)
                          for row in rows) for a in (False, True) for b in (False, True)}
    metrics = [row for row in rows if row["matched_full_chunks"]]
    first = {key: means([row["first_chunk"][key] for row in metrics])
             for key in ("frozen", "corrected", "delta")}
    full = {}
    for key in ("frozen", "corrected"):
        available = [row["full_rollout"][key] for row in rows if row["full_rollout"][key] is not None]
        full[key] = means(available)
        full[f"{key}_scenes"] = len(available)
        full[f"{key}_chunks"] = sum(row["full_rollout"][f"{key}_chunks"] for row in rows)
    return dict(scenes=len(rows), both_success=counts[True, True], both_failure=counts[False, False],
                rescued=counts[False, True], regressed=counts[True, False],
                frozen_success_rate=float(np.mean([r["frozen_success"] for r in rows])),
                corrected_success_rate=float(np.mean([r["corrected_success"] for r in rows])),
                success_rate_delta=float(np.mean([r["success_delta"] for r in rows])),
                paired_scenes_with_metrics=len(metrics),
                matched_full_chunks=sum(row["matched_full_chunks"] for row in metrics),
                first_chunk=first, full_rollout=full,
                matched_metric_delta=means([r["matched_metric_delta"] for r in metrics]),
                frozen_mean=means([r["frozen_metrics"] for r in metrics]),
                corrected_mean=means([r["corrected_metrics"] for r in metrics]))


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--tokenizer-path", type=Path)
    parser.add_argument("--stage", choices=("pilot", "train", "all"), default="all")
    parser.add_argument("--max-seconds", type=int, default=0)
    parser.add_argument("--regimes", choices=tuple(SOURCES), nargs="+", default=tuple(SOURCES))
    parser.add_argument("--seeds", type=int, nargs="+", default=Plan.seeds)
    for field in ("train_scenes", "validation_scenes", "test_scenes", "max_updates", "sampling_seed",
                  "num_steps", "learning_rate"):
        default = getattr(Plan, field)
        parser.add_argument("--" + field.replace("_", "-"), type=type(default), default=default)
    return parser.parse_args(argv)


def main(argv=None):
    args = arguments(argv)
    if args.max_seconds < 0:
        raise ValueError("Use zero or a positive run duration")
    plan = Plan(**{k: getattr(args, k) for k in Plan.__dataclass_fields__})
    started = time.monotonic()
    halted = False

    def pause(*_):
        nonlocal halted
        halted = True

    def stop():
        return halted or (args.max_seconds > 0 and time.monotonic() - started >= args.max_seconds)

    for event in (signal.SIGTERM, signal.SIGUSR1, signal.SIGINT):
        signal.signal(event, pause)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = root / "status.json"
        try:
            write_json(status, dict(status="initializing", stage=args.stage))
            init_libero_environment()
            from .backend import CosmosBackend

            sim = LiberoSimulator()
            plan.allocation(sim.states)
            directory = args.checkpoint_dir.resolve()
            tokenizer = args.tokenizer_path or Path(os.environ.get("COSMOS_TOKENIZER_PATH",
                                                                  directory / "tokenizer/tokenizer.pth"))
            files = [directory / name for name in ("Cosmos-Policy-LIBERO-Predict2-2B.pt",
                                                   "libero_dataset_statistics.json", "libero_t5_embeddings.pkl")]
            identity = {"inputs": {p.name: checksum(p) for p in [*files, tokenizer]},
                        "code": {p.name: checksum(p) for p in Path(__file__).parent.glob("*.py")}}
            if stop():
                raise Pause
            backend = CosmosBackend(directory, num_steps=plan.num_steps, seed=plan.seeds[0],
                                    learning_rate=plan.learning_rate, tokenizer_path=tokenizer)
            Experiment(root, sim, backend, plan, stop=stop, identity=identity).run(args.stage)
        except Pause:
            write_json(status, dict(status="paused", stage=args.stage))
            raise SystemExit(75)
        except Exception as exc:
            write_json(status, dict(status="failed", stage=args.stage, error=type(exc).__name__))
            raise
