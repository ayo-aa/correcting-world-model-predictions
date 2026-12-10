"""Qualified source-only, first-call Praxis collection, recovery and replay."""
from dataclasses import asdict
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch

from .collection import NativePair, PolicyFailure, PraxisTile, collect_decision
from .correction.native import GRADIENT_PROFILE, capture_gradient_profile, verify_native_sources
from .correction.record_replay import (FORMAT, NativeRecordReplay, audit_sampling, capture_call_arrays,
                                       capture_model_context, file_sha256)
from .data import Record, SOURCES, load_record, save_record, validate_record
from .experiment import _json, _record_digest, _sync_tree, check_plan


CHECKS = {
    "phase": ("native_tick_alignment",),
    "tracker": ("translation", "disappearance", "distractor", "finite_image_gradients", "annotation_agreement"),
    "replay": ("scene_replay", "native_sampling_parity"),
}
PROFILE = GRADIENT_PROFILE
AUTOMATIC_STUDY = "autonomous_initial"
AUTOMATIC_RECEIPT = "source-machine-verification-v1"


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _weights(path):
    path = Path(path)
    if path.is_file():
        return file_sha256(path)
    files = sorted(p for p in path.rglob("*") if p.is_file())
    _check(files, f"Missing model files at {path}")
    return _digest([(str(p.relative_to(path)), file_sha256(p)) for p in files])


def qualification_binding(plan, *, execution=None, asset_hashes=None, development=False):
    """Hash the source boundary, serving settings, scene implementation and weight files."""
    check_plan(plan)
    b = plan["native_backend"]
    _check(b["scene_scheme"] in {"legacy", "source-v1"} and b["fixture_variant"] in {"standard", "wide"}
           and b["forecast_phase"] in {"pre", "post"}, "Invalid native scene or phase")
    _check(type(b["tracker_iterations"]) is int and b["tracker_iterations"] > 0
           and type(b["tracker_support_grid"]) is int and b["tracker_support_grid"] >= 0, "Invalid tracker settings")
    for group in [*plan["batches"], plan["validation"]]:
        for start in group:
            if "query_xy_px" in start or b.get("query_method") != "visible-preaction-center":
                xy = np.asarray(start.get("query_xy_px"), dtype=float)
                _check(xy.shape == (2,) and np.isfinite(xy).all() and (xy >= 0).all(),
                   "Declare observed tile coordinates query_xy_px for each native start")
            if b["scene_scheme"] == "source-v1":
                _check(start["family_id"] == f"{start['task']}-source-v1-{start['scene_seed']}",
                       "Source-v1 start differs from environment family")
    stock_bounds = b.get("stock_reference_limits", {})
    for key, value in stock_bounds.items():
        _check(key in ("latent_max_abs","action_max_abs","exterior_changed_rgb_values","wrist_changed_rgb_values")
               and type(value) in (int, float) and np.isfinite(value) and value >= 0,
               f"Invalid released-serving comparison limit for {key}")
    limits = b.get("qualification_limits", {})
    for names in CHECKS.values():
        for name in names:
            if development and name not in limits:
                continue
            limit = limits.get(name, {})
            _check(limit.get("op") in ("le", "ge") and type(limit.get("threshold")) in (int, float)
                   and np.isfinite(limit["threshold"]) and isinstance(limit.get("metric"), str)
                   and bool(limit["metric"]), f"Declare a finite source qualification limit for {name}")
    impl = Path(__file__).parent
    implementation = {name: file_sha256(impl / name) for name in (
        "tracking.py", "collection.py", "scene_replay.py", "correction/record_replay.py",
        "correction/native.py", "correction/distributed.py", "study_native.py", "native_backend.py", "environments/transfer.py")}
    assets = asset_hashes or {k: _weights(b[k]) for k in ("checkpoint", "vae_weights", "sim_config", "text_encoder", "tracker_checkpoint")}
    return dict(study_mode=plan.get("study_mode", "independently_reviewed"),
                machine_verification_version=AUTOMATIC_RECEIPT if plan.get("study_mode") == AUTOMATIC_STUDY else None,
                profile=PROFILE, execution=execution, stock_reference_limits=stock_bounds,
                qualification_policy_sha256=b.get("qualification_policy_sha256"),
                source_audit_per_task=b.get("source_audit_per_task", 16), query_method=b.get("query_method", "declared-pixels"),
                outcome_rules=b.get("outcome_rules", {}), source_starts=[*plan["batches"],plan["validation"]], implementation=implementation, qualification_limits=limits, regime=plan["regime"], sources=sorted(SOURCES[plan["regime"]]),
                source_id=plan["source_id"], families=plan["families"], backbone_id=plan["backbone_id"],
                tracker_revision=plan["tracker_revision"], tracker_iterations=b["tracker_iterations"],
                tracker_support_grid=b["tracker_support_grid"], tracker_sha256=assets["tracker_checkpoint"],
                checkpoint_sha256=assets["checkpoint"], text_encoder_sha256=assets["text_encoder"],
                vae_sha256=assets["vae_weights"], config_sha256=assets["sim_config"],
                overrides=b.get("overrides", []), scene_scheme=b["scene_scheme"], fixture_variant=b["fixture_variant"],
                scene_revision=b["scene_revision"], scene_code_sha256=file_sha256(Path(__file__).parent /
                  "environments/transfer.py"), forecast_phase=b["forecast_phase"], torch_version=str(torch.__version__))


def _qualifications(plan, binding):
    credentials = plan["native_backend"].get("evidence", {})
    source_families = {(s["task"], s["family_id"]) for group in [*plan["batches"], plan["validation"]]
                       for s in group}
    fingerprints = {}
    for kind, expected in CHECKS.items():
        spec = credentials.get(kind)
        _check(isinstance(spec, dict), f"Missing source qualification artifact for {kind}")
        path = Path(spec["path"])
        digest = file_sha256(path)
        _check(digest == spec["sha256"], f"Changed qualification artifact for {kind}")
        report = json.loads(path.read_text())
        _check(report.get("kind") == kind and report.get("binding_sha256") == _digest(binding),
               f"Qualification binding mismatch for {kind}")
        starts = report.get("source_starts", [])
        _check(isinstance(starts, list) and starts and
               {s["task"] for s in starts} == SOURCES[plan["regime"]] and
               all((s["task"], s["family_id"]) in source_families and s["family_id"] in plan["families"]
                   and plan["families"][s["family_id"]] in ("train", "validation") for s in starts),
               f"Qualification uses an unknown family, test family or held-out task for {kind}")
        for criterion in expected:
            row = report.get("checks", {}).get(criterion, {})
            _check(row.get("passed") is True and isinstance(row.get("criterion"), str) and row["criterion"].strip(),
                   f"Missing passing qualification decision for {criterion}")
            artifact = row.get("measurement_file", {})
            _check(isinstance(artifact.get("path"), str), f"Missing measurement file for {criterion}")
            data_path = path.parent / artifact["path"]
            _check(file_sha256(data_path) == artifact.get("sha256"), f"Changed measurements for {criterion}")
            data = json.loads(data_path.read_text())
            _check(data.get("binding_sha256") == report["binding_sha256"] and data.get("check") == criterion,
                   f"Measurement provenance differs for {criterion}")
            limit = binding["qualification_limits"][criterion]
            covered = set()
            for reading in data.get("observations", []):
                pair = (reading.get("task"), reading.get("family_id"))
                _check(pair in {(s["task"], s["family_id"]) for s in starts}, "Out-of-scope measurement")
                covered.add(pair)
                value = reading.get(limit["metric"])
                _check(type(value) in (int, float) and np.isfinite(value), f"Invalid measurement for {criterion}")
                passes = value <= limit["threshold"] if limit["op"] == "le" else value >= limit["threshold"]
                _check(passes, f"Measured {criterion} fails its declared threshold")
            _check(covered == {(s["task"], s["family_id"]) for s in starts},
                   f"Missing source measurements for {criterion}")
        fingerprints[kind] = digest
    return fingerprints


def _rng(seed):
    from praxis.sampler import ACTION_SALT, VIDEO_SALT
    return {"sampling_"+name+"_rng": torch.Generator().manual_seed(
        (seed * 1000003 + salt) & (2**63 - 1)).get_state().numpy()
            for name, salt in (("video", VIDEO_SALT), ("action", ACTION_SALT))}


class NativeBackend:
    synthetic = False
    device = "cuda"
    qualifications = frozenset({"scene_replay", "sampling_replay", "tracker_validation"})

    def __init__(self, plan, binding, evidence, runtime):
        self.plan, self.binding, self.evidence, self.runtime = plan, binding, evidence, runtime
        self.config = plan["native_backend"]
        self.source_id = plan["source_id"]
        self.store = Path(self.config["attempt_store"])

    def set_revision(self, revision):
        self.runtime.bridge.revision = revision

    def replay(self, record, adapter):
        with torch.enable_grad():
            return self.runtime.bridge(record, adapter)

    def _slot(self, attempt):
        _check(len(attempt) == 32 and all(c in "0123456789abcdef" for c in attempt), "Invalid attempt ID")
        return self.store / attempt

    def collect(self, start, attempt_id, adapter, revision, identity, split):
        slot = self._slot(attempt_id)
        slot.mkdir(parents=True, exist_ok=False)
        raw = self.runtime.capture(start, attempt_id, None if identity == "frozen" else adapter, revision, identity, split, self.evidence)
        save_record(slot / "raw", raw)
        _sync_tree(slot / "raw")
        _sync_tree(slot)
        _sync_tree(self.store)
        return self.recover(attempt_id, start, adapter, revision, identity, split)

    def verify_saved(self, path, attempt_id):
        """Check a cached record against the durable result of the actual scene and model audits."""
        slot = self._slot(attempt_id)
        receipt = json.loads((slot / "audit.json").read_text())
        _check(receipt.get("evidence") == self.evidence and receipt.get("attempt_id") == attempt_id
               and receipt.get("binding") == _digest(self.binding)
               and receipt.get("raw") == _record_digest(slot / "raw")
               and receipt.get("qualified") == _record_digest(path), "Cached native audit receipt mismatch")

    def recover(self, attempt_id, start, adapter, revision, identity, split):
        slot = self._slot(attempt_id)
        raw = slot / "raw"
        if not raw.exists():
            return None
        record = load_record(raw)
        expected = dict(attempt_id=attempt_id, start_id=start["start_id"], family_id=start["family_id"],
                        task=start["task"], split=split, sampling_seed=start["sampling_seed"], adapter_revision=identity,
                        qualification_evidence=self.evidence, tracker_revision=self.plan["tracker_revision"])
        _check(all(record.metadata.get(k) == v for k,v in expected.items()), "Reserved native attempt identity mismatch")
        _check(("query_xy_px" not in start or np.array_equal(record.arrays["query_xy_px"], start["query_xy_px"]))
               and record.metadata["scene_snapshot"]["seed"] == start["scene_seed"], "Reserved native start mismatch")
        verified = slot / "qualified"
        if (slot / "audit.json").exists():
            self.verify_saved(verified, attempt_id)
            return load_record(verified, require_replay=True)
        self.set_revision(revision)
        checked = self.runtime.audit_scene(raw)
        if checked.metadata["generation_status"] == "failed":
            # The sampler produced no valid output. Verify the saved initial generators only.
            keys = _rng(checked.metadata["sampling_seed"])
            _check(all(np.array_equal(checked.arrays[k], v) for k,v in keys.items()), "Failed-call RNG mismatch")
            m = dict(checked.metadata, sampling_status="failed_inputs_verified", sampling_state_format=FORMAT,
                     sampling_state_fields=sorted(keys),
                     sampling_verification="Verified pre-call generators for failed generation; no forecast to replay")
            m.pop("sampling_incomplete_reason", None)
            checked = validate_record(Record(m, checked.arrays), require_replay=True)
        else:
            checked = self.runtime.audit_sampling(checked, adapter)
        validate_record(checked, require_replay=True)
        if verified.exists():
            old = load_record(verified)
            _check(old.metadata == checked.metadata and old.arrays.keys() == checked.arrays.keys()
                   and all(np.array_equal(old.arrays[k], v) for k,v in checked.arrays.items()),
                   "Interrupted native qualification differs from fresh audit")
        else:
            save_record(verified, checked)
        _sync_tree(verified)
        _sync_tree(slot)
        _json(slot / "audit.json", dict(attempt_id=attempt_id, binding=_digest(self.binding), evidence=self.evidence,
                                        raw=_record_digest(raw), qualified=_record_digest(verified)))
        return checked


def _store_tracker_proxy(record, tracker, *, device):
    """Measure predicted coordinates from observed and imagined RGB; retain physical outcomes on readout failure."""
    m, a = record.metadata, record.arrays
    try:
        _check(tracker.identity == m["tracker_revision"], "Tracker identity differs from the capture")
        count = len(a["forecast_rgb"])
        if count:
            def images(frames):
                return torch.as_tensor(frames, device=device).permute(0, 3, 1, 2).float() / 255.
            with torch.no_grad():
                observed = images(a["history_exterior_rgb"][-1:])[0]
                query = torch.as_tensor(a["query_xy_px"], dtype=torch.float32, device=device)
                xy = tracker(observed, images(a["forecast_rgb"]), query).detach().float().cpu().numpy()
            _check(xy.shape == (count, 2) and np.isfinite(xy).all(), "Invalid tracker proxy coordinates")
        else:
            xy = np.empty((0, 2), dtype=np.float32)
        a["tracker_proxy_xy_px"] = xy
        m["tracker_proxy"] = dict(method="frozen-cotracker-point-v1", tracker_revision=tracker.identity,
                                  validation="independent-human-review-pending", phase=m["forecast_phase"])
    except (ValueError, RuntimeError) as exc:
        m["tracker_proxy_unavailable_reason"] = f"{type(exc).__name__}: {exc}"
    return record


class _Runtime:
    def __init__(self, plan, binding):
        from praxis.sim.config import load_config
        from praxis.sim.loop import ModelPolicy, check_model_paths, select_egl_device
        from .tracking import load_frozen_cotracker
        from .scene_replay import replay_saved_scene
        self.audit_scene = replay_saved_scene
        self.plan, self.b, self.binding = plan, plan["native_backend"], binding
        b = self.b
        # Resolve local asset paths as typed config values, including paths containing spaces.
        overrides = list(b.get("overrides", []))
        overrides += [f"model.{key}={json.dumps(str(Path(b[key]).resolve()))}"
                      for key in ("checkpoint", "vae_weights", "text_encoder")]
        overrides += ["model.device=cuda", "model.routed_precision=bf16", "model.action_cuda_graphs=false",
                      "session.exec_horizon=null", "policy.decode_video=true"]
        self.cfg = load_config(str(b["sim_config"]), overrides)
        _check(self.cfg.sampler.layout == "window_joint" and self.cfg.policy.type == "model",
               "Use single-arm window_joint model configuration")
        check_model_paths(self.cfg)
        select_egl_device(self.cfg.render.egl_device)
        os.environ.update(PRAXIS_VAE_DECODER_IMPL="reference", PRAXIS_ENCODER_ATTENTION_BACKEND="triton",
                          PRAXIS_DECODER_ATTENTION_BACKEND="triton")
        tracker = load_frozen_cotracker(b["tracker_source"], b["tracker_checkpoint"], device="cuda",
                                        iterations=b["tracker_iterations"], support_grid=b["tracker_support_grid"])
        _check(tracker.identity == plan["tracker_revision"], "Loaded tracker differs from audited tracker")
        self.policy = ModelPolicy.from_config(self.cfg, "")
        pipe = self.policy.pipe
        pipe.policy.requires_grad_(False).eval()
        pipe.vae.requires_grad_(False).eval()
        pipe.text.model.requires_grad_(False).eval()
        pipe.policy.nndl_capture_profile = PROFILE
        self.context = capture_model_context(pipe.policy, binding["vae_sha256"])
        _check(self.context["attention"] == {"encoder":"triton","decoder":"triton"}
               and self.context["policy_dtype"] == "torch.bfloat16" and pipe.vae_decoder_impl == "reference",
               "Loaded policy differs from qualified serving profile")
        self.bridge = NativeRecordReplay(pipe.policy, pipe.vae, tracker, backbone_id=plan["backbone_id"],
                                         regime=plan["regime"], revision=0, vae_sha256=binding["vae_sha256"],
                                         expected_phase=b["forecast_phase"])

    def audit_sampling(self, record, adapter):
        return audit_sampling(record, adapter, self.bridge)

    def capture(self, start, attempt, adapter, revision, identity, split, evidence):
        from praxis import single_arm
        from praxis.sim.config import to_dict
        from praxis.sim.loop import FIRST_CHUNK_ROWS
        from .environments import OutcomeRules, TransferEnv
        b = self.b
        scene_scheme = "legacy" if split == "test" and start["task"] == "drawer" else b["scene_scheme"]
        if split != "test":
            _check(start["task"] in SOURCES[self.plan["regime"]], "Held-out interaction in source capture")
        env = TransferEnv(start["task"], start["scene_seed"], render=True, scene_scheme=scene_scheme,
                          fixture_variant=b["fixture_variant"], rules=OutcomeRules(**b.get("outcome_rules", {})))
        try:
            self.policy.prompt = env.prompt
            # A fresh first-call session uses the explicitly allocated sampler seed.
            c = self.cfg.session
            session = self.policy.pipe.session(prompt=env.prompt, seed=start["sampling_seed"],
                  max_context_chunks=c.max_context_chunks, control_mode=c.control_mode, exec_horizon=None)
            session.ctx_cache = session.overlap_expert = session.pair_cfg = False
            _check(session.memo is None and not session.skip_last_video, "Require full uncached native video")
            h, full_w = self.policy.canvas_hw
            tol = session.state.aspect_tol
            tile = PraxisTile(h, full_w//2, single_arm.ASPECT_TOL if tol is None else tol, session.state.antialias)

            if b.get("query_method") == "visible-preaction-center":
                obs = env.observe()
                _check(obs["executed_visible"], "The allocated pre-action target landmark is occluded")
                xy = (tile.transform(obs["exterior"].shape[:2]) @ np.r_[obs["target_xy_px"], 1.])[:2]
                if "query_xy_px" in start:
                    _check(np.array_equal(xy, start["query_xy_px"]), "Pre-action query differs from allocation")
            else:
                xy = np.asarray(start["query_xy_px"])
            _check(np.all(xy >= 0) and np.all(xy <= [full_w//2 - 1, h - 1]), "Query lies outside the tracker pixel centers")
            comparison = {}

            def generate(history):
                if adapter is None and (revision != 0 or identity != "frozen"):
                    raise ValueError("Unmodified generation requires the frozen revision-zero identity")
                initial = revision == 0 and adapter is not None
                if initial:
                    _check(all(torch.count_nonzero(p).item() == 0 for p in adapter.up.parameters()),
                           "Revision zero requires an exactly zero-output corrector")
                result, decoded, stock = capture_gradient_profile(session, history, None if initial else adapter)
                if stock is not None:
                    comparison.update(stock)
                canvas = decoded.permute(0,2,3,1).contiguous().cpu().numpy()
                try:
                    pose, grip = single_arm.wire_to_arrays(result.commands)
                except (KeyError, TypeError, ValueError) as error:
                    raise PolicyFailure(f"Invalid native wire commands: {error}") from error
                arrays, dtypes = capture_call_arrays(session, result)
                return NativePair(canvas, pose, grip.reshape(-1), int(result.seed), arrays, dtypes)

            config = to_dict(self.cfg)
            config["session"]["seed"] = start["sampling_seed"]
            m = dict(attempt_id=attempt, start_id=start["start_id"], family_id=start["family_id"],
                     sampling_seed=start["sampling_seed"], split=split, native_horizon=FIRST_CHUNK_ROWS,
                     base_checkpoint=self.plan["backbone_id"], adapter_revision=identity, scene_revision=b["scene_revision"],
                     tracker_revision=self.plan["tracker_revision"], scene_scheme=scene_scheme,
                     baseline_profile=PROFILE, query_method=b.get("query_method","declared-pixels"), fixture_variant=b["fixture_variant"], native_replay=self.context, native_sampler=asdict(session.sampler),
                     phase_validation=evidence["phase"], qualification_evidence=evidence, forecast_phase=b["forecast_phase"],
                     preprocessing_revision="praxis-2042edf6-native-tile", sampler_settings={
                        **{k:config[k] for k in ("model","sampler","session")}, "decoder_impl":"reference",
                        "ctx_cache":False, "overlap_expert":False, "pair_cfg":False, "collection_context":PROFILE,
                        "torch_version":str(torch.__version__)})
            record = collect_decision(env, generate, tile, m, query_xy_px=xy,
                                      sampling_arrays=_rng(start["sampling_seed"]))
            if comparison:
                record.metadata["frozen_native_reference"] = comparison
            if self.plan.get("study_mode") == AUTOMATIC_STUDY:
                record.metadata.update(study_mode=AUTOMATIC_STUDY, measurement_version=AUTOMATIC_RECEIPT,
                                       tracker_proxy_validity="independent-human-review-pending",
                                       outcome_measurement="simulator-task-predicate")
                if split == "test":
                    _store_tracker_proxy(record, self.bridge.tracker, device="cuda:0")
            return record
        finally:
            env.close()


def load_placed_runtime(plan, assets):
    """Load frozen Praxis with a checkpointed primary GPU and sharded FFNs on larger allocations."""
    from .correction.distributed import sharded_policy_loading
    verify_native_sources()
    count = torch.cuda.device_count()
    _check(count in (1, 2, 4), f"Native execution requires one, two or four GPUs. Found {count}")
    devices = [f"cuda:{index}" for index in range(count)]
    drivers = set(subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).strip().splitlines())
    _check(len(drivers) == 1 and all(drivers), "Unable to identify one NVIDIA driver version")
    with sharded_policy_loading(devices):
        runtime = _Runtime(plan, {"vae_sha256": assets["vae_weights"]})
    placement = runtime.context["placement"]
    _check(placement["world_size"] == count and all(placement["policy_bytes_per_device"]),
           "Frozen policy placement differs from the allocated GPUs")
    execution = dict(placement=placement, cuda=torch.version.cuda, driver=drivers.pop(),
                     cudnn=torch.backends.cudnn.version(), gpu_count=count,
                     memory_bytes=[torch.cuda.get_device_properties(d).total_memory for d in devices])
    return runtime, execution


def make_backend(plan):
    """Load the exact execution topology and verify its source qualification before collecting."""
    b = plan["native_backend"]
    assets = {k: _weights(b[k]) for k in ("checkpoint", "vae_weights", "sim_config", "text_encoder", "tracker_checkpoint")}
    runtime, execution = load_placed_runtime(plan, assets)
    binding = qualification_binding(plan, execution=execution, asset_hashes=assets)
    evidence = _qualifications(plan, binding)
    return NativeBackend(plan, binding, evidence, runtime)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Inspect native qualification provenance.")
    parser.add_argument("plan", type=Path)
    parser.add_argument("--load-runtime", action="store_true",
                        help="Include the actual GPU placement and driver required for qualification.")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    execution = None
    if args.load_runtime:
        b = plan["native_backend"]
        _, execution = load_placed_runtime(plan, {"vae_weights": file_sha256(b["vae_weights"])})
    binding = qualification_binding(plan, execution=execution)
    print(json.dumps(dict(binding=binding, binding_sha256=_digest(binding)), indent=2))
