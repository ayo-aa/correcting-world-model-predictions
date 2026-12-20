"""Resumable LP source-development pilot; readout and frame convention are provisional."""
import hashlib
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
import uuid

import numpy as np
import torch

from .collection import PraxisTile
from .correction import ResidualCorrector, load_adapter, save_adapter, train_fresh_batch
from .correction.native import verify_native_sources
from .correction.record_replay import file_sha256
from .data import load_record, save_record
from .experiment import _json, _lock, _publish, _sync_tree
from .native_backend import _Runtime, _weights


LABEL = "Engineering source-development pilot with provisional center supervision"


class Pause(Exception):
    """A scheduler signal or elapsed-time limit requested a safe stage boundary."""


class NativeEngine:
    def __init__(self, cfg):
        verify_native_sources()
        count = torch.cuda.device_count()
        if count not in (1,2,4):
            raise ValueError(f"Expected one, two or four visible CUDA devices; found {count}")
        self.devices = [f"cuda:{i}" for i in range(count)]
        self.device = self.devices[0]
        from .correction.distributed import sharded_policy_loading
        # On two 48 GiB cards the primary also decodes video and runs CoTracker.
        # Allow for the resident assets plus workspace when assigning frozen FFNs.
        split = count == 2
        placement = sharded_policy_loading(self.devices, primary_reserve=(18 if split else 6) * 1024 ** 3)
        spec = json.loads(Path(__file__).with_name("tracker_spec.json").read_text())
        tracker_id = "cotracker3:" + hashlib.sha256(json.dumps(dict(source=spec["source_commit"],
                      weights=spec["checkpoint_sha256"], iterations=6, support_grid=6,
                      wrapper="prequery-float-v1"),sort_keys=True).encode()).hexdigest()
        self.backbone_id = _weights(cfg["checkpoint"])
        b = dict(cfg, tracker_iterations=6, tracker_support_grid=6, scene_scheme="source-v1",
                 fixture_variant="standard", scene_revision=file_sha256(Path(__file__).parent/"environments/transfer.py"))
        plan = dict(native_backend=b, regime="LP", backbone_id=self.backbone_id, tracker_revision=tracker_id)
        with placement:
            self.runtime = _Runtime(plan, dict(vae_sha256=file_sha256(cfg["vae_weights"])))
        self.bridge = self.runtime.bridge
        self.feature_dim = self.runtime.context["feature_dim"]
        self.cfg = cfg
        pipe = self.runtime.policy.pipe
        if count in (1, 2):
            pipe.vae.nndl_checkpoint_decoder = True
            # A single 95 GiB RTX card can hold more decoder activations.
            # Each source contributes a separate backward call and frees its graph.
            large_card = count == 1 and torch.cuda.get_device_properties(0).total_memory >= 94 * 1024**3
            pipe.vae.nndl_decoder_device_bytes = 14 * 1024**3 if large_card else 0
            pipe.policy.nndl_placement["decoder_memory"] = (
                "checkpoint-causal-residuals-14GiB-v1" if large_card
                else "checkpoint-causal-residuals-cpu-v1"
            )
            _progress("decoder_memory", method=pipe.policy.nndl_placement["decoder_memory"])
        pipe.text.model.requires_grad_(False).eval()
        self.frozen = (pipe.policy, pipe.vae, pipe.text.model, self.bridge.tracker)
        self.versions = [(p,p._version) for module in self.frozen for p in module.parameters()]
        self.model_identity = dict(backbone=self.backbone_id, vae=self.runtime.context["vae_sha256"],
               tracker=tracker_id, text_encoder=_weights(cfg["text_encoder"]), runtime=self.runtime.context,
               scene_revision=b["scene_revision"], sim_configuration=file_sha256(cfg["sim_config"]))

    def reset_memory(self):
        for device in self.devices:
            torch.cuda.reset_peak_memory_stats(device)

    def memory(self):
        return {d:dict(allocated_peak_bytes=torch.cuda.max_memory_allocated(d),
                       reserved_peak_bytes=torch.cuda.max_memory_reserved(d),
                       gpu_name=torch.cuda.get_device_name(d)) for d in self.devices}

    def inspect_frozen(self):
        if any(p.requires_grad or p.grad is not None or p._version != v for p,v in self.versions):
            raise RuntimeError("A frozen model parameter changed or received a gradient")

    def capture(self, start, attempt, adapter, revision, identity):
        from praxis import single_arm
        from .environments import TransferEnv
        # This engineering pilot explicitly uses the simulator landmark at the observed start.
        env = TransferEnv(start["task"], start["scene_seed"], render=True, scene_scheme="source-v1")
        try:
            obs = env.observe()
            if not obs["executed_visible"]:
                raise ValueError("Designated pre-action source landmark is occluded")
            variant = self.runtime.policy.pipe.variant
            h, full_w = self.runtime.policy.canvas_hw
            tile = PraxisTile(h, full_w//2, single_arm.ASPECT_TOL if variant.aspect_tol is None else variant.aspect_tol,
                              variant.antialias)
            query = (tile.transform(obs["exterior"].shape[:2]) @ np.r_[obs["target_xy_px"],1])[:2]
        finally:
            env.close()
        record = self.runtime.capture(dict(start,query_xy_px=query.tolist()), attempt, adapter, revision,
                                      identity, "train", {"phase":"provisional", "tracker":"provisional"})
        record.metadata.update(pilot=LABEL, query_provenance="projected simulator landmark at observed start",
                               phase_validation="provisional", physical_readout_qualification="pending source audit")
        return record

    def audit(self, path, adapter, revision):
        self.bridge.revision = revision
        scene = self.runtime.audit_scene(path)
        if scene.metadata["generation_status"] == "failed":
            raise RuntimeError(f"Native generation failed: {scene.metadata['failure_reason']}")
        return self.runtime.audit_sampling(scene, adapter)

    def replay(self, record, adapter):
        return self.bridge(record, adapter)


def _progress(event, **fields):
    print(json.dumps(dict(event=event, unix_time=time.time(), **fields)), flush=True)


def _start(task, seed):
    return dict(task=task, family_id=f"{task}-source-v1-{seed}", start_id=f"{task}-{seed}",
                scene_seed=seed, sampling_seed=seed)


def _attempt_measurements(record):
    """Summarize saved rows at the declared phase; preserve the full trajectory in the raw record."""
    m, a = record.metadata, record.arrays
    visible = a["executed_visible"]
    visible_points = a["target_xy_px"][visible]
    xyz = a["target_xyz"]
    rows = a["executed_row"]
    commands = a["command_pose"][rows, :3].astype(np.float64)
    grips = a["command_grip"][rows]
    return dict(attempt_id=m["attempt_id"], start_id=m["start_id"], family_id=m["family_id"],
                task=m["task"], adapter_revision=m["adapter_revision"], success=m["success"],
                generation_status=m["generation_status"], failure_reason=m.get("failure_reason"),
                forecast_phase=m["forecast_phase"], forecast_frames=len(a["forecast_tick"]),
                executed_rows=len(rows), visible_frames=int(visible.sum()),
                visible_fraction=float(visible.mean()) if len(rows) else None,
                target_contact_frames=int(a["contact"].sum()),
                target_first_to_last_sample_m=float(np.linalg.norm(xyz[-1] - xyz[0])) if len(xyz) >= 2 else None,
                target_first_to_last_visible_px=float(np.linalg.norm(visible_points[-1] - visible_points[0]))
                    if len(visible_points) >= 2 else None,
                executed_command_xyz_path_length_m=float(np.linalg.norm(np.diff(commands,axis=0),axis=1).sum())
                    if len(commands) >= 2 else None,
                executed_command_grip_range=float(np.ptp(grips)) if len(grips) else None,
                task_outcome=m.get("outcome"))


def _pair(root, engine, start, adapter, revision, identity, pause, *, frozen=False):
    root.mkdir(parents=True, exist_ok=True)
    raw = root / "raw"
    if not raw.exists():
        pause()
        ticket = root / f"attempt-{uuid.uuid4().hex}.json"
        _json(ticket, dict(start=start,revision=revision,identity=identity,time=time.time()))
        _progress("capture_started", start=start["start_id"], revision=revision, attempt=ticket.stem)
        record = engine.capture(start, ticket.stem.removeprefix("attempt-"), None if frozen else adapter,
                                revision, identity)
        save_record(raw, record)
        _sync_tree(raw)
        _sync_tree(root)
        _progress("raw_record_saved", start=start["start_id"], output=str(raw))
    raw_record = load_record(raw)
    for key, value in dict(start_id=start["start_id"], family_id=start["family_id"],
                           adapter_revision=identity, sampling_seed=start["sampling_seed"]).items():
        if raw_record.metadata[key] != value:
            raise ValueError(f"Persisted pilot record differs in {key}")
    if not (root / "summary.json").exists():
        _json(root / "summary.json", _attempt_measurements(raw_record))
    pause()
    # Scene and sampling checks execute on the actual payload on every unpublished update.
    _progress("replay_started", start=start["start_id"], revision=revision)
    verified = engine.audit(raw, adapter, revision)
    _progress("replay_verified", start=start["start_id"], revision=revision)
    return verified


def _gif(record, path):
    from PIL import Image, ImageDraw
    a, m = record.arrays, record.metadata
    frames = []
    for i in a["executed_row"]:
        left, right = a["forecast_rgb"][i], a[m["forecast_phase"]+"_rgb"][i]
        h,w = left.shape[:2]
        canvas = Image.new("RGB",(2*w,h+20),"white")
        canvas.paste(Image.fromarray(left),(0,20))
        canvas.paste(Image.fromarray(right),(w,20))
        draw = ImageDraw.Draw(canvas)
        draw.text((2,2),"Native forecast", fill="black")
        draw.text((w+2,2),f"Executed {m['forecast_phase']} tick {a['forecast_tick'][i]}", fill="black")
        frames.append(canvas)
    if frames:
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=1000//15, loop=0)


def _publish_bundle(root, name, write):
    with TemporaryDirectory(dir=root, prefix=".transaction-") as tmp:
        stage = Path(tmp) / "state"
        stage.mkdir()
        write(stage)
        _publish(stage, root / name, lambda *_: None)


def _load_state(publication, engine, cfg):
    adapter, m, identity = load_adapter(publication/"adapter.pt", backbone_id=engine.backbone_id, regime="LP")
    adapter.to(engine.device)
    optim = torch.optim.AdamW(adapter.parameters(), lr=cfg["lr"], weight_decay=0.)
    optim.load_state_dict(torch.load(publication/"optimizer.pt", map_location=engine.device,weights_only=True))
    return adapter, optim, m["revision"], identity


def run_pilot(cfg, run_dir, engine_factory=NativeEngine, pause=lambda:None):
    if (type(cfg["updates"]) is not int or cfg["updates"] < 1 or type(cfg["width"]) is not int or cfg["width"] < 1
            or type(cfg["seed"]) is not int or cfg["seed"] < 0 or not math.isfinite(cfg["lr"]) or cfg["lr"] <= 0
            or cfg["forecast_phase"] not in ("pre","post")):
        raise ValueError("Declare positive update count, width, learning rate and a valid seed/phase")
    root = Path(run_dir)
    with _lock(root):
        for path in root.glob(".transaction-*"):
            shutil.rmtree(path)
        manifest = root/"plan.json"
        plan = dict(purpose=LABEL, config=cfg,
                    schedule=[[_start(task,cfg["seed"]+i) for task in ("lift","push")] for i in range(cfg["updates"])],
                    matched_probe=_start("lift",cfg["seed"]), validation="none; source-development only")
        if manifest.exists() and json.loads(manifest.read_text()) != plan:
            raise ValueError("Pilot resume requires the identical declared plan")
        if not manifest.exists():
            _json(manifest, plan)
        if (root/"complete.json").exists():
            return json.loads((root/"complete.json").read_text())
        pause()
        _progress("model_loading", purpose=LABEL)
        engine = engine_factory(cfg)
        _progress("model_loaded", feature_dim=engine.feature_dim, memory=engine.memory())
        if not (root/"models.json").exists():
            _json(root/"models.json", engine.model_identity)
        elif json.loads((root/"models.json").read_text()) != engine.model_identity:
            raise ValueError("Pilot model provenance changed on resume")
        def initial(stage):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(cfg["seed"])
                adapter = ResidualCorrector(engine.feature_dim,cfg["width"])
            save_adapter(stage/"adapter.pt",adapter,regime="LP",revision=0,backbone_id=engine.backbone_id)
            optimizer = torch.optim.AdamW(adapter.parameters(), lr=cfg["lr"],weight_decay=0.)
            torch.save(optimizer.state_dict(), stage/"optimizer.pt")
        if not (root/"update-0000").exists():
            _publish_bundle(root,"update-0000",initial)
        for i, starts in enumerate(plan["schedule"]):
            prev, new = root/f"update-{i:04d}", root/f"update-{i+1:04d}"
            if not new.exists():
                pause()
                adapter, optimizer, revision, identity = _load_state(prev,engine,cfg)
                engine.reset_memory()
                t0=time.monotonic()
                before = {k:v.detach().cpu().clone() for k,v in adapter.named_parameters()}
                records=[]
                for start in starts:
                    record = _pair(root/"work"/f"{i:04d}"/start["task"],engine,start,adapter,revision,
                                   "frozen" if i == 0 else identity,pause,frozen=i == 0)
                    records.append(record)
                gradient_norms = []
                def capture_grad(g):
                    gradient_norms.append(float(g.detach().double().norm()) / cfg.get("loss_scale", 1.0))
                hooks=[p.register_hook(capture_grad) for p in adapter.parameters()]
                def update(stage):
                    ledger=stage/"consumed.sqlite"
                    if (prev/ledger.name).exists():
                        shutil.copyfile(prev/ledger.name,ledger)
                    result=train_fresh_batch(adapter=adapter,optimizer=optimizer,records=records,
                              assignments={s["family_id"]:"train" for s in starts},regime="LP",revision=revision,
                              backbone_id=engine.backbone_id,ledger=ledger,checkpoint=stage/"adapter.pt",
                              replay=engine.replay,
                              loss_scale=cfg.get("loss_scale", 1.0),
                              diagnostic_forecast=engine.bridge.forecast if cfg.get("rgb_control",False) else None)
                    _progress("update_attempt", objective=result.objective, loss=result.loss,
                              visible=result.visible_frames, updated=result.updated, gradients=gradient_norms)
                    if not result.updated or not result.visible_frames:
                        raise RuntimeError("No visible trajectory labels for the source update")
                    if not gradient_norms:
                        raise RuntimeError("No adapter parameter gradient hooks ran")
                    if not np.isfinite(gradient_norms).all():
                        raise RuntimeError("Nonfinite adapter gradient norm")
                    if max(gradient_norms)<=0:
                        raise RuntimeError("Every adapter gradient is zero")
                    change=max(float((p.detach().cpu()-before[k]).abs().max()) for k,p in adapter.named_parameters())
                    if change == 0:
                        raise RuntimeError("Optimizer left all adapter parameters unchanged")
                    engine.inspect_frozen()
                    torch.save(optimizer.state_dict(),stage/"optimizer.pt")
                    _json(stage/"metrics.json",dict(**vars(result), gradient_l2_per_hook=gradient_norms,
                             loss_scale=cfg.get("loss_scale", 1.0),
                             adapter_max_abs_change=change, frozen_parameters_unchanged=True,
                             exact_zero_adapter_replay=(i==0),source_tasks=["lift","push"],
                             attempt_ids=[r.metadata["attempt_id"] for r in records],
                             attempts=[_attempt_measurements(r) for r in records],
                             unconfirmed_prior_attempts=sum(len(list((root/"work"/f"{i:04d}"/s["task"]).glob("attempt-*.json")))-1 for s in starts),
                             memory=engine.memory(),
                             elapsed_seconds=time.monotonic()-t0,readout=LABEL))
                    if i==0:
                        for r in records:
                            _gif(r,stage/(r.metadata["task"]+".gif"))
                try:
                    pause()
                    _progress("training_started", boundary=i+1, revision=revision)
                    _publish_bundle(root,new.name,update)
                    _progress("update_published", **json.loads((new/"metrics.json").read_text()))
                finally:
                    for hook in hooks:
                        hook.remove()
            if i==0 and not (root/"fresh-command-probe").exists():
                pause()
                adapter, _, revision, identity=_load_state(new,engine,cfg)
                start=plan["matched_probe"]
                fresh=_pair(root/"work"/"probe",engine,start,adapter,revision,identity,pause)
                baseline=load_record(root/"work"/"0000"/"lift"/"raw")
                def probe(stage):
                    a,b=baseline.arrays,fresh.arrays
                    if not np.array_equal(a["history_raw_exterior"],b["history_raw_exterior"]):
                        raise ValueError("Matched command probe starting images differ")
                    report=dict(start_id=start["start_id"],baseline_attempt=baseline.metadata["attempt_id"],
                             updated_attempt=fresh.metadata["attempt_id"],adapter_revision=revision,
                             max_pose_difference=float(np.abs(a["command_pose"]-b["command_pose"]).max()),
                             max_grip_difference=float(np.abs(a["command_grip"]-b["command_grip"]).max()),
                             changed_rgb_values=int(np.count_nonzero(a["forecast_rgb"]!=b["forecast_rgb"])),
                             success=[baseline.metadata["success"],fresh.metadata["success"]])
                    _json(stage/"comparison.json",report)
                    _gif(fresh,stage/"updated-lift.gif")
                _publish_bundle(root,"fresh-command-probe",probe)
        result=dict(purpose=LABEL,updates=cfg["updates"],training_executions=2*cfg["updates"],
                    matched_probe_executions=1,final_checkpoint=f"update-{cfg['updates']:04d}/adapter.pt",
                    unconfirmed_prior_attempts=sum(json.loads((root/f"update-{j+1:04d}"/"metrics.json").read_text())
                    ["unconfirmed_prior_attempts"] for j in range(cfg["updates"])) +
                    len(list((root/"work"/"probe").glob("attempt-*.json")))-1)
        _json(root/"complete.json",result)
        return result
