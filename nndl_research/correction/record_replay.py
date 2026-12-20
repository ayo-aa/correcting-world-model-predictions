"""Reproduce a captured first-call transfer record with differentiable native video."""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from nndl_research.data import Record, validate_record
from .checkpoint import adapter_identity
from .native import PRAXIS_COMMIT, decode_native_rgb, replay_native_latents
from .training import ReplayOutput

FORMAT = "praxis-transfer-first-call-v1"


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def capture_model_context(policy, vae_sha256):
    cfg = policy.config
    backbone = cfg["backbone"]
    attention = {tower: backbone[tower].get("attention_backend", backbone["attention"].get("backend", "triton"))
                 for tower in ("encoder", "decoder")}
    # Explicit tower overrides and an inherited identical backend execute the same topology.
    cfg = {**cfg, "backbone": {**backbone, **{t: {**backbone[t], "attention_backend": b}
                                               for t, b in attention.items()}}}
    placement = {"placement": policy.nndl_placement} if hasattr(policy, "nndl_placement") else {}
    return dict(**placement, capture_profile=getattr(policy, "nndl_capture_profile", "native-serving-record-v1"), format=FORMAT, praxis_commit=PRAXIS_COMMIT, vae_sha256=vae_sha256,
                policy_config_sha256=hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
                feature_dim=policy.backbone.encoder.registers.shape[-1], attention=attention,
                policy_dtype=str(policy.dtype), torch_version=str(torch.__version__))


def capture_call_arrays(session, result):
    """Store sampler operands, rig calibration and output checks as numeric record arrays."""
    arrays, dtypes = {}, {}
    def keep(name, value):
        if isinstance(value, Tensor):
            value = value.detach().cpu()
            dtypes[name] = str(value.dtype)
            arrays[name] = (value.float() if value.dtype == torch.bfloat16 else value).numpy().copy()
        else:
            arrays[name] = np.asarray(value).copy()
            dtypes[name] = str(arrays[name].dtype)
    if result.depth != 0 or result.inputs["cleans"]:
        raise ValueError("first-call record requires depth zero and an empty VAE history")
    for key in ("text_embedding", "anchor", "proprio_all", "pose_now"):
        keep("sampling_" + key, result.inputs[key])
    if session.sampler.guided:
        keep("sampling_text_uncond", session.pipe.encode_uncond_text())
    state = session.state
    for key, value in asdict(state.stats).items():
        keep("sampling_stats_" + key, value)
    for key, value in asdict(state.frame).items():
        keep("sampling_frame_" + key, value)
    for key, value in dict(dims=state.dims, fps=state.fps, depth=result.depth,
                           clean_count=len(result.inputs["cleans"])).items():
        keep("sampling_" + key, value)
    keep("replay_expected_latent", result.pred_video_latent)
    keep("replay_expected_action", result.pred_action_norm)
    keep("replay_normalized_action", result.action_rows_norm)
    return arrays, dtypes


def _tensor(record, name):
    value = torch.from_numpy(record.arrays[name])
    tag = record.metadata["replay_dtypes"].get(name)
    if tag == "torch.bfloat16":
        if value.dtype != torch.float32 or not torch.equal(value, value.bfloat16().float()):
            raise ValueError(f"saved BF16 values changed in {name}")
        return value.bfloat16()
    if tag not in (str(value.dtype), str(record.arrays[name].dtype)):
        raise ValueError(f"stored dtype differs for {name}")
    return value


def _commands(action, record):
    from praxis import single_arm
    from praxis.robot_io import NormStats
    def array(name):
        return _tensor(record, "sampling_" + name).numpy()
    stats = NormStats(**{k: array("stats_" + k) for k in NormStats.__dataclass_fields__})
    frame = single_arm.RigFrame(**{k: array("frame_" + k).tolist() for k in single_arm.RigFrame.__dataclass_fields__})
    rows, relative = single_arm.decode_actions(action, stats, int(array("depth")), array("dims"))
    if not np.array_equal(rows, _tensor(record, "replay_normalized_action").numpy()):
        raise ValueError("native normalized action rows differ from collection")
    wire = single_arm.rel10_to_wire(relative, array("pose_now"), 1 / float(array("fps")), frame=frame)
    return tuple(torch.from_numpy(v) for v in single_arm.wire_to_arrays(wire))


@dataclass(frozen=True)
class NativeForecast:
    exterior: Tensor
    wrist: Tensor
    pose: Tensor
    grip: Tensor


def _equal(actual, expected, label):
    actual = actual.detach().cpu()
    expected = torch.as_tensor(expected)
    if actual.shape != expected.shape:
        raise ValueError(f"{label} shape differs: {tuple(actual.shape)} versus {tuple(expected.shape)}")
    if not torch.equal(actual, expected):
        error = (actual.float() - expected.float()).abs().max().item()
        raise ValueError(f"{label} differs from collection (max absolute error {error:g})")


def _sampler_settings(config):
    from praxis.model import SamplerSettings
    return SamplerSettings(**config)


class NativeRecordReplay:
    def __init__(self, policy, vae, tracker, *, backbone_id, regime, revision, vae_sha256, expected_phase=None):
        self.policy, self.vae, self.tracker = policy, vae, tracker
        self.backbone_id, self.regime, self.revision = backbone_id, regime, revision
        self.context = capture_model_context(policy, vae_sha256)
        if expected_phase not in (None, "pre", "post"):
            raise ValueError("select a pre-action or post-action forecast phase")
        self.expected_phase = expected_phase
        if isinstance(tracker, torch.nn.Module) and (tracker.training or any(p.requires_grad for p in tracker.parameters())):
            raise ValueError("freeze the tracker parameters and select evaluation mode")

    def forecast(self, record, adapter):
        from praxis.sampler import VIDEO_SALT, ACTION_SALT

        validate_record(record)
        m, a = record.metadata, record.arrays
        if m.get("native_replay") != self.context or m["base_checkpoint"] != self.backbone_id:
            raise ValueError("captured model, runtime or replay format differs from the loaded native model")
        if self.expected_phase is not None and m["forecast_phase"] != self.expected_phase:
            raise ValueError("forecast frame convention differs from the selected phase")
        if m["generation_status"] != "generated" or "forecast_wrist_rgb" not in a:
            raise ValueError("native replay requires a generated record with both camera forecasts")
        if int(_tensor(record, "sampling_depth")) != 0 or int(_tensor(record, "sampling_clean_count")) != 0:
            raise ValueError("first-call transfer records require an empty clean history and depth zero")
        if torch.is_inference_mode_enabled():
            raise RuntimeError("replay the native record outside inference mode")
        identity = adapter_identity(adapter, regime=self.regime, revision=self.revision, backbone_id=self.backbone_id)
        if m["adapter_revision"] == "frozen":
            if self.revision != 0 or any(torch.count_nonzero(p).item() for p in adapter.up.parameters()):
                raise ValueError("frozen record requires revision zero with a zero output layer")
        elif m["adapter_revision"] != identity:
            raise ValueError("adapter identity differs from collection")
        for name, salt in (("video", VIDEO_SALT), ("action", ACTION_SALT)):
            seed = (m["sampling_seed"] * 1000003 + salt) & (2**63 - 1)
            state = torch.Generator().manual_seed(seed).get_state()
            _equal(state, a["sampling_" + name + "_rng"], name + " generator state")
        settings = m["sampler_settings"]
        if (settings["decoder_impl"] != "reference" or any(settings[k] for k in ("ctx_cache", "overlap_expert", "pair_cfg"))
                or settings["torch_version"] != str(torch.__version__)):
            raise ValueError("record requires a different native execution configuration")
        sampler = _sampler_settings(m["native_sampler"])
        n = m["native_horizon"]
        latent_rows = self.policy.config["chunking"]["latents_per_chunk"]
        if n != 1 + (latent_rows - 1) * 4 or n != len(a["forecast_rgb"]):
            raise ValueError("native depth-zero horizon disagrees with the DROID latent and action layout")
        anchor = _tensor(record, "sampling_anchor")
        if anchor.ndim != 5 or tuple(anchor.shape[:3]) != (1, 192, 1):
            raise ValueError("DROID first-call anchor must have shape [1,192,1,h,w]")
        if a["replay_expected_latent"].shape != (1, 192, latent_rows, *anchor.shape[-2:]):
            raise ValueError("saved video latent shape differs from the native anchor and horizon")
        if a["replay_expected_action"].shape != (1, latent_rows, 40):
            raise ValueError("saved DROID actions must have shape [1,latent_rows,40]")
        latent, action = replay_native_latents(
            self.policy, adapter, text=_tensor(record, "sampling_text_embedding"),
            text_uncond=_tensor(record, "sampling_text_uncond") if sampler.guided else None,
            anchor=anchor, cleans=[], proprio_all=_tensor(record, "sampling_proprio_all"),
            seed=m["sampling_seed"], settings=sampler,
        )
        from .gradient_trace import trace
        trace("sampled_latent", latent)
        _equal(latent, _tensor(record, "replay_expected_latent"), "video latent")
        _equal(action, _tensor(record, "replay_expected_action"), "sampled action")
        rgb = decode_native_rgb(self.vae, latent, [], action_rows=n, commands=n)
        trace("decoded_rgb", rgb)
        h, w = m["image_hw"]
        if rgb.shape != (n, 3, h, 2 * w):
            raise ValueError("native decoder returned an unexpected two-camera canvas")
        left, right = rgb.split(w, dim=-1)
        for view, name in ((left, "forecast_rgb"), (right, "forecast_wrist_rgb")):
            _equal(self._codes(view), a[name], name)
        pose, grip = _commands(action, record)
        _equal(pose, a["command_pose"], "returned Cartesian commands")
        _equal(grip, a["command_grip"], "returned gripper commands")
        return NativeForecast(left, right, pose, grip)

    @staticmethod
    def _codes(rgb):
        return (rgb.detach() * 255).to(torch.uint8).permute(0, 2, 3, 1)

    def __call__(self, record, adapter):
        if self.tracker is None:
            raise ValueError("supply the qualified differentiable tracker for trajectory training")
        tracker_id = getattr(self.tracker, "identity", None)
        if tracker_id is not None and record.metadata["tracker_revision"] != tracker_id:
            raise ValueError("tracker identity differs from the source allocation")
        result = self.forecast(record, adapter)
        device = result.exterior.device
        before = torch.as_tensor(record.arrays["history_exterior_rgb"][-1], device=device).permute(2, 0, 1).float() / 255
        query = torch.as_tensor(record.arrays["query_xy_px"], device=device, dtype=torch.float32)
        positions = self.tracker(before, result.exterior, query)
        from .gradient_trace import trace
        trace("tracker_xy", positions)
        if (positions.shape != (result.exterior.shape[0], 2) or not positions.requires_grad
                or not torch.isfinite(positions).all()):
            raise ValueError("tracker must return differentiable [native rows,2] coordinates")
        return ReplayOutput(self._codes(result.exterior), result.pose, result.grip, positions, self._codes(result.wrist))


def audit_sampling(record, adapter, replay):
    """Audit real CUDA outputs, preserving independent scene and timestamp audit statuses."""
    from praxis.model import PraxisPolicy
    from praxis.vae import Autoencoder
    if (not isinstance(replay.policy, PraxisPolicy) or not isinstance(replay.vae, Autoencoder)
            or replay.policy.device.type != "cuda"):
        raise ValueError("sampling verification requires the native CUDA policy and VAE")
    from .native import verify_native_sources
    verify_native_sources()
    replay.forecast(record, adapter)
    metadata = dict(record.metadata)
    metadata.update(sampling_status="complete", sampling_state_format=FORMAT,
                    sampling_state_fields=sorted(k for k in record.arrays if k.startswith("sampling_")),
                    sampling_verification="exact native latent, action, both RGB cameras, poses and gripper")
    metadata.pop("sampling_incomplete_reason", None)
    return validate_record(Record(metadata, record.arrays))


def load_native_record_replay(record, *, checkpoint, vae_path, tracker, backbone_id, regime,
                              revision, expected_phase=None):
    """Load frozen native CUDA weights using the captured visual attention configuration."""
    from praxis.model import PraxisPolicy
    from praxis.vae import Autoencoder
    from .native import verify_native_sources
    verify_native_sources()
    context = record.metadata.get("native_replay")
    if not context or context["format"] != FORMAT:
        raise ValueError("collect a first-call record with native replay operands and model provenance")
    if record.metadata["base_checkpoint"] != backbone_id:
        raise ValueError("supply the recorded backbone identifier")
    vae_hash = file_sha256(vae_path)
    if context["vae_sha256"] != vae_hash:
        raise ValueError("VAE weights differ from collection")
    attention = context["attention"]
    if "cudnn" in attention.values():
        raise ValueError("use a gradient-capable attention backend during collection")
    policy = PraxisPolicy.from_pretrained(checkpoint, device="cuda", encoder_attention_backend=attention["encoder"],
                                          decoder_attention_backend=attention["decoder"])
    from .native import GRADIENT_PROFILE
    if context.get("capture_profile") == GRADIENT_PROFILE:
        policy.nndl_capture_profile = GRADIENT_PROFILE
    vae = Autoencoder.from_pretrained(vae_path, device="cuda", decoder_impl="reference")
    return NativeRecordReplay(policy, vae, tracker, backbone_id=backbone_id, regime=regime,
                              revision=revision, vae_sha256=vae_hash, expected_phase=expected_phase)
