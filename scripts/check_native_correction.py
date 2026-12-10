"""Capture a source call and check adapter identity, gradients and command influence on CUDA."""

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(os.environ.get("PRAXIS_SOURCE", ROOT / "vendor/praxis-1-oss"))))


from nndl_research.correction.native import verify_native_sources

def capture(args):
    from praxis.sim.config import load_config
    from praxis.sim.env import SimEnv
    from praxis.sim.loop import History, ModelPolicy, check_model_paths, select_egl_device
    from nndl_research.correction.native import save_native_fixture

    os.environ["PRAXIS_VAE_DECODER_IMPL"] = "reference"
    if args.fixture.exists():
        raise FileExistsError(args.fixture)
    if not args.fixture.parent.is_dir():
        raise FileNotFoundError(args.fixture.parent)
    cfg = load_config(args.config, [*args.set, "viewer.enabled=false", "policy.decode_video=true",
                                   "model.routed_precision=bf16", "model.action_cuda_graphs=false"])
    check_model_paths(cfg)
    select_egl_device(cfg.render.egl_device)
    env = SimEnv(cfg.env_config())
    policy = None
    try:
        history = History()
        history.push(env.reset(args.seed))
        policy = ModelPolicy.from_config(cfg, env.prompt)
        policy.reset(env, args.seed)
        policy.session.ctx_cache = False
        policy.session.overlap_expert = False
        policy.session.pair_cfg = False
        result = policy.session.step(history.obs_dict())
        with NamedTemporaryFile(dir=args.fixture.parent) as stream:
            save_native_fixture(stream, policy.session, result)
            stream.flush()
            os.link(stream.name, args.fixture)
    finally:
        if policy is not None:
            policy.close()
        env.close()


def command_arrays(action, context, commands):
    import torch
    from praxis import single_arm
    from praxis.robot_io import NormStats

    stats = NormStats(**{k: v.numpy() for k, v in context["stats"].items()})
    _, relative = single_arm.decode_actions(action, stats, context["depth"], context["dims"].numpy())
    wire = single_arm.rel10_to_wire(relative, context["pose"].numpy(), 1 / context["fps"],
                                    frame=single_arm.RigFrame(**context["frame"]))
    return tuple(torch.from_numpy(x) for x in single_arm.wire_to_arrays(wire[:commands]))


def check(args):
    import torch
    from praxis.model import PraxisPolicy, SamplerSettings
    from praxis.vae import Autoencoder
    from nndl_research.correction import ResidualCorrector, replay_native_latents
    from nndl_research.correction.native import PRAXIS_COMMIT, decode_native_rgb

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the native checkpoint check")
    record = torch.load(args.fixture, map_location="cpu", weights_only=True)
    if record["praxis_commit"] != PRAXIS_COMMIT:
        raise ValueError("fixture uses a different Praxis commit")
    attention = record.get("attention_backends")
    if attention is None:
        raise ValueError("recapture this fixture to record the active attention backends")
    if "cudnn" in attention.values():
        raise ValueError("collect a fresh fixture with a gradient-capable attention backend (flash or triton)")
    policy = PraxisPolicy.from_pretrained(args.checkpoint, device="cuda",
                                          encoder_attention_backend=attention["encoder"],
                                          decoder_attention_backend=attention["decoder"])
    vae = Autoencoder.from_pretrained(args.vae, device="cuda", decoder_impl="reference")
    policy.eval().requires_grad_(False)
    vae.eval().requires_grad_(False)
    torch.manual_seed(args.perturb_seed)
    adapter = ResidualCorrector(policy.backbone.encoder.registers.shape[-1], args.width).cuda()
    kwargs = {k: record[k] for k in ("text", "text_uncond", "anchor", "cleans", "proprio_all", "seed")}
    kwargs["settings"] = SamplerSettings(**record["settings"])
    context = record["command_context"]
    def forward():
        latent, action = replay_native_latents(policy, adapter, **kwargs)
        rgb = decode_native_rgb(vae, latent, kwargs["cleans"], action_rows=record["action_rows"],
                                commands=record["commands"])
        return latent, action, rgb
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    latent, action, rgb = forward()
    torch.cuda.synchronize()
    forward_peak = torch.cuda.max_memory_allocated()
    poses, grips = command_arrays(action, context, record["commands"])
    initial_rgb = (rgb.detach() * 255).to(torch.uint8).cpu()
    pairs = {"latent": (latent.detach().cpu(), record["expected_latent"]),
             "action": (action.detach().cpu(), record["expected_action"]),
             "rgb_uint8": (initial_rgb, record["expected_rgb"]),
             "poses": (poses, context["expected_poses"]), "grips": (grips, context["expected_grips"])}
    diffs = {key: float((a.float() - b.float()).abs().max()) for key, (a, b) in pairs.items()}
    print(json.dumps({"zero_adapter_max_abs_error": diffs}), flush=True)
    if any(not torch.equal(a, b) for a, b in pairs.values()):
        raise RuntimeError("zero adapter replay differs from the recorded collection call")
    torch.cuda.reset_peak_memory_stats()
    # Measure the backward path from decoded pixels. Training uses a qualified tracker.
    rgb[:, :, ::8, ::8].square().mean().backward()
    torch.cuda.synchronize()
    backward_peak = torch.cuda.max_memory_allocated()
    gradient = adapter.up.weight.grad
    if gradient is None or not torch.isfinite(gradient).all() or gradient.norm().item() == 0:
        raise RuntimeError("decoded pixels did not yield a finite, nonzero adapter gradient")
    if any(p.grad is not None for model in (policy, vae) for p in model.parameters()):
        raise RuntimeError("a frozen parameter accumulated a gradient")
    del latent, action, rgb
    repeat_latent, repeat_action, repeat_rgb = forward()
    repeat_matches = (
        torch.equal(repeat_latent.detach().cpu(), record["expected_latent"])
        and torch.equal(repeat_action.detach().cpu(), record["expected_action"])
        and torch.equal((repeat_rgb.detach() * 255).to(torch.uint8).cpu(), initial_rgb)
    )
    del repeat_latent, repeat_action, repeat_rgb
    if not repeat_matches:
        raise RuntimeError("same-seed repeated zero-adapter replay changed its outputs")
    generator = torch.Generator(device="cpu").manual_seed(args.perturb_seed)
    with torch.no_grad():
        direction = torch.randn(adapter.up.weight.shape, generator=generator)
        adapter.up.weight.copy_(direction * (args.perturb / args.width ** 0.5))

    latent, action, rgb = forward()
    changed_poses, changed_grips = command_arrays(action, context, record["commands"])
    changed_rgb = (rgb.detach() * 255).to(torch.uint8).cpu()
    pose_delta = (changed_poses - poses).abs().max().item()
    grip_delta = (changed_grips - grips).abs().max().item()
    changed_pixels = torch.count_nonzero(changed_rgb != initial_rgb).item()
    print(json.dumps(dict(feature_dim=adapter.down.in_features, width=args.width,
                          parameters=sum(p.numel() for p in adapter.parameters()),
                          perturb_seed=args.perturb_seed, perturb_scale=args.perturb,
                          clean_only_conditioning=policy.action_expert.clean_only_conditioning,
                          forward_peak_bytes=forward_peak, backward_peak_bytes=backward_peak,
                          output_weight_gradient_norm=gradient.norm().item(),
                          changed_rgb_channels=changed_pixels, pose_max_abs_change=pose_delta,
                          grip_max_abs_change=grip_delta)), flush=True)
    if not changed_pixels or not max(pose_delta, grip_delta) > 0:
        raise RuntimeError("the perturbation must change both decoded video and returned commands")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    capture_cli = commands.add_parser("capture")
    capture_cli.add_argument("--config", required=True)
    capture_cli.add_argument("--fixture", type=Path, required=True)
    capture_cli.add_argument("--seed", type=int, default=0)
    capture_cli.add_argument("--set", action="append", default=[])
    check_cli = commands.add_parser("check")
    check_cli.add_argument("--checkpoint", type=Path, required=True)
    check_cli.add_argument("--vae", type=Path, required=True)
    check_cli.add_argument("--fixture", type=Path, required=True)
    check_cli.add_argument("--width", type=int, default=64)
    check_cli.add_argument("--perturb", type=float, default=0.25)
    check_cli.add_argument("--perturb-seed", type=int, default=17)
    args = parser.parse_args()
    if args.operation == "check" and args.perturb <= 0:
        parser.error("--perturb must be positive")
    verify_native_sources()
    (capture if args.operation == "capture" else check)(args)


if __name__ == "__main__":
    main()
