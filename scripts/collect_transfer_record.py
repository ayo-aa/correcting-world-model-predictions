"""Collect one Praxis first-call chunk in the staged transfer environment."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import os
from pathlib import Path
import sys
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nndl_research.collection import NativePair, PolicyFailure, PraxisTile, collect_decision
from nndl_research.data import save_record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--task", choices=["lift", "push", "drawer"], required=True)
    parser.add_argument("--split", choices=["train", "validation", "test"], required=True)
    parser.add_argument("--scene-scheme", choices=["legacy", "source-v1"], default="legacy")
    parser.add_argument("--fixture-variant", choices=["standard", "wide"], default="standard")
    parser.add_argument("--scene-seed", type=int, required=True)
    parser.add_argument("--sampling-seed", type=int, required=True)
    parser.add_argument("--family-id", required=True)
    parser.add_argument("--start-id", required=True)
    parser.add_argument("--checkpoint-id", required=True, help="Immutable checkpoint revision")
    parser.add_argument("--scene-revision", required=True, help="Immutable transfer environment revision")
    parser.add_argument("--adapter", type=Path, help="Optional verified corrector checkpoint")
    parser.add_argument("--tracker-revision", default="unassigned",
                        help="Identity of the tracker locked for this source allocation")
    parser.add_argument("--regime", choices=["L", "P", "LP"], help="Source regime of the supplied checkpoint")
    parser.add_argument("--query-xy", nargs=2, type=float, required=True, metavar=("X", "Y"),
                        help="Designated target point on the pre-action exterior tile in pixels")
    parser.add_argument("--forecast-phase", choices=["pre", "post"], required=True,
                        help="Frame convention under test")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if bool(args.adapter) != bool(args.regime):
        parser.error("Supply --adapter and --regime together")
    if args.output.exists():
        parser.error("Choose a new output directory")
    if args.split != "test" and args.task == "drawer":
        parser.error("Drawer records belong to the test split")
    import torch
    from nndl_research.correction import correct_native_encoder, load_adapter
    from nndl_research.correction.native import verify_native_sources
    from nndl_research.correction.record_replay import capture_call_arrays, capture_model_context, file_sha256
    verify_native_sources()
    from praxis import single_arm
    from praxis.sim.config import load_config, to_dict
    from praxis.sim.loop import FIRST_CHUNK_ROWS, ModelPolicy, check_model_paths, select_egl_device
    cfg = load_config(str(args.config), [*args.set, f"session.seed={args.sampling_seed}",
                                         "session.exec_horizon=null", "policy.decode_video=true",
                                         "model.action_cuda_graphs=false", "model.routed_precision=bf16"])
    if cfg.sampler.layout != "window_joint" or cfg.policy.type != "model":
        parser.error("Use a window_joint model configuration")
    os.environ["PRAXIS_VAE_DECODER_IMPL"] = "reference"
    check_model_paths(cfg)
    select_egl_device(cfg.render.egl_device)
    from nndl_research.environments import TransferEnv
    env = TransferEnv(args.task, args.scene_seed, render=True, scene_scheme=args.scene_scheme,
                      fixture_variant=args.fixture_variant)
    policy = None
    try:
        policy = ModelPolicy.from_config(cfg, env.prompt)
        policy.reset(env, 0)
        session = policy.session
        session.ctx_cache = session.overlap_expert = session.pair_cfg = False
        if session.memo is not None or session.skip_last_video:
            raise ValueError("Collection requires uncached generation and full predicted video")
        adapter, revision = None, "frozen"
        if args.adapter:
            adapter, _, revision = load_adapter(args.adapter, backbone_id=args.checkpoint_id, regime=args.regime)
            adapter.to(policy.pipe.device).eval()
        height, full_width = policy.canvas_hw
        tol = session.state.aspect_tol
        tile = PraxisTile(height, full_width // 2, single_arm.ASPECT_TOL if tol is None else tol,
                          session.state.antialias)

        def generate(history):
            hook = (correct_native_encoder(policy.pipe.policy.backbone.encoder, adapter)
                    if adapter is not None else nullcontext())
            with hook:
                result = session.step(history)
            canvas = session.decode_video(result).permute(0, 2, 3, 1).contiguous().cpu().numpy()
            try:
                pose, grip = single_arm.wire_to_arrays(result.commands)
            except (TypeError, KeyError, ValueError) as error:
                raise PolicyFailure(f"Invalid native wire commands: {error}") from error
            arrays, dtypes = capture_call_arrays(session, result)
            return NativePair(canvas, pose, grip.reshape(-1), int(result.seed), arrays, dtypes)

        config = to_dict(cfg)
        m = dict(attempt_id=uuid.uuid4().hex, family_id=args.family_id, start_id=args.start_id,
                 split=args.split, sampling_seed=args.sampling_seed, native_horizon=FIRST_CHUNK_ROWS,
                 scene_revision=args.scene_revision, base_checkpoint=args.checkpoint_id, adapter_revision=revision,
                 native_replay=capture_model_context(policy.pipe.policy, file_sha256(cfg.model.vae_weights)),
                 native_sampler=asdict(session.sampler), scene_scheme=args.scene_scheme, fixture_variant=args.fixture_variant,
                 tracker_revision=args.tracker_revision, query_provenance="pre-action supplied point",
                 preprocessing_revision="praxis-2042edf6-native-tile",
                 forecast_phase=args.forecast_phase, phase_validation="pending native timestamp audit",
                 sampler_settings={**{k: config[k] for k in ("model", "sampler", "session")},
                                   "decoder_impl": "reference", "ctx_cache": False, "overlap_expert": False,
                                   "pair_cfg": False, "torch_version": str(torch.__version__)})
        from praxis.sampler import ACTION_SALT, VIDEO_SALT
        random_states = {}
        for name, salt in (("video", VIDEO_SALT), ("action", ACTION_SALT)):
            seed = (args.sampling_seed * 1000003 + salt) & (2**63 - 1)
            random_states["sampling_" + name + "_rng"] = torch.Generator().manual_seed(seed).get_state().numpy()
        record = collect_decision(env, generate, tile, m, query_xy_px=args.query_xy,
                                  sampling_arrays=random_states)
        save_record(args.output, record)
        print(f"Saved {record.metadata['generation_status']} attempt at {args.output}")
    finally:
        if policy is not None:
            policy.close()
        env.close()


if __name__ == "__main__":
    main()
