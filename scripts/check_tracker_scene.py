"""Measure a point tracker's center-readout error on rendered source simulator executions."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TICKS = (3, 12, 21)


def check(task, seed, scene_scheme, tile, tracker):
    import numpy as np
    import torch
    from nndl_research.environments import TransferEnv

    env = TransferEnv(task, seed, render=True, scene_scheme=scene_scheme)
    try:
        start = env.observe()
        transform = tile.transform(start["exterior"].shape[:2])
        def center(obs):
            return (transform @ np.r_[obs["target_xy_px"], 1.0])[:2]
        def image(obs):
            return torch.from_numpy(tile.image(obs["exterior"]).copy()).permute(2, 0, 1).float() / 255
        def visible(obs):
            x, y = center(obs)
            h, w = tile.hw
            return bool(obs["executed_visible"] and 0 <= x < w and 0 <= y < h)
        if not visible(start):
            raise ValueError("the pre-action center ray must intersect the designated target in the reporting tile")
        command_source = "scripted_lift_motion_diagnostic" if task == "lift" else "scripted_chunk"
        controller = getattr(env, command_source)()
        selected = []
        for pose, grip in controller:
            obs = env.step(pose, grip)
            if obs["tick"] in TICKS:
                selected.append(obs)
        if tuple(o["tick"] for o in selected) != TICKS:
            raise ValueError("the controller must reach the three declared post-command ticks")
        query = torch.tensor(center(start), dtype=torch.float32)
        frames = torch.stack([image(o) for o in selected])
        result = tracker(image(start), frames, query).detach().cpu().numpy()
        rows = []
        for obs, estimate in zip(selected, result, strict=True):
            target = center(obs)
            q0, q = start["target_body_quat"], obs["target_body_quat"]
            cosine = np.abs(np.dot(q0, q) / (np.linalg.norm(q0) * np.linalg.norm(q)))
            rotation = np.degrees(2 * np.arccos(np.clip(cosine, 0, 1)))
            rows.append(dict(tick=obs["tick"], estimated_xy_px=estimate.tolist(), center_xy_px=target.tolist(),
                             center_error_px=float(np.linalg.norm(estimate - target)), visible=visible(obs),
                             rotation_from_start_deg=float(rotation), contact=bool(obs["contact"])))
        eligible = [r["center_error_px"] for r in rows if r["visible"]]
        return dict(measurement="simulator center-readout diagnostic", task=task, seed=seed, scene_scheme=scene_scheme,
                    controller=command_source, tile_hw=tile.hw, query_center_xy_px=query.tolist(), frames=rows,
                    visible_count=len(eligible), mean_visible_center_error_px=float(np.mean(eligible)) if eligible else None)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["lift", "push"], nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scene-scheme", choices=["legacy", "source-v1"], default="legacy")
    parser.add_argument("--checkpoint-config", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    import torch
    from praxis.single_arm import ASPECT_TOL, canvas_size
    from nndl_research.collection import PraxisTile
    from nndl_research.tracking import load_frozen_cotracker

    torch.set_num_threads(2)
    cfg = json.loads(args.checkpoint_config.read_text())
    h, full_w = canvas_size(cfg)
    video = cfg["video"]
    tile = PraxisTile(h, full_w // 2, video.get("aspect_tol", ASPECT_TOL), video.get("antialias", False))
    tracker = load_frozen_cotracker(args.source, args.checkpoint, device="cpu")
    for task in args.task:
        print(json.dumps(check(task, args.seed, args.scene_scheme, tile, tracker), indent=2), flush=True)


if __name__ == "__main__":
    main()
