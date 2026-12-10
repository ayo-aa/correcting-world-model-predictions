"""Synthetic policy tests with the real staged simulator and pinned preprocessing."""
import numpy as np
import pytest

from nndl_research.collection import NativePair, PraxisTile, collect_decision
from nndl_research.data import load_record, save_record

pytest.importorskip("praxis_sim")
pytest.importorskip("praxis.single_arm")
from nndl_research.environments import TransferEnv


@pytest.mark.parametrize("antialias", [False, True])
def test_tile_transform_matches_native_pixel_centers(antialias):
    tile = PraxisTile(24, 48, 0.01, antialias)
    h, w = 76, 108
    ys, xs = np.indices((h, w))
    raw = np.stack((xs, ys, 0*xs), axis=-1).astype(np.uint8)
    result = tile.image(raw)
    inverse = np.linalg.inv(tile.transform((h, w)))
    for y, x in ((5, 8), (17, 29)):
        projected = (inverse @ [x, y, 1])[:2]
        np.testing.assert_allclose(result[y, x, :2], projected, atol=0.8)


@pytest.mark.parametrize("mode,scheme", [("valid","legacy"), ("timeout","legacy"), ("nonfinite","legacy"),
                                          ("valid","source-v1")])
def test_synthetic_policy_real_env_collection(tmp_path, mode, scheme):
    env = TransferEnv("push", 0, render=True, scene_scheme=scheme)
    try:
        initial = env.observe()
        tile = PraxisTile(24, 48, 0.01, False)
        query = (tile.transform(initial["exterior"].shape[:2]) @ np.r_[initial["target_xy_px"], 1])[:2]
        m = dict(attempt_id="test-attempt", start_id="test-start", family_id="test-family", split="train",
                 base_checkpoint="synthetic", adapter_revision="synthetic", tracker_revision="test",
                 scene_revision="test", preprocessing_revision="test", sampler_settings={"kind": "synthetic"},
                 sampling_seed=12, native_horizon=3, forecast_phase="post")

        def synthetic(history):
            assert history["descriptor"] == "praxis.sim"
            np.testing.assert_array_equal(history["image.exterior"][0], initial["exterior"])
            if mode == "timeout":
                raise TimeoutError("synthetic timeout")
            poses, grips = zip(*env.scripted_chunk(positive=False, n=3))
            poses, grips = np.stack(poses), np.asarray(grips)
            if mode == "nonfinite":
                grips[1] = np.nan
            frame = np.concatenate([tile.image(initial["exterior"]), tile.image(initial["wrist"])], axis=1)
            return NativePair(np.repeat(frame[None], 3, axis=0), poses, grips, 12)

        collected = collect_decision(env, synthetic, tile, m, query_xy_px=query)
        save_record(tmp_path / "pair", collected)
        loaded = load_record(tmp_path / "pair")
        if mode == "valid":
            assert len(loaded.arrays["post_tick"]) == 3
            assert loaded.metadata["outcome"]["native_ticks"] == 3
            assert loaded.arrays["forecast_wrist_rgb"].shape == (3, 24, 48, 3)
            assert np.linalg.norm(loaded.arrays["scene_state"]) > 0
        else:
            assert env.tick == 0 and not loaded.metadata["success"]
            assert len(loaded.arrays["command_tick"]) == 0
            assert ("row 1" if mode == "nonfinite" else "timeout") in loaded.metadata["failure_reason"]
        from nndl_research.scene_replay import replay_saved_scene
        verified = replay_saved_scene(tmp_path / "pair")
        assert verified.metadata["scene_status"] == "complete"
        assert verified.metadata["sampling_status"] == "incomplete"
        if mode == "valid":
            loaded.arrays["post_rgb"][-1, 0, 0, 0] ^= 1
            save_record(tmp_path / "changed", loaded)
            with pytest.raises(ValueError, match="post image"):
                replay_saved_scene(tmp_path / "changed")
        with pytest.raises(ValueError, match="Incomplete scene"):
            load_record(tmp_path / "pair", require_replay=True)
    finally:
        env.close()


def test_pre_action_query_preview(tmp_path):
    import base64
    import json
    from io import BytesIO
    import re
    from PIL import Image
    from pathlib import Path
    import subprocess
    import sys
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"video": {"canvas": "tiles", "tile_height": 24, "tile_width": 48}}))
    html = tmp_path / "start.html"
    cli = Path(__file__).resolve().parents[1] / "scripts" / "preview_transfer_query.py"
    subprocess.run([sys.executable, str(cli), "--checkpoint-config", str(cfg), "--task", "push",
                    "--scene-seed", "0", "--output", str(html)], check=True)
    page = html.read_text()
    img = base64.b64decode(re.search(r"data:image/png;base64,([^']+)", page).group(1))
    with Image.open(BytesIO(img)) as decoded:
        assert decoded.size == (48, 24)
        expected = np.array(decoded)
    env = TransferEnv("push", 0, render=True)
    try:
        from praxis.single_arm import ASPECT_TOL
        tile = PraxisTile(24, 48, ASPECT_TOL, False)
        np.testing.assert_array_equal(expected, tile.image(env.observe()["exterior"]))
    finally:
        env.close()
    assert "--query-xy" in page
