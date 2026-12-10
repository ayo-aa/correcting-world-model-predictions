import numpy as np
from PIL import Image, ImageSequence

from nndl_research.publication_media import render_pair_media
from test_evaluation import start, capture


def test_four_panel_colors_timestamps_and_continuation(tmp_path):
    records = {arm: capture(start(3), arm, arm) for arm in ("frozen", "adapted")}
    colors = [(225, 13, 7), (5, 127, 41), (9, 20, 195), (133, 129, 11)]
    for i, record in enumerate(records.values()):
        record.metadata["baseline_profile"] = "first-call-shared-autograd"
        a = record.arrays
        a["forecast_rgb"] = np.full_like(a["forecast_rgb"], colors[2 * i])
        a["pre_rgb"] = np.full_like(a["pre_rgb"], colors[2 * i + 1])
        a["continuation_rgb"] = np.full_like(a["pre_rgb"][:2], colors[2 * i + 1])
        a["continuation_time_s"] = np.array([0.0667, 0.1333])
    manifest = render_pair_media(tmp_path, records, training_seed=2)
    assert manifest["baseline_label"] == "Frozen Praxis (matched gradient profile)"
    assert manifest["baseline_profile"] == "first-call-shared-autograd"
    assert manifest["forecast_phase"] == "pre" and manifest["native_ticks"] == [10, 11, 12]
    assert manifest["streams"]["adapted"]["continuation_seconds_after_native"] == [0.0667, 0.1333]
    still = np.array(Image.open(tmp_path / "native-row-001.png"))
    panel_width = still.shape[1] // 2
    top = still.shape[0] - 2 * (3 + 28)
    for index, color in enumerate(colors):
        y = top + index // 2 * (3 + 28) + 24
        x = (index % 2) * panel_width + (panel_width - 4) // 2
        assert np.all(still[y : y + 3, x : x + 4] == color)
    assert np.any(still[:top] > 220)
    animation = Image.open(tmp_path / "native-comparison.png")
    assert animation.n_frames == 3
    assert (tmp_path / "final-continuation.png").is_file()
    raw = Image.open(tmp_path / "adapted" / "imagined.png")
    assert all(
        np.array_equal(np.array(frame.convert("RGB")), records["adapted"].arrays["forecast_rgb"][0])
        for frame in ImageSequence.Iterator(raw)
    )
