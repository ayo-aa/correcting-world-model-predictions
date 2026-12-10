"""Render native RGB records and their fixed continuations as paired publication media."""

import json
from pathlib import Path
import textwrap

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ARMS = ("frozen", "adapted")
OUTCOMES = ("both_success", "rescue", "regression", "both_failure")
SELECTION = "For each task and paired outcome, select the first start in the locked registry order."


def _text(draw, xy, lines, font):
    draw.multiline_text(xy, "\n".join(lines), font=font, fill="white", spacing=4)


def _write_animation(path, frames, durations):
    """APNG keeps RGB pixel values. The original frame arrays preserve repeated ticks."""
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        loop=0,
        duration=durations,
        format="PNG",
        optimize=False,
    )


def _raw_animation(path, array, durations):
    if len(array):
        _write_animation(path, [Image.fromarray(frame) for frame in array], durations)


def _durations(times, hz):
    if len(times) < 2:
        return [1000 / hz] * len(times)
    gaps = np.diff(times) * 1000
    if not np.isfinite(times).all() or (gaps <= 0).any():
        raise ValueError("Continuation timestamps must increase")
    return [*gaps.tolist(), float(gaps[-1])]


def _baseline_profile(metadata):
    return metadata.get("baseline_profile") or metadata["sampler_settings"].get("collection_context")


def _baseline_label(metadata):
    profile = _baseline_profile(metadata)
    if profile and "autograd" in profile:
        return "Frozen Praxis (matched gradient profile)"
    return "Frozen baseline"


def _panels(records, views, heading, training_seed):
    """Place exact native images below headers and identify unavailable operands."""
    m = records["frozen"].metadata
    h, w = m["image_hw"]
    try:
        font = ImageFont.load_default(size=14)
    except TypeError:  # Pillow 10.0 uses a fixed-size bitmap default.
        font = ImageFont.load_default()
    panel_width = max(w, 300)
    lines = [
        f"{m['task']} | start {m['start_id']} | family {m['family_id']}",
        f"Sampling seed {m['sampling_seed']} | training seed {training_seed} | {heading}",
        f"{_baseline_label(m)} | checkpoint {m['base_checkpoint']}",
        f"Adapted checkpoint {records['adapted'].metadata['adapter_revision']}",
    ]
    if m.get("study_mode") == "autonomous_initial":
        lines.append(f"Native time map uses the declared {m['forecast_phase']}-command alignment.")
    wrap_width = max(35, (2 * panel_width - 20) // 7)
    wrapped = []
    for line in lines:
        width = wrap_width
        parts = textwrap.wrap(line, width=width)
        while any(font.getlength(item) > 2 * panel_width - 16 for item in parts):
            width -= 1
            parts = textwrap.wrap(line, width=width)
        wrapped.extend(parts)
    lines = wrapped
    header_h = 12 + (font.getbbox("Ag")[3] + 4) * len(lines)
    panel_h = h + 28
    image = Image.new("RGB", (2 * panel_width, header_h + ((len(views) + 1) // 2) * panel_h), "#171c22")
    draw = ImageDraw.Draw(image)
    _text(draw, (8, 5), lines, font)
    for i, (label, frame, missing) in enumerate(views):
        x = (i % 2) * panel_width
        y = header_h + (i // 2) * panel_h
        _text(draw, (x + 5, y + 3), [label], font)
        if frame is None:
            _text(draw, (x + 5, y + 23), [missing], font)
        else:
            image.paste(Image.fromarray(frame), (x + (panel_width - w) // 2, y + 24))
    return image


def render_pair_media(directory, records, *, training_seed):
    """Write exact raw clips, paired native frames and a separate continuation comparison."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    metadata = records["frozen"].metadata
    hz, phase = metadata["hz"], metadata["forecast_phase"]
    n = metadata["native_horizon"]
    initial_tick = int(records["frozen"].arrays["history_tick"][-1])
    native_ticks = initial_tick + int(phase == "post") + np.arange(n)
    produced = {}
    continuations = []
    for arm in ARMS:
        record = records[arm]
        a = record.arrays
        arm_root = root / arm
        arm_root.mkdir(exist_ok=True)
        streams = {
            "imagined": a["forecast_rgb"],
            "executed-pre": a["pre_rgb"],
            "executed-post": a["post_rgb"],
        }
        for name, frames in streams.items():
            _raw_animation(arm_root / f"{name}.png", frames, [1000 / hz] * len(frames))
        Image.fromarray(a["history_exterior_rgb"][-1]).save(arm_root / "start.png")
        frames = a.get("continuation_rgb")
        times = a.get("continuation_time_s")
        if (frames is None) != (times is None):
            raise ValueError("Continuation frames and timestamps must be supplied together")
        final_frame = None
        final_time = None
        if frames is not None:
            if (
                frames.shape != (len(frames), *metadata["image_hw"], 3)
                or frames.dtype != np.uint8
                or times.shape != (len(frames),)
                or not np.isfinite(times).all()
                or np.any(times <= 0)
            ):
                raise ValueError("Invalid continuation RGB or times after the final command")
            _raw_animation(arm_root / "continuation.png", frames, _durations(times, hz))
            if len(frames):
                final_frame, final_time = frames[-1], float(times[-1])
        continuations.append((arm, final_frame, final_time))
        produced[arm] = dict(
            generation=record.metadata["generation_status"],
            success=record.metadata["success"],
            failure_reason=record.metadata.get("failure_reason"),
            forecast_ticks=a["forecast_tick"].tolist(),
            pre_ticks=a["pre_tick"].tolist(),
            post_ticks=a["post_tick"].tolist(),
            continuation_seconds_after_native=times.tolist() if times is not None else None,
        )
    panels = []
    still_rows = sorted({0, n // 2, n - 1})
    for row, tick in enumerate(native_ticks):
        views = []
        for arm in ARMS:
            a = records[arm].arrays
            for label, key in (("imagined", "forecast_rgb"), ("executed", phase + "_rgb")):
                frame = a[key][row] if row < len(a[key]) else None
                views.append((f"{arm.capitalize()} {label}", frame, f"No {label} frame at this tick"))
        frame = _panels(
            records,
            views,
            f"{phase}-command | tick {tick} | {(tick - initial_tick) / hz:.3f} s",
            training_seed,
        )
        panels.append(frame)
        if row in still_rows:
            frame.save(root / f"native-row-{row:03d}.png")
    _write_animation(root / "native-comparison.png", panels, [1000 / hz] * n)
    # The GIF is convenient for presentations. APNG and raw arrays retain exact RGB.
    panels[0].save(
        root / "native-comparison.gif",
        save_all=True,
        append_images=panels[1:],
        loop=0,
        duration=[round((i + 1) * 1000 / hz) - round(i * 1000 / hz) for i in range(n)],
    )
    if any(frame is not None for _, frame, _ in continuations):
        views = [
            (
                f"{arm.capitalize()} executed | +{t:.3f} s"
                if t is not None
                else f"{arm.capitalize()} executed",
                frame,
                "No continuation frame",
            )
            for arm, frame, t in continuations
        ]
        _panels(records, views, "Final continuation | time after native chunk", training_seed).save(
            root / "final-continuation.png"
        )
    manifest = dict(
        task=metadata["task"],
        start_id=metadata["start_id"],
        training_seed=training_seed,
        sampling_seed=metadata["sampling_seed"],
        base_checkpoint=metadata["base_checkpoint"],
        baseline_label=_baseline_label(metadata),
        baseline_profile=_baseline_profile(metadata),
        stock_serving_comparison=metadata.get("frozen_native_reference"),
        adapted_checkpoint=records["adapted"].metadata["adapter_revision"],
        forecast_phase=phase,
        phase_validation=metadata.get("phase_validation"),
        study_mode=metadata.get("study_mode"),
        outcome_rules=metadata.get("outcome_rules"),
        hz=hz,
        native_horizon=n,
        image_hw=metadata["image_hw"],
        native_still_rows=still_rows,
        native_ticks=native_ticks.tolist(),
        streams=produced,
    )
    (root / "media.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return manifest


def representative_media(rows):
    selection = {}
    for row in rows:
        task = selection.setdefault(row["task"], dict.fromkeys(OUTCOMES))
        outcome = row.get("paired_outcome")
        if outcome in OUTCOMES and task[outcome] is None:
            task[outcome] = {"start_id": row["start_id"], "media": row["media"]}
    return {"selection_rule": SELECTION, "by_task": selection}
