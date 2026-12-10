"""Per-scene trajectory scores and paired binary task outcomes."""
import numpy as np
from .records import require, validate_record


def trajectory_scores(record, imagined_xy_px, correct_identity_measurable):
    validate_record(record)
    a = record.arrays
    total, height, width, _ = a["forecast_rgb"].shape
    xy = np.asarray(imagined_xy_px)
    measured = np.asarray(correct_identity_measurable)
    require(xy.shape == (total, 2) and xy.dtype.kind in "fiu", "Supply coordinates for each native frame")
    require(measured.shape == (total,) and measured.dtype == bool, "Supply a boolean native identity mask")
    require(np.all(np.isfinite(xy[measured])) and np.all((xy[measured] >= 0) &
            (xy[measured] < [width, height])), "Measured coordinates outside image")
    visible = a["executed_visible"]
    n = len(visible)
    matched = measured[:n] & visible
    v, m = int(visible.sum()), int(matched.sum())
    distances = np.linalg.norm(xy[:n][matched] - a["target_xy_px"][matched], axis=1)
    endpoint = total > 0 and n == total and bool(matched[-1])
    diagonal = float(np.hypot(width, height))
    return dict(native_horizon=record.metadata["native_horizon"], native_frames=total, executed_frames=n, executed_visible=v,
                measurable=m, empty_visible=v == 0, empty_measurable=m == 0,
                coverage=m / v if v else None, ade_px=float(distances.mean()) if m else None,
                diagonal_px=diagonal, penalized_ade_px=(float(distances.sum()) +
                (v - m) * diagonal) / v if v else None,
                endpoint_missing=not endpoint, fde_px=float(distances[-1]) if endpoint else None)


def paired_success(baseline, adapted):
    """Use the complete designated start-ID maps, including every policy failure."""
    require(baseline and baseline.keys() == adapted.keys(), "Supply identical nonempty paired start IDs")
    require(all(isinstance(v, (bool, np.bool_)) for d in (baseline, adapted) for v in d.values()),
            "Expect boolean outcomes")
    cells = {"both_success": 0, "both_failure": 0, "rescue": 0, "regression": 0}
    for key, base in baseline.items():
        if base:
            label = "both_success" if adapted[key] else "regression"
        else:
            label = "rescue" if adapted[key] else "both_failure"
        cells[label] += 1
    return dict(cells, starts=len(baseline), delta_pp=100*(cells["rescue"]-cells["regression"])/len(baseline))
