from itertools import product
import numpy as np
import pytest

import compare_delays as report


def sample():
    keys = list(product(report.NEW_TASKS, report.split.SEEDS, report.split.CALLS))
    shape = (6, 5, len(report.METHODS), 8)
    metrics = np.zeros((*shape, len(keys), len(report.METRICS)), dtype=np.float32)
    choices = np.zeros(shape, dtype=int)
    outcomes = np.zeros((len(keys), 5, 9, 7), dtype=np.float32)
    # A different lead succeeds on just one target. One fit and one source
    # movement use that lead at the highest delay.
    j = report.METHODS.index("shared")
    outcomes[0, -1, 7, 4] = 1
    choices[0, -1, j, 0] = 7
    metrics[0, -1, j, 0, 0, 7] = 1
    a = metrics.mean((0, 3))
    summary = a.reshape(*a.shape[:2], 16, 6, -1).mean(3)
    task, scene, call = zip(*keys, strict=True)
    return dict(tasks=report.NEW_TASKS, fields=report.METRICS, methods=report.METHODS,
                delays=report.DELAYS, task=task, scene=scene, call=call,
                metrics=metrics, outcomes=outcomes, leads=choices, taskwise=summary)


def test_distinct_source_and_target_units():
    keys, values, chosen = report.validate(sample())
    queries = list(report.decisions(keys, values))
    supports = list(report.leads(chosen))
    assert len(queries) == 480 and len(supports) == 240
    with_event, = [q for q in queries if q["shared_event_rate"]]
    assert with_event["shared_event_rate"] == pytest.approx(1 / 48)
    assert with_event["delay"] == 7 and with_event["task"] == keys[0][0]
    marked, = [s for s in supports if s["shared"]]
    assert (marked["scene"], marked["delay"], marked["shared"]) == (2200, 7, 7)


@pytest.mark.parametrize("key, index, value, error", [
    ("leads", (0, 2, 3, 0), -1, ValueError),
    ("leads", (0, 4, report.METHODS.index("shared"), 0), 6, AssertionError),
    ("outcomes", (0, 2, 0, 4), 2, ValueError),
    ("metrics", (1, 1, 0, 0, 0, 0), np.nan, ValueError),
    ("metrics", (2, 3, 1, 2, 3, 4), 100., AssertionError),
    ("taskwise", (0, 0, 0, 1), .01, AssertionError),
])
def test_reject_inconsistent_scores(key, index, value, error):
    data = sample()
    data[key][index] = value
    with pytest.raises(error):
        report.validate(data)


def test_reject_permuted_identifiers():
    data = sample()
    data["scene"] = data["scene"][2:] + data["scene"][:2]
    with pytest.raises(ValueError, match="target decisions"):
        report.validate(data)
