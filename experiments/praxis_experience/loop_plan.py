"""Specify the closed-loop CPU Praxis transfer test before collecting outcomes.

The primary comparison gives the same pretrained policy a new target task.
During calibration a policy sees two earlier endpoint measurements. Each
target starts from a fresh simulator reset, receives new camera frames after
execution, and can change its plan at every native Praxis call. The direct
controller corrects positions after the action head. Its memory stays fixed
during the new objective. Only the simulator applies the hidden distortion.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

from calibration_map import FAMILIES, inverse, regime, transmit

SETTINGS_SHA = "63ec5385a80a2e2e55dd72e6dce0ff0a9b05e077c8ced0c17461ecaa9f6012ea"
MEMORY_SHA = "f053d7eb7deaf50b0c7cdb6319678a4aefb8c5f634b477201883e2c49f5f75f6"
OPTION_SHA = "080da408d51a8f82138612644da4c9deb26d1264b9bc2f7ed8f730f2c2aae7c1"
SPEC = "fccf332faf6e17dbf0228565cb9f2a25d11dc244a642d1dec670f63659dae2a8"
ORIGINS = ("peg_in_hole_6mm", "stack_three_blocks")
NEW_TASKS = (
    "lift_cube", "cube_on_plate", "block_in_bowl", "block_out_of_bowl",
    "move_block", "stack_block", "press_button", "cube_in_tray",
    "cube_on_color", "pick_color_block", "color_block_in_bowl", "stack_color_blocks",
    "block_in_small_bowl", "cube_on_small_plate", "stack_small_block", "two_blocks_in_bowl",
)
PRIMARY = ("raw", "anchor_active")
COMPARISONS = ("pair_fixed", "context", "nominal")
RETAIN = ("normal_raw", "normal_active")
CODES = ("loop_plan.py", "calibration_map.py", "cpu_praxis.py", "software_views.py", "closed_loop.py")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def sources():
    return {name: sha(Path(__file__).with_name(name)) for name in CODES}


@dataclass(frozen=True)
class Case:
    number: int
    task: str
    scene: int
    index: int
    family: str
    scope: str

    @property
    def origin(self):
        return ORIGINS[self.index % 2]

    @property
    def seed(self):
        return self.scene * 1000

    def file(self, label):
        if label not in PRIMARY + COMPARISONS + RETAIN:
            raise ValueError(label)
        return f"{self.number:03d}-{self.task}-{self.scene}-{label}.npz"


def trials():
    """Two independent target layouts per task with four balanced error families."""
    rng = np.random.default_rng(827217)
    evens, odds = rng.permutation(16)*2, rng.permutation(16)*2+1
    out = []
    # Each task receives one experience from each of the two support tasks.
    # Each round of sixteen new tasks contains four settings of each family.
    for turn in (0, 1):
        for j, task in enumerate(NEW_TASKS):
            k = len(out)
            i = int((evens if (turn+j+j//4) % 2 == 0 else odds)[j])
            family = FAMILIES[1+(j+2*turn) % 4]
            out.append(Case(k, task, 13000+k, i, family, "primary"))
    for j in range(4):
        out.append(Case(32+j, ORIGINS[1-j%2], 13032+j, j, FAMILIES[1+j], "source"))
    out += [Case(90, "lift_cube", 12990, 0, "base", "qualify"),
            Case(91, "cube_in_tray", 12991, 1, "mixed", "qualify")]
    assert len({r.index for r in out if r.scope == "primary"}) == 32
    assert all(r.task != r.origin for r in out)
    return {r.number: r for r in out}


def plan():
    return dict(inputs=dict(settings=SETTINGS_SHA, memory=MEMORY_SHA, alternatives=OPTION_SHA,
                            calibration=SPEC), cases=[asdict(r) for r in trials().values()],
                primary=PRIMARY, secondary=COMPARISONS, retention=RETAIN,
                endpoint="Task success at any time up to the native simulator limit",
                comparison="Paired success difference on 32 layouts from 16 tasks outside calibration",
                grouping="Keep both layouts together when resampling tasks. Also report each layout.",
                method="Two previous measurements, one original proposal and one adaptive diagnostic",
                control="Unchanged Praxis in the same shifted interface, with the same opportunity to replan",
                failure="Report interruptions separately and count only complete paired outcomes",
                uncertainty="Paired task bootstrap and exact two-sided sign test on task means",
                sampler="Unchanged Praxis sampler, two steps, context one, first 21 and then 24 ticks",
                timing="The simulator renders the next input after each executed row at 15 Hz",
                note="Only additional correction training excludes the target tasks. Pretraining is unrestricted.")


def freeze(folder):
    folder.mkdir(exist_ok=True, parents=True)
    p = folder / "protocol.json"
    spec = json.dumps(plan(), sort_keys=True, indent=2, allow_nan=False) + "\n"
    if p.exists():
        if p.read_text() != spec:
            raise ValueError("Closed-loop protocol changed")
    else:
        p.write_text(spec)
    return sha(p)


@lru_cache(maxsize=1)
def bank(folder):
    path = folder / "memory-11.npz"
    alt = folder / "alternatives.npz"
    if sha(path) != MEMORY_SHA or sha(alt) != OPTION_SHA:
        raise ValueError("Calibration data changed")
    with np.load(path, allow_pickle=False) as f, np.load(alt, allow_pickle=False) as z:
        for a in (f, z):
            assert str(a["spec"]) == SPEC
            np.testing.assert_array_equal(a["families"], FAMILIES)
            np.testing.assert_array_equal(a["settings"], np.arange(11900, 11932))
        data = {k: f[k] for k in ("beta", "settings", "methods", "probes", "sources")}
        data["beta"] = np.concatenate([data["beta"], z["beta"]], axis=2)
        data["probes"] = np.concatenate([data["probes"], z["probes"]], axis=2)
        data["methods"] = tuple(map(str, data["methods"])) + tuple(map(str, z["methods"]))
        data["prior_choice"] = z["context"].argmin(axis=1)+1
    return data


@dataclass
class Correction:
    parameters: np.ndarray
    probes: np.ndarray

    def apply(self, poses):
        if not np.any(self.parameters):
            return np.asarray(poses, dtype=np.float64).copy()
        return inverse(poses, self.parameters)


@dataclass
class Actuator:
    parameters: np.ndarray

    def apply(self, poses):
        return transmit(poses, self.parameters)


def conditions(b, case, label):
    """Return separate objects for the estimated controller and the simulator."""
    i = case.index
    family = "normal" if label in RETAIN or label == "nominal" else case.family
    j = FAMILIES.index(family)
    key = dict(nominal="raw", normal_raw="raw", normal_active="anchor_active").get(label, label)
    if key == "context":
        key = "option_"+str(b["prior_choice"][i])
    if label not in PRIMARY + COMPARISONS + RETAIN:
        raise ValueError(label)
    method = b["methods"].index(key)
    truth = b["beta"][i, j, b["methods"].index("oracle")].copy()
    coef, radial = regime(int(b["settings"][i]), family)
    assert not radial
    np.testing.assert_allclose(truth, coef, rtol=0., atol=1.e-12)
    model = Correction(b["beta"][i, j, method].copy(), b["probes"][i, j, method].copy())
    assert np.isfinite(model.parameters).all()
    assert int(np.sum(model.probes >= 0)) == (0 if key == "raw" else 2)
    return model, Actuator(truth)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    print("Protocol", freeze(p.parse_args().output))
