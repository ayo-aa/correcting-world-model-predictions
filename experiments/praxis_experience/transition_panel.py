"""Read complete response panels into a fixed-shape tensor bank.

The only query inputs are issued commands, measured history, initial object
geometry and a padding mask. The initial state uses simulator coordinates.
No target identity, success, contact, gain, task ID or future pose is visible.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch

from response_design import GROUP, FIT, WORLDS, HORIZON as H, MAX_OBJECTS as K


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pad(a, dim):
    widths = [(0, 0)] * a.ndim
    widths[dim] = (0, K - a.shape[dim])
    return np.pad(a, widths)


def load_panel(folders, groups):
    """Validate split membership using the task, independently of the folder."""
    columns, metadata = defaultdict(list), []
    seen = set()
    for directory in map(Path, folders):
        cfg = json.loads((directory / "complete.json").read_text())
        if not cfg["verified"] or cfg["design"] != sha(Path(__file__).with_name("response_design.py")):
            raise ValueError("Unverified panel or changed action design")
        if cfg["code"] != sha(Path(__file__).with_name("collect_response.py")):
            raise ValueError("Changed or unsupported collector")
        for filename in cfg["episodes"]:
            with np.load(directory/filename, allow_pickle=False) as z:
                task, group = str(z["task"]), str(z["group"])
                assert bool(z["verified"]) and GROUP[task] == group
                if group not in groups:
                    continue
                lookup = FIT if group in ("train", "validation") else range(len(WORLDS))
                np.testing.assert_array_equal(z["worlds"], [WORLDS[i] for i in lookup])
                n, count = len(z["tick"]), len(z["objects"])
                assert z["requested"].shape == (n, 4, H, 13)
                assert z["obj"].shape == (n, len(lookup), 4, H, count, 3)
                assert not z["flags"][..., 3].any()
                scene, method = int(z["scene"]), str(z["method"])
                uid = (task, scene, method)
                assert uid not in seen
                seen.add(uid)
                target = int(z["target"]) if count > 1 else 0
                for t, h in zip(z["tick"], z["state_sha"], strict=True):
                    metadata.append((*uid, int(t), str(h), target))
                for key in ("past", "requested", "prior_hand", "hand", "already", "flags"):
                    columns[key].append(z[key])
                for key, axis in (("prior_obj", -2), ("obj", -2), ("touch", -1), ("touch0", -1)):
                    columns[key].append(pad(z[key], axis))
                columns["size"].append(np.repeat(pad(z["size"], 0)[None], n, 0))
                columns["mask"].append(np.repeat((np.arange(K) < count)[None], n, 0))
    if not metadata:
        raise ValueError("Requested group is empty")
    arr = {k: np.concatenate(v) for k, v in columns.items()}
    assert all(len(v) == len(metadata) and np.isfinite(v).all() for v in arr.values())
    return metadata, arr


def predictor_inputs(data, indices, action):
    """Slice no outcome column. Pair every candidate with the same history."""
    return (data["past"][indices], data["prior_hand"][indices],
            data["prior_obj"][indices], data["size"][indices], data["mask"][indices],
            data["requested"][indices, action])


def realized(data, i, w, a):
    """Pinch displacement in 50 mm units, closure change and object displacement."""
    h = data["hand"][i, w, a]
    h0 = data["prior_hand"][i, -1, None]
    delta = h - h0
    hand = torch.cat((delta[..., 4:7] * 20., delta[..., 3:4]), -1)
    obj = (data["obj"][i, w, a] - data["prior_obj"][i, -1, None]) * 20.
    return hand, obj


class Bank:
    def __init__(self, folders, groups, device):
        self.meta, arrays = load_panel(folders, groups)
        self.data = {k: torch.as_tensor(v, device=device, dtype=torch.float32)
                     for k, v in arrays.items()}
        self.device = device
        self.n = len(self.meta)
        self.tasks = np.array([r[0] for r in self.meta])
        self.scenes = np.array([r[1] for r in self.meta])
        self.methods = np.array([r[2] for r in self.meta])
        self.names = np.array(sorted(set(self.tasks)))
        self.windows = {t: np.flatnonzero(self.tasks == t) for t in self.names}

    def idx(self, n):
        return torch.as_tensor(n, dtype=torch.long, device=self.device)

    def support(self, i, w, a):
        return predictor_inputs(self.data, i, a), realized(self.data, i, w, a)

    def queries(self, i, w):
        j, v = i.repeat_interleave(4), w.repeat_interleave(4)
        a = torch.arange(4, device=self.device).repeat(len(i))
        x = predictor_inputs(self.data, j, a)
        hand, obj = realized(self.data, j, v, a)
        touches = self.data["touch"][j, v, a] > 0
        pre = torch.cat(((self.data["touch0"][j] > 0)[:, None], touches[:, :-1]), dim=1)
        events = torch.stack([touches, touches & ~pre, touches & pre, ~touches & pre], -1).float()
        return x, (hand, obj, events)


def assign_support(train, query, rows, rng):
    """Sample a different task and numeric layout for every prior observation."""
    choices = np.empty(len(rows), dtype=np.int64)
    for task, seed in sorted({(query.tasks[j], query.scenes[j]) for j in rows}):
        take = np.flatnonzero((query.tasks[rows] == task) & (query.scenes[rows] == seed))
        allowed = np.flatnonzero((train.tasks != task) & (train.scenes != seed))
        if not len(allowed):
            raise ValueError("No disjoint calibration scene")
        choices[take] = rng.choice(allowed, size=len(take))
    return choices
