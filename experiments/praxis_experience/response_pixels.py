"""Locate visible colored objects and measure 2D displacement in actual frames.

The tracker sees only the raw exterior image and the requested hand path.
Object labels and simulated poses enter diagnostics after the measurements.
Estimated effects in mm are mapped to pixels using the local camera projection
at the measured pinch location. An occluded track falls back to grip feedback.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from response_data import MOVES, Q, hand_position, sha
from response_views import spec, SAMPLES
from image_tracks import project


COLORS = ("red", "green", "blue", "yellow", "purple")


def regions(image):
    """Label the largest 8-connected area for each supported color."""
    if image.shape != (224, 416, 3) or image.dtype != np.uint8:
        raise ValueError("Use an exterior tile from the deployed observation pipeline")
    x = image.astype(np.int16)
    r, g, b = np.moveaxis(x, 2, 0)
    masks = (
        (r >= 40) & (r >= 1.65*np.maximum(g, b)) & (r-np.maximum(g, b) >= 21),
        (g >= 40) & (g >= 1.35*np.maximum(r, b)) & (g-np.maximum(r, b) >= 21),
        (b >= 40) & (b >= 1.35*g) & (b >= 1.65*r) & (b-np.maximum(r, g) >= 21),
        (r >= 50) & (g >= 50) & (r >= .95*g) & (r < 1.28*g) & (g >= 1.65*b) & (g-b >= 22),
        (b >= 40) & (b >= 1.05*r) & (b < 1.65*r) & (r >= 1.45*g) & (b-r >= 5),
    )
    table = np.zeros((len(COLORS), 4), float)
    for i, mask in enumerate(masks):
        n = mask.sum()
        if n < 5:
            continue
        lab, _ = ndimage.label(mask, np.ones((3, 3), int))
        areas = np.bincount(lab.ravel())[1:]
        chosen = int(areas.argmax())+1
        y, x = np.where(lab == chosen)
        if 5 <= len(x) <= 20000:
            table[i] = [x.mean(), y.mean(), len(x), len(x)/n]
    return table


def inspect_frames(paths, images):
    """Associate one color before anticipating the effect of a changed action."""
    assert images.shape[1:] == (1+Q*len(SAMPLES), 224, 416, 3)
    start = np.stack([regions(row[0]) for row in images])
    distances = np.linalg.norm(start[:, None, :, :2]-paths[:, :, None], axis=-1).min(1)
    gap = np.where(start[:, :, 2] > 0., distances, np.inf)
    which = gap.argmin(1)
    on = np.isfinite(gap.min(1))
    origin = start[np.arange(len(start)), which]
    motion = np.zeros((len(start), Q, 2, 2))
    seen = np.zeros((len(start), Q, 2), bool)
    area = np.zeros((len(start), Q, 2))
    for i in np.flatnonzero(on):
        for j, frame in enumerate(images[i, 1:]):
            f = regions(frame)[which[i]]
            a, b = divmod(j, 2)
            if f[2] > 0:
                seen[i, a, b] = True
                motion[i, a, b] = f[:2]-origin[i, :2]
                area[i, a, b] = f[2]
    assert np.isfinite(motion).all()
    return dict(motion=motion, seen=seen, area=area, color=np.where(on, np.array(COLORS)[which], ""),
                start=origin, initially=on, gap=distances[np.arange(len(start)), which])


def paths(p):
    pinch = np.stack([hand_position(a) for a in p["palm"]])
    return project(pinch[:, None]+np.concatenate(
        [np.zeros_like(pinch[:, None]), p["request"][:, 0]/1000.], axis=1))


def jacobian(p):
    """Convert a displacement in mm to pixels around the observed pinch point."""
    pinch = np.stack([hand_position(a) for a in p["palm"]])
    off = np.eye(3)[None]*.0005
    return (project(pinch[:, None]+off)-project(pinch[:, None]-off)).transpose(0, 2, 1)


def measure(root, p, kind, out):
    folder = root/("rgb-"+kind)
    out.mkdir(exist_ok=True, parents=True)
    protocol = json.dumps(spec(), indent=2, sort_keys=True)+"\n"
    import hashlib
    digest = hashlib.sha256(protocol.encode()).hexdigest()
    pres = paths(p)
    names = [f"{t}-{s}"+(f"-{k}" if kind == "cross" else "")+".npz"
             for t, s, k in zip(p["task"], p["scene"], p["call"], strict=True)]
    for path in sorted(folder.glob("*.npz")):
        ix = np.where(np.array(names) == path.name)[0]
        if not len(ix):
            continue
        dest = out/path.name
        source = root/("cross" if kind == "cross" else "tapes")/path.name
        response = root/("cross-contact" if kind == "cross" else "contacts")/path.name
        if dest.exists():
            with np.load(dest, allow_pickle=False) as old:
                if str(old["identity"]) != sha(path) or str(old["code"]) != sha(__file__):
                    raise ValueError("Image source or tracker changed")
            continue
        with np.load(path, allow_pickle=False) as f:
            assert str(f["source"]) == sha(source) and str(f["response"]) == sha(response)
            assert str(f["protocol"]) == digest
            np.testing.assert_array_equal(f["moves"], MOVES)
            np.testing.assert_array_equal(f["times"], SAMPLES)
            if kind == "cross":
                np.testing.assert_array_equal(f["ids"], p["cell"][ix])
            else:
                np.testing.assert_array_equal(f["ids"], np.maximum(0, 24*p["call"][ix]-3))
            images = f["images"]
            assert images.shape == (len(ix), 13, 224, 416, 3)
            # The H100 archive and the current Mesa renderer may differ by
            # small RGB values at edges. CPU input checks require equality.
            front = images[:, 0].reshape(len(ix), 14, 16, 26, 16, 3)
            thumb = np.rint(front.mean((2, 4)))
            error = np.abs(p["now"][ix, :, :26].astype(float)-thumb).mean((1, 2, 3))
            assert np.max(error) < (1.e-8 if kind == "cross" else 2.)
            data = inspect_frames(pres[ix], images)
            np.savez_compressed(dest, **data, code=sha(__file__), identity=sha(path), mae=error,
                                scene=p["scene"][ix], task=p["task"][ix], call=p["call"][ix],
                                cell=p["cell"][ix], job=f["job"])
            print(path.name, len(ix), "mean initial drift", float(error.mean()), flush=True)


def load(folder, p):
    index = {tuple(q): j for j, q in enumerate(zip(p["task"], p["scene"], p["call"], p["cell"], strict=True))}
    acc, ids = {}, []
    for path in sorted(folder.glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            assert str(data["code"]) == sha(__file__)
            keys = zip(data["task"], data["scene"], data["call"], data["cell"], strict=True)
            rows = np.array([index.get(k, -1) for k in keys])
            if (rows < 0).all():
                continue
            assert (rows >= 0).all()
            ids.extend(rows.tolist())
            for field in ("motion", "seen", "area", "color", "start", "initially", "gap", "mae"):
                acc.setdefault(field, []).append(data[field])
    if sorted(ids) != list(range(len(index))):
        raise ValueError("Missing or duplicate camera data")
    order = np.argsort(ids)
    return {key: np.concatenate(rows)[order] for key, rows in acc.items()}


if __name__ == "__main__":
    from response_data import archive_trials, new_trials, stack
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("root", type=Path)
    a.add_argument("kind", choices=("support", "cross"))
    a.add_argument("out", type=Path)
    opt = a.parse_args()
    rows = (archive_trials(opt.root) if opt.kind == "support" else
            new_trials(opt.root, opt.root/"response-locked"/"contacts"))
    measure(opt.root, stack(rows), opt.kind, opt.out)
