"""Bind a timing decision to its checked state, commands and future trajectory."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from collect_response import SETTINGS_SHA,sha
from contact_scenes import plan
from critic_data import windows
from window_gru import H, END, SCALE, commands, encode

SURFACES = (("base",1.),("low",.35),("high",1.6))
HERE = Path(__file__).parent


def read(path):
    return json.loads(Path(path).read_text())


def inputs(runs, split):
    roles={"fit":("fit","select"),"test":("test",)}[split]
    panel = runs/f"contact-{split}-v1"
    records,x = windows(panel,roles)
    expected = sorted((r,t,s) for r,t,s in plan() if r in roles)
    assert [(r["role"],r["task"],r["scene"]) for r in records]==expected
    assert all(row["index"]==i for i,row in enumerate(records))
    x["requested"] = x["requested"][:,0]
    encoded,closest = encode(**x)
    return SimpleNamespace(x=x, features=encoded, nearest=closest, split=split, records=records,
        scenes=np.array([r["scene"] for r in records]), tasks=np.array([r["task"] for r in records]),
        roles=np.array([r["role"] for r in records]), manifest=sha(panel/"complete.json"))


def one(z, record, nearest, x, index, mu, cmd):
    assert (str(z["role"]),str(z["task"]),int(z["scene"]),int(z["first"]))==(
            record["role"],record["task"],record["scene"],record["tick"])
    assert (str(z["source"]),str(z["panel"])) == (record["source_sha"],record["panel_sha"])
    assert float(z["friction"])==mu and int(z["remaining"])>=24
    assert np.array_equal(z["delays"],np.arange(5)) and np.array_equal(z["offsets"],np.arange(5))
    k = int(x["mask"][index].sum())
    for key in ("prior_hand","past","requested"):
        np.testing.assert_array_equal(z[key],x[key][index])
    np.testing.assert_array_equal(z["size"],x["size"][index,:k].astype("f4"))
    np.testing.assert_array_equal(z["prior_obj"],x["prior_obj"][index,:,:k])
    np.testing.assert_array_equal(cmd,z["physical"][:,:,:H])
    np.testing.assert_array_equal(z["valid"],np.arange(END)<int(z["remaining"]))
    assert nearest<k
    y = z["success"]
    hit = z["hits"]
    np.testing.assert_array_equal(y,hit>0)
    touch = z["touch"][...,nearest]
    fingers = np.stack([(touch&1)>0,(touch&2)>0],axis=-1)
    state = np.concatenate([z["hand_delta"][...,4:7]*SCALE,
                            z["obj_delta"][...,nearest,:]*SCALE,fingers],axis=-1)
    assert state.shape==(5,5,END,8) and np.isfinite(state).all()
    assert not np.any(state[:,:,~z["valid"]])
    return dict(success=y,state=state,valid=z["valid"],estimate=z["estimate"],
                hits=hit,retained=z["retained"],continuous=z["continuous_retention"],late=z["late_success"])


def physical(runs, before):
    physical,provenance = {},{}
    commands0 = commands(before.x["past"], before.x["requested"])
    for surface,mu in SURFACES:
        folder = runs/f"window-{before.split}-{surface}-v1"
        meta = read(folder/"complete.json")
        assert meta["format"]=="timing-window-v1" and meta["code"]==sha(HERE/"timing_window.py")
        assert (meta["panel"],meta["settings"],meta["friction"])==(before.manifest,SETTINGS_SHA,mu)
        assert meta["source"]==sha(runs/"contact-scenes-v1/complete.json")
        assert meta["lag_name"]==f"lag-{before.split}-{surface}-v1"
        assert meta["lag"]==sha(runs/meta["lag_name"]/"complete.json")
        assert all(sha(HERE/k)==v for k,v in meta["programs"].items())
        assert meta["window"]==END and meta["feedback_tick"]==H
        assert len(meta["rows"])==len(before.records)==meta["eligible"]
        rows={r["scene"]:r for r in meta["rows"]}
        assert len(rows)==len(before.records)
        provenance[folder.name]=sha(folder/"complete.json")
        pack=[]
        for i,r in enumerate(before.records):
            row = rows[r["scene"]]
            assert row["file"]==r["source"] and Path(row["file"]).name==row["file"]
            file = folder/row["file"]
            assert row["sha"]==sha(file)
            with np.load(file,allow_pickle=False) as z:
                pack.append(one(z,r,before.nearest[i],before.x,i,mu,commands0[i]))
        for name in pack[0]:
            physical.setdefault(name,[]).append(np.stack([b[name] for b in pack]))
    mask = physical.pop("valid")
    assert all(np.array_equal(m,mask[0]) for m in mask)
    out = {key: np.stack(v,axis=3) for key,v in physical.items()}
    return SimpleNamespace(provenance=provenance,valid=mask[0],**out)
