"""Predeclare matched local movement and compensation tests for Praxis replays.

A target call starts at an exactly restored state. We perturb one command
channel from this instant onward. The goal is to preserve nominal physical
motion under this perturbation. Nominal outcomes and all simulator labels for
the test call are available only to the scorer. Preserving a failed motion
can preserve a failure. This is an intervention assay, not a task-success test.
"""
from __future__ import annotations
from pathlib import Path
import argparse
import json
import numpy as np

from grip_replay import ALPHA, FIT, NOMINAL, UNCHANGED, WORLDS
from grip_transfer import plan, read, TASKS, TEST
from native_panel import load_data
from surface_analysis import sha

H=12
FORESTS=(41028,81834,71235)
PRIMARY="effects"
MODES=("history","video","feedback")
METRICS=("forecast","effects","preserve","regret","fraction_better")
# Absolute discrepancy of one call's outcome from its nominal execution.
# Report all calls. The informative subset uses counterfactual labels only
# after scoring and does not determine which calls receive an intervention.
SENSITIVITY=1.
KNOWN=np.array(WORLDS)[:,1]
LEVELS=np.unique(np.array(FIT)[:,1])


def freeze(root,out):
    out.mkdir(parents=True,exist_ok=False)
    p=load_data(root/"audit")
    decisions=plan(read(root/"grip"))
    groups=np.unique(p.group[p.split=="eval"])
    source={(s["target"],s["seed"]):s for s in decisions}
    selected=[source[(p.meta[g]["task"],p.meta[g]["scene"])] for g in groups]
    assert len(selected)==len(groups)==16
    assert all(s["source"]!=s["target"] for s in selected)
    cases=np.flatnonzero(np.isin(p.group,groups))
    assert len(cases)==252
    idx=np.searchsorted(groups,p.group[cases])
    estimates={k:np.stack([s[k][TEST] for s in selected])[idx] for k in ("ratio","pred")}
    # Check that source fits exclude the target task and held-out scene IDs.
    tr=p.split=="train"
    for t in TASKS:
        assert len(np.unique(p.group[tr&(p.task==t)]))==32
    assert set(p.seed[tr]).isdisjoint(p.seed[cases])
    np.savez_compressed(out/"transfer.npz",index=cases,source=np.array([s["source"] for s in selected])[idx],
             **estimates,**{k:np.stack([s["choices"][k][TEST] for s in selected])[idx]
                          for k in selected[0]["choices"]})
    spec=dict(h=H,additional=[3,6,18],cases=len(cases),source_split="train",transfer="other_task",
        episodes=len(groups),seeds=np.unique(p.seed[cases]).tolist(),
        primary="Mean Euclidean error in pairwise 3D object motion changes over ten pairs of gripper command strengths.",
        secondary="Largest displacement from nominal object positions after a transfer episode calibrates gain.",
        fit_regimes=FIT,heldout=[WORLDS[i] for i in TEST],nominal=NOMINAL,baseline=UNCHANGED,
        models=list(MODES),forest_seeds=list(FORESTS),threshold_after_scoring_mm=SENSITIVITY,
        multipliers=ALPHA,gain_interpolation="piecewise linear in estimated gain, average over pad friction",
        labels="position supervision from source simulator only, opposite task and separate source scenes",
        targets="outcomes, pairwise action effects and discrepancy with nominal under each candidate",
        comparisons=["video minus history","feedback minus video","video minus zero change",
            "expected discrepancy choice minus direct command matching","matched minus opposite-gain support"],
        aggregation="average objects, choices and environments within each call, then calls within episode, then equal episode weights",
        precision="paired scene bootstrap, eight independent scene indices and matched tasks",
        controls=["zero change","raw","constant","stale","direct","supervised","physical",
             "known_gain","gain_command","exact_command","oracle"],
        code={f:sha(Path(__file__).with_name(f)) for f in ("effect_protocol.py","local_branches.py",
              "grip_replay.py","grip_transfer.py","online_feedback.py","image_tracks.py")},
        prior=sha(out/"transfer.npz"))
    (out/"protocol.json").write_text(json.dumps(spec,indent=2,allow_nan=False)+"\n")
    print(sha(out/"protocol.json"),"cases",len(cases))


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("root",type=Path)
    arg.add_argument("out",type=Path)
    a=arg.parse_args()
    freeze(a.root,a.out)
