"""Specify what it means for a forecast to improve learning from one trial.

Compare four predictors on identical rows and command options. Each pair
receives or omits the original video, and each pair receives or omits the
measured consequence of executing the original command once. The interaction
of these factors estimates whether the video increases the value of experience.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from arm_branches import FIT,NOVEL,PROBES,QUERY,MOVES,HORIZONS,RADIUS,PHASE
from native_panel import load_data
from surface_analysis import sha

H=12
SEEDS=(804921,134221,75769)
PROBE=0
PAIRS=("x","y","z","clock")
TEST=tuple(range(len(FIT),len(FIT)+len(NOVEL)))
KNOWN=tuple(range(len(FIT)))
MODES=("prior","prior_video","experience","experience_video","residual",
       "proprio","proprio_video","matched_prior","matched_experience","perfect_observation")
SCOPES=("other","same","pooled")
CONTRASTS=(("prior","experience"),("prior_video","experience_video"),
           ("experience","experience_video"),("prior","prior_video"),
           ("experience_video","residual"),("proprio","proprio_video"),
           ("experience","perfect_observation"),("proprio","experience"),
           ("matched_experience","experience_video"),("matched_prior","prior_video"),
           ("zero","experience_video"),("unchanged","experience_video"))
# Positive values of the following linear combination of errors mean the
# reduction from one trial is larger with forecast data than without it.
INTERACTION={"prior_video":1,"experience_video":-1,"prior":-1,"experience":1}
DEADBAND=5.


def freeze(root,dest):
    p=load_data(root/"audit")
    test=p.split=="eval"
    assert len(p.group)==1393 and test.sum()==252
    assert not set(p.seed[test])&set(p.seed[p.split=="train"])
    defs=dict(horizon=H,other_horizons=[h for h in HORIZONS if h!=H],trees=80,seeds=SEEDS,
        intervention_mm=1000*RADIUS,timing_ticks=PHASE,fit=FIT,novel=NOVEL,probes=PROBES,
        primary_probe=MOVES[PROBE],query=QUERY,paired=PAIRS,deadband_mm=DEADBAND,
        primary_training="other task, original training episodes only",modes=MODES,scopes=SCOPES,
        primary_measure="mean Euclidean error in pairwise 3D displacement differences, mm",
        primary_contrast=INTERACTION,sign="positive means video increases the benefit of experience",
        secondary_contrasts=CONTRASTS,decision="minimize and maximize largest movable object travel on separate resets",
        action_selection="predict travel for each alternative, split ties equally",
        matching="the original proposal is the only measurement compared directly to its video",
        support="one original rollout through the stated horizon, arm and finger sensors plus ideal rounded image-plane displacements",
        diagnostic="proprio uses arm and finger alone, perfect observation uses measured 3D displacement",
        weighting="objects then contrasts, test conditions and decisions within episodes, episodes within paired scene",
        inference="paired bootstrap over eight scene identifiers, descriptive, shared original states",
        counts=dict(test_windows=int(test.sum()),test_episodes=int(np.unique(p.group[test]).size)),
        original_states={m["name"]:m["digest"] for m in p.meta},
        source={n:sha(Path(__file__).with_name(n)) for n in
              ("arm_branches.py","arm_protocol.py","native_panel.py","online_feedback.py")})
    dest.mkdir(exist_ok=False,parents=True)
    plan=dest/"protocol.json"
    plan.write_text(json.dumps(defs,indent=2,allow_nan=False)+"\n")
    print(sha(plan))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("dest",type=Path)
    args=p.parse_args()
    freeze(args.root,args.dest)
