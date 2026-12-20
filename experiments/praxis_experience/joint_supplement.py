"""Attach the mixture follow-up to the original simulator without changing the sealed results."""
import argparse
import json
from pathlib import Path
import numpy as np
from joint_schedule import check,sha,MIX

READOUT="82c4d6c91ec11d4197372f4ebfe41027d637add68af072f7c51347067dbd2154"


def supplement(base,dest):
    folder=base/"joint-readout-v1"
    mix=base/"joint-mixture-followup-v2"
    check(sha(folder/"complete.json")==READOUT and sha(mix/"complete.json")==MIX,"Unexpected parent")
    original=json.loads((folder/"complete.json").read_text())
    new=json.loads((mix/"complete.json").read_text())
    check(new["readout"]==READOUT and new["targets"]==original["targets"] and
          new["tasks"]==original["task"],"The supplementary and primary panels differ")
    for src,info in ((folder,original),(mix,new)):
        check(sha(src/"estimates.npz")==info["estimates"],"Estimates changed")
    with np.load(folder/"estimates.npz") as a,np.load(mix/"estimates.npz") as b:
        choices={k:a[k] for k in ("original","informed")}
        for k in ("mixture","best_mixture","active_mixture"):
            choices[k]=b[k]
    check(all(v.shape==(54,25,2,7) and np.isfinite(v).all() for v in choices.values()),"Unknown motor estimate")
    dest.mkdir(exist_ok=False)
    np.savez_compressed(dest/"estimates.npz",**choices)
    meta={k:original[k] for k in ("lock","source","targets","task")}
    meta.update(parent=READOUT,follow_up=MIX,methods=list(choices),estimates=sha(dest/"estimates.npz"),
                programs={**original["programs"],"joint_supplement.py":sha(Path(__file__))})
    (dest/"complete.json").write_text(json.dumps(meta,sort_keys=True,indent=2)+"\n")
    print(sha(dest/"complete.json"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("dest",type=Path)
    supplement(**vars(p.parse_args()))
