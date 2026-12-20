"""Run independent matched final critic trials from the new unmodified Praxis scenes."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from pathlib import Path
import argparse
import json
import os
import shutil

from critic_scenes import plan,filename
from contact_panel import worker,sha,SETTINGS_SHA


def collect(root,src,out,roles,workers):
    assert not os.environ.get("SLURM_JOB_GPUS")
    assert workers<=int(os.environ.get("SLURM_CPUS_PER_TASK",workers))
    assert shutil.disk_usage(root).free>5*1024**3
    settings=root/"option-b-capture-v2/settings.json"
    assert sha(settings)==SETTINGS_SHA
    cfg=json.loads(settings.read_text())["config"]
    path=root/src
    run=json.loads((path/"complete.json").read_text())
    for key,value in run["code"].items():
        assert sha(Path(__file__).with_name(key))==value
    assert [(z["role"],z["task"],z["scene"]) for z in run["rows"]]==list(plan())
    selected=[z for z in run["rows"] if z["role"] in roles]
    assert selected and len(roles)==1 and roles[0] in ("fresh","calibrate")
    dest=root/out
    dest.mkdir(exist_ok=False)
    groups=defaultdict(list)
    for z in selected:
        name=filename(z["role"],z["task"],z["scene"])
        assert name==z["file"] and sha(path/name)==z["sha"]
        groups[z["task"]].append(path/name)
    jobs=[(cfg,t,seq[j:j+2],dest) for t,seq in groups.items() for j in range(0,len(seq),2)]
    with ProcessPoolExecutor(max_workers=min(workers,len(jobs))) as pool:
        batches=list(pool.map(worker,jobs))
    rows=[e for b in batches for e in b]
    assert len(rows)==len(selected)
    info=dict(rows=rows,ticks=sum(z["ticks"] for z in rows),checked=sum(z["checked"] for z in rows),
              program=sha(Path(__file__).with_name("contact_panel.py")),paths=sha(path/"complete.json"),
              settings=SETTINGS_SHA,design=sha(Path(__file__).with_name("CONTACT_EVALUATION.md")),
              specification=sha(Path(__file__).with_name("CONTACT_TRANSFER.md")),
              collector=sha(Path(__file__)),job=os.environ["SLURM_JOB_ID"],roles=roles,
              training="fresh" not in roles)
    print("Total",len(rows),info["ticks"],info["checked"])
    (dest/"complete.json").write_text(json.dumps(info,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("src")
    p.add_argument("out")
    p.add_argument("--roles",nargs="+",choices=["fresh","calibrate"],required=True)
    p.add_argument("--workers",type=int,default=8)
    collect(**vars(p.parse_args()))
