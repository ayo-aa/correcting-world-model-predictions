"""Qualify a one-card L40 or L40S with six frozen BF16 expert banks held on the host."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
from unittest.mock import patch
import torch
import single_device as single
from collect_response import sha

LAYERS=tuple(f"backbone.decoder.core.blocks.{i}.ffn" for i in range(1,7))
KEYS=frozenset(f"{s}.routed.{p}" for s in LAYERS for p in single.FIELDS)


def guard(host,free):
    single.require(host["limit"] and host["limit"]>=27*single.GIB,"Request 27 GiB or more of CPU memory")
    single.require(host["available"] and host["available"]>=25*single.GIB,"Need 25 GiB of usable CPU memory")
    single.require(free>=43*single.GIB,"Need 43 GiB free on the assigned Ada card")


@contextmanager
def placement():
    with patch.multiple(single,LAYERS=LAYERS,HOST_KEYS=KEYS,_guard=guard):
        yield


def run(root):
    name=torch.cuda.get_device_name(0)
    single.require(torch.cuda.device_count()==1 and name in ("NVIDIA L40","NVIDIA L40S"),
                   "Use one L40 or L40S for this qualification")
    tag=dict(device=name,program=sha(Path(__file__)),base=sha(Path(single.__file__)),banks=LAYERS,
             precision="BF16",size=len(LAYERS)*single.BANK_BYTES)
    print("Ada qualification",tag,flush=True)
    with placement():
        report=single.qualify(root)
    single.require(report["completed"] and report["host_bytes"]==tag["size"] and
                   report["live"]["status"]=="completed","Incomplete Ada placement or recording")
    out=root/"runs"/("praxis-device-"+os.environ["SLURM_JOB_ID"])
    tag["report"]=sha(out/"single.json")
    with (out/"ada.json").open("x") as f:
        json.dump(tag,f,indent=2)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    run(parser.parse_args().root)
