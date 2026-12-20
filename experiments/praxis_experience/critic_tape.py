"""Produce training-only continuation labels under the recorded future commands."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import os
from pathlib import Path
import shutil
from contact_tape import SETTINGS_SHA, sha, worker


def collect(root, out, workers):
    assert not os.environ.get("SLURM_JOB_GPUS")
    assert workers<=int(os.environ.get('SLURM_CPUS_PER_TASK',workers))
    source=root/'contact-scenes-v1'
    panel=root/'contact-fit-v1'
    settings=root/'option-b-capture-v2'/'settings.json'
    assert sha(settings)==SETTINGS_SHA and shutil.disk_usage(root).free>4*1024**3
    cfg=json.loads(settings.read_text())['config']
    info=json.loads((panel/'complete.json').read_text())
    assert info['training'] and set(info['roles'])=={'fit','select'}
    assert info['program']==sha(Path(__file__).with_name('contact_panel.py'))
    assert info['paths']==sha(source/'complete.json')
    ids={v['file']:v for v in json.loads((source/'complete.json').read_text())['rows'] if v['role'] in info['roles']}
    assert len(ids)==len(info['rows'])==136
    files=[]
    for row in info['rows']:
        name=row['file']
        src,tgt=source/name,panel/name
        assert sha(src)==ids[name]['sha'] and sha(tgt)==row['sha']
        files.append((cfg,src,tgt))
    dest=root/out
    dest.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        data=list(pool.map(worker,files))
    assert len(set(r['scene'] for r in data))==len(data)==len(ids)
    result=dict(rows=data,panel=sha(panel/'complete.json'),job=os.environ.get('SLURM_JOB_ID'),
                code={k:sha(Path(__file__).with_name(k)) for k in ('critic_tape.py','contact_tape.py')},
                settings=SETTINGS_SHA)
    with (dest/'complete.json').open('x') as file:
        json.dump(result,file,indent=2,allow_nan=False)
    print('Complete',len(data),sum(len(v['rows']) for v in data),sum(v['steps'] for v in data))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out')
    p.add_argument('--workers',type=int,default=8)
    collect(**vars(p.parse_args()))
