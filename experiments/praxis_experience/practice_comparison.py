"""Paired practice statistics and conditional intervals for motion transfer."""
from pathlib import Path
import argparse
import json
import numpy as np
from contact_probe import bootstrap, gate
from contact_results import read, batch, sha


def estimate(values):
    return dict(mean=float(np.mean(values)),interval=bootstrap(values))


def practice(raw,folder,d):
    assert sha(raw/"complete.json")==d['inputs'][raw.name]
    assert sha(folder/"practice.npz")==d['probabilities']
    a=batch(read(raw))
    scenes,idx=gate(a)
    assert (idx>=0).all() and len(scenes)==24
    with np.load(folder/"practice.npz",allow_pickle=False) as z:
        probability=z["probability"]
        policies={k:z[k] for k in z.files if k!="probability"}
    assert probability.shape==(len(scenes),6,2,16)
    policies["max_closure"]=np.eye(6)[a["requested"][idx,:,:,-1].mean(-1).argmax(1)]
    p=np.stack((1.-probability[:,:,0],probability[:,:,1]),2)
    acc=(p>.5).astype(float)+.5*(p==.5)
    brier=(1.-p)**2
    def score(v,w):
        return (v.mean(3)*w[:,:,None]).sum(1)
    choices=policies['learned']
    fa=score(acc,choices)
    fb=score(brier,choices)
    rows={}
    for k,w in policies.items():
        assert np.allclose(w.sum(-1),1.)
        x=score(acc,w)
        b=score(brier,w)
        if k!='max_closure':
            row=d["practice"]["recognition"]["1"][k]
            np.testing.assert_allclose([x.mean(),b.mean()],[row['accuracy'],row['brier']],atol=1.e-12)
        rows[k]=dict(accuracy=estimate(x.mean(1)),by_setting=x.mean(0).tolist(),
                     brier=estimate(b.mean(1)),chance_count=int((x.mean(1)==.5).sum()),
                     same_choice=int(np.all(w==choices,axis=1).sum()),
                     accuracy_gain=estimate((fa-x).mean(1)),brier_gain=estimate((b-fb).mean(1)))
    return rows


def intervals(data):
    out={}
    axes={"target_task":9,"practice_layout":24}
    for menu,rows in data.items():
        t=rows['transfer']
        key="matched/learned"
        out[menu]={}
        for comparator in ('prior','label','matched/original','matched/tighter','matched/uniform','swapped/learned'):
            result={}
            for axis,n in axes.items():
                name="mean_by_"+axis
                e=np.array(t[key][name])
                assert e.shape==(n,2)
                cols=['path_mm','path_mse']
                if name in t[comparator]:
                    reference=np.array(t[comparator][name])
                elif axis=='practice_layout':
                    reference=np.array([t[comparator][m] for m in cols])
                else:
                    # A true label or the prior needs no source. Recover the
                    # corresponding per-task path score for the Euclidean error.
                    k='contrast_ensemble' if comparator=='label' else 'no_information'
                    reference=np.array(rows['by_task'][k])[:,3:4]
                    e=e[:,:1]
                gains=reference-e
                result[axis]={}
                for j in range(e.shape[1]):
                    f=cols[j]
                    np.testing.assert_allclose(gains[:,j].mean(),t[comparator][f]-t[key][f],atol=2.e-5)
                    result[axis][f]=estimate(gains[:,j])
            out[menu][comparator]=result
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('raw','folder','dest'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    d=json.loads((a.folder/'summary.json').read_text())
    result=dict(practice=practice(a.raw,a.folder,d),transfer=intervals(d['evaluation']))
    with a.dest.open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write('\n')
    print(result["practice"]["learned"])
    print("Closure agreement",result['practice']['max_closure']['same_choice'])
    for menu,v in result['transfer'].items():
        for k in ('prior','matched/original','matched/uniform'):
            print(menu,k,[(a,entry['path_mm']) for a,entry in v[k].items()])
