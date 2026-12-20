"""Paired metrics, layout uncertainty and frozen checkpoint integrity."""
import json

import numpy as np
import pytest
import torch

import score_adversarial as sa
from contact_model import metrics,combined


def test_low_high_effect_and_padding():
    y = torch.zeros(1,2,12,2,3,dtype=torch.float64)
    y[:,1,:,0,2] = 4/50
    y[:,:,:,1,:] = 999
    p = torch.zeros_like(y)
    p[:,0,:,0,2] = 1/50
    p[:,1,:,0,2] = 2/50
    out = sa.errors(p,y,torch.tensor([[1.,0.]]))[0]
    np.testing.assert_allclose(out,[1.5,1,2,3,4,1,2.5,9,16,-3],atol=1e-10)
    swapped = sa.errors(p.flip(1),y,torch.tensor([[1.,0.]]))[0]
    assert swapped[3].item() == pytest.approx(5.)


def test_same_metric_as_validation():
    rng = torch.Generator().manual_seed(17)
    y = torch.randn(3,2,12,2,3,generator=rng,dtype=torch.float64)
    out = (y[:,0],y[:,1],None)
    mask = torch.tensor([[1.,0.],[1.,1.],[1.,0.]])
    z = sa.errors(combined(out),y,mask)
    torch.testing.assert_close(z[:,[4,3,0,7,5]],metrics(out,y,mask))


def test_paired_layout_and_task_weights():
    # Two unequal-length layouts for A, one for B. Both seeds share each layout.
    a = dict(task=np.array(["A","A","A","B"]),scene=np.array([1,1,2,3]))
    values = np.zeros((2,4,6,len(sa.COLUMNS)))
    values[0,:,:,0] = np.array([0,2,5,9])[:,None]
    values[1,:,:,0] = values[0,:,:,0]+2
    values[:,:,2:,0] += 3
    shared = np.arange(4)[None,:,None,None]*100
    raw = dict(adversarial=values+shared,supervised=np.zeros_like(values)+shared,
               adversarial_last=values,supervised_last=values)
    z = sa.summarize(a,raw,[1,2],repeats=1000)
    def metric(menu,kind="adversarial_minus_supervised"):
        return z["menus"][menu]["paired"][kind]["path_mm"]
    m = metric("original")
    assert m["mean"] == 7
    assert m["by_task"] == {"A":4,"B":10}
    assert m["by_seed"] == {"1":6,"2":8}
    assert m["interval"] == [6,8]
    assert metric("additional")["mean"] == 10
    assert metric("all")["mean"] == 9
    assert metric("all","adversarial_last_minus_supervised_last")["interval"] == [0,0]
    json.dumps(z,allow_nan=False)


@pytest.fixture
def checkpoint(tmp_path):
    name,seed = "supervised",1729
    root = tmp_path/f"{name}-{seed}"
    root.mkdir()
    setup = dict(programs=sa.fit.version(),selection="path_mm",validation_actions=6,
                 contrast_weight=0.,jitter_mm=.5,warmup=200,full_weight_at=500,max_weight=.01,
                 interval=100)
    (tmp_path/"settings.json").write_text(json.dumps(setup))
    g,d = sa.SurfaceMotion(),sa.MotionDiscriminator()
    for label,step in (("best",100),("last",200)):
        torch.save(dict(weights=g.state_dict(),discriminator=d.state_dict(),
                        variant=name,seed=seed,step=step),root/f"{label}.pt")
    record = dict(variant=name,seed=seed,best_step=100,best_score=4.,steps=200,
                  parameters=sum(p.numel() for p in g.parameters()),
                  discriminator_parameters=sum(p.numel() for p in d.parameters()),
                  best_sha=sa.sha(root/"best.pt"),last_sha=sa.sha(root/"last.pt"))
    rows = [dict(path_mm=x,score=x,step=100*i,adversarial_weight=0.)
            for i,x in enumerate((7.,4.,4.))]
    (root/"complete.json").write_text(json.dumps(dict(**record,validation=rows)))
    (tmp_path/"complete.json").write_text(json.dumps(dict(
        fits=[record],settings=sa.sha(tmp_path/"settings.json"))))
    return tmp_path,root


def test_load_frozen_and_tamper_rejection(checkpoint):
    path,root = checkpoint
    before = torch.random.get_rng_state()
    g,d = sa.load_pair(path,"supervised",1729)
    torch.testing.assert_close(torch.random.get_rng_state(),before)
    assert all(not m.training and all(not v.requires_grad for v in m.parameters()) for m in (g,d))
    with pytest.raises(ValueError,match="Missing"):
        sa.load_pair(path,"adversarial",1729)
    (root/"best.pt").write_bytes(b"tampered")
    with pytest.raises(ValueError,match="digest"):
        sa.load_pair(path,"supervised",1729)


def test_invalid_selection_and_program_version(checkpoint,monkeypatch):
    path,root = checkpoint
    report = sa.manifest(root)
    report["validation"][0].update(score=1.,path_mm=1.)
    (root/"complete.json").write_text(json.dumps(report))
    with pytest.raises(ValueError,match="minimum"):
        sa.load_pair(path,"supervised",1729)
    monkeypatch.setattr(sa.fit,"version",lambda:{})
    with pytest.raises(ValueError,match="version"):
        sa.load_pair(path,"supervised",1729)
