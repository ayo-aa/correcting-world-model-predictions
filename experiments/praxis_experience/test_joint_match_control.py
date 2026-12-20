"""Compare the feedforward control and original GRU on identical generated draws."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

import joint_match as match
import joint_match_control as control
import joint_model as jm
from test_joint_match import toy


def inputs():
    u,y,p = toy()
    task = (np.arange(4)[None,:]+np.arange(len(u))[:,None])%6
    return jm.batch_data((u,y,p,task),"cpu")


def parameters(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


@pytest.mark.parametrize("seed",match.SEEDS)
def test_exact_capacity_and_identical_heads(seed):
    torch.manual_seed(seed)
    gru = match.Matcher()
    torch.manual_seed(seed)
    mlp = control.FeedForward()
    assert not any(isinstance(m,torch.nn.RNNBase) for m in mlp.modules())
    assert parameters(gru) == parameters(mlp) == 3921
    assert parameters(gru.encode) == parameters(mlp.encode)+mlp.pool.numel() == 3096
    assert sum(m.weight.numel() for m in mlp.encode if isinstance(m,torch.nn.Linear)) == 3*(17+24)*24
    for name,tensor in gru.state_dict().items():
        if name.startswith(("vote.","read.")):
            assert torch.equal(tensor,mlp.state_dict()[name])


@pytest.mark.parametrize("k",[2,12])
def test_activity_input_features_and_gradients(k):
    torch.manual_seed(1190)
    data = match.sample(inputs(),128,k,torch.Generator().manual_seed(910))
    model = control.FeedForward()
    seen = []
    hook = model.encode.register_forward_pre_hook(lambda layer,args:seen.append(args[0].detach().clone()))
    pred = model(*data[:3])
    hook.remove()
    assert torch.equal(seen[0],match.features(*data[:3]))
    assert seen[0].shape == (128*7,k,17)
    torch.nn.functional.binary_cross_entropy_with_logits(pred,data[-1]).backward()
    active = sum(int(torch.count_nonzero(p.grad)) for p in model.parameters())
    assert active == 3921
    torch.testing.assert_close(model.aggregate(seen[0]),model.aggregate(seen[0].flip(1)))


def test_original_optimizer_pair_stream_and_selection_reproduced():
    torch.set_num_threads(1)
    data = inputs()
    valid = [match.sample(data,42,k,torch.Generator().manual_seed(107)) for k in [2,12]]
    seed,steps,batch,every = 71231,10,24,2
    args = (seed,data,valid,steps,batch,every)
    reference,weights = match.one(*args,device="cpu")
    ident,refit = control.one(*args,model=match.Matcher)
    candidate,_ = control.one(*args)
    for key in ("metrics","loss","best","parameters"):
        assert ident[key] == reference[key]
    assert all(torch.equal(weights[k],refit[k]) for k in weights)
    # Draw all examples again, bypassing both training functions.
    generator = torch.Generator().manual_seed(seed+1)
    digest = hashlib.sha256()
    for step in range(1,steps+1):
        data_batch = match.sample(data,batch,2 if step%2 else 12,generator)
        control.fingerprint(digest,data_batch)
    assert ident["draws"] == candidate["draws"] == digest.hexdigest()
    score,selected = min((np.mean(row[1:]),row[0]) for row in candidate["metrics"])
    assert selected == candidate["best"] and score == candidate["loss"]


def test_permutation_and_no_future_target_use_at_twelve():
    import joint_recall as study
    torch.manual_seed(811)
    u,y,p = toy()
    u,y,p = u[:12,0],y[:12,0],p[:12,1]
    nets = [control.FeedForward().eval()]
    score = match.log_ratio(nets,u,y,p)
    order = [2,0,1]
    np.testing.assert_allclose(score[:,order],match.log_ratio(nets,u,y,p[:,order]),atol=2e-6)
    flag,slot = study.labels(12)
    summary,_,prob = control.development(score,flag,slot,None,p,None,None)
    assert not any(k.endswith("mrad") for k in summary)
    np.testing.assert_allclose(prob.sum(1),1.)
    assert summary["return_n"] == summary["novel_n"] == 6


def test_saved_control_manifest_and_validation():
    if "JOINT_MATCH_CONTROL_T" not in os.environ:
        pytest.skip("Set JOINT_MATCH_CONTROL_T after fitting.")
    torch.set_num_threads(1)
    base = Path(os.environ["JOINT_MATCH_CONTROL_T"])
    folder = base/"fit-match-control-v1"
    source = json.loads((folder/"complete.json").read_text())
    report = json.loads((folder/"development.json").read_text())
    assert report["reference"] == source["reference"] == control.REFERENCE
    assert report["control"] == control.sha(folder/"complete.json")
    assert report["predictions"] == control.sha(folder/"development.npz")
    valid = match.valid_samples(jm.batch_data(match.preprocess(base,"select"),"cpu"))
    assert control.valid_hash(valid) == source["validation"]
    models = control.load(base,folder)
    assert control.validation_metrics(models,valid,source["fits"]) == report["validation"]["feedforward"]
    with np.load(folder/"development.npz",allow_pickle=False) as z:
        for k in (2,12):
            for name in ("feedforward","gru"):
                p = z[f"{name}_{k}_probability"]
                assert p.shape == (2592,9)
                np.testing.assert_allclose(p.sum(1),1.,atol=1.e-12)
                result = report["development"][str(k)][name]
                assert result["return_n"] == result["novel_n"] == 1296
                assert ("novel_mrad" in result) == (k==2)
