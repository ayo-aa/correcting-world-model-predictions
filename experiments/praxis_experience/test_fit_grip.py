import torch
import numpy as np
from fit_grip import objective, fit, load_critic, weights
from critic_features import A, CHANNELS, forward, subset, check


def test_same_scene_ranking():
    y = torch.zeros(2, A, 2)
    y[0, 0, 0] = y[0, 2, 0] = 1.
    y[1, :, 1] = 1.
    w = torch.ones(2)
    logits = 2*y-1
    scores = objective(logits, y, w)
    torch.testing.assert_close(scores[2], torch.nn.functional.softplus(torch.tensor(-2.)))
    assert all(float(a)<float(b) for a,b in zip(scores,objective(-logits,y,w)))
    # Permuting layouts leaves the loss unchanged.
    torch.testing.assert_close(scores[0],objective(logits.flip(0),y.flip(0),w)[0])


def test_no_opportunities():
    y = torch.zeros((3,A,2))
    w = torch.ones(3)
    s, b, r = objective(torch.zeros_like(y), y, w)
    assert r.item() == 0. and s.item() == b.item()
    np.testing.assert_allclose(s.item(), np.log(2.))


def test_weighted_tasks():
    w = weights([dict(task=v) for v in ("one","two","one","one")],"cpu")
    assert torch.allclose(w[1], w[[0,2,3]].sum())


def test_restore(tmp_path):
    torch.manual_seed(190)
    valid = torch.ones(5,A,2,dtype=torch.bool)
    pack = torch.randn(5,A,2,2,CHANNELS), valid, valid
    check(*pack)
    cases = [dict(task=str(k%2)) for k in range(5)]
    y = torch.randint(0,2,(5,A,2)).float()
    meta = fit(tmp_path, "direct", 1729, pack, y, (cases,[0,1,2],[3,4]), 4, 2)
    for mode in (False,True):
        model = load_critic(tmp_path, meta, trained_only=mode)
        v = forward(model, subset(pack,[3,4]))
        loss = objective(v, y[[3,4]], torch.ones(2))[0]
        assert loss.item() == meta["trained" if mode else "best"]["loss"]
        assert not v.requires_grad
    assert meta["trained"]["step"] > 0
