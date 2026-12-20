"""Check paired directions, recognition thresholds, future exclusion and archive parity."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

import joint_match_bounded as mb


def test_alignment_and_threshold():
    p = np.array([[[[.5,0.,.5],[.8,.1,.1]],[[.3,.25,.45],[.25,.7,.05]]]])
    times = np.array([[1,0],[2,3]])
    labels = np.zeros((1,2,2,4),bool)
    labels[0,0,0,1] = True
    labels[0,1,1,3] = True
    flags = mb.indicators(p,times,labels)
    assert mb.counts(flags,[0,1])==dict(n=2,survival=2,accept=1,correct_origin=1,
                                        wrong_origin=0,high_confidence_wrong=0)
    assert mb.counts(flags,[0,1],True)==dict(n=2,survival=0,accept=2,correct_origin=0,
                                             wrong_origin=2,high_confidence_wrong=0)
    times[1,1] = -1
    with pytest.raises(ValueError,match="slot"):
        mb.indicators(p,times,labels)


def test_counts_and_both_banks():
    a = np.zeros((3,11,2),bool)
    a[0,8,0] = True
    a[1,8] = True
    assert mb.counts({"accept":a},[8])==dict(n=6,accept=3)
    with pytest.raises(ValueError,match="common"):
        mb.counts({"accept":a},[3,9])


def test_full_factorial():
    x = {w+r:i*10+j for i,w in enumerate("gfs") for j,r in enumerate("gfs")}
    contrasts = mb.contrasts(x)
    assert contrasts["ff-gg"]==11 and contrasts["interaction"]==0
    assert contrasts["sf-sg"]==1 and contrasts["fs-gs"]==10
    x["ff"]+=.25
    assert mb.contrasts(x)["interaction"]==.25


def test_query_block_future_samples():
    z = np.zeros((1,11,4,7))
    with pytest.raises(ValueError,match="two measured"):
        mb.query(z,z,None,None,None,None)


def test_archive_and_independent_reconstruction():
    if "JOINT_MATCH_CONTROL_T" not in os.environ:
        pytest.skip("Set JOINT_MATCH_CONTROL_T after scoring.")
    base = Path(os.environ["JOINT_MATCH_CONTROL_T"])
    dest = base/"bounded-control-v1"
    report = json.loads((dest/"complete.json").read_text())
    assert report["baseline"]==mb.BASELINE and report["control"]==mb.CONTROL
    for key,h in report["files"].items():
        assert mb.sha(dest/key)==h
    for key,h in report["versions"].items():
        assert mb.sha(mb.HERE/key)==h
    ref = mb.reference(base)
    estimates,_,_ = mb.bf.read(base)
    with np.load(dest/"feedforward.npz",allow_pickle=False) as bank:
        m,t = bank["values"].reshape(648,2,8,2,7),bank["times"]
    with np.load(dest/"probability.npz",allow_pickle=False) as f:
        assert set(f.files)=={"ff","fg","gf","fs","sf"}
        p = f["ff"]
    theta = np.einsum("bqhs,bhsij->bqhij",p[...,:-1],m)+estimates["local"]*p[...,-1,None,None]
    command,_,truth = mb.bi.load(base,"query")
    from joint_identify import predict
    pred = predict(mb.bp.both(command),mb.bp.both(truth[...,0,:]),theta)
    err = np.abs(pred[:,:,:,2:]-truth[:,:,None,3:]).mean((-1,-2))*1000.
    labels = mb.bf.origins(mb.design.design())
    flags = mb.indicators(p,t,labels)
    for regime,cols in mb.bf.SECTIONS.items():
        section = report["sections"][regime]
        matched = [err[:,i,i%2] if i<8 else np.mean(err[:,i],1) for i in cols]
        measured = np.mean(matched)
        ff = section["summary"]["ff"]
        np.testing.assert_allclose(measured,ff["error_mrad"],atol=1e-13,rtol=0.)
        for key,v in mb.counts(flags,cols).items():
            assert ff[key]==v
        d = section["effects"]["error_mrad"]["ff-gg"]
        assert d["replicates"]==d["crossed_valid"]==20000
        assert d["blocks"]==648 and d["n"]==648*len(cols)
        np.testing.assert_allclose(measured-ref["groups"][regime]["learned"]["error_mrad"],d["mean"],
                                   atol=1e-13,rtol=0.)
