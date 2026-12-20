"""Verify exact storage, independent frame encoding and history cutoff."""
from pathlib import Path
import numpy as np
import pytest

import spatial_encoder as entry


def test_exact_bit_storage():
    bits = (np.arange(np.prod(entry.DIM),dtype=np.uint16)%8192+14592).reshape(entry.DIM)
    np.testing.assert_array_equal(entry.pack(entry.unpack(bits)),bits)
    bad = np.full(entry.DIM,1.01,dtype=np.float32)
    with pytest.raises(ValueError):
        entry.pack(bad)
    with pytest.raises(ValueError):
        entry.unpack(bits.astype(float))


def test_history_cutoff_and_duplicate_views(tmp_path,monkeypatch):
    movie = np.broadcast_to(np.arange(18,dtype='u1')[:,None,None,None],(18,)+entry.PIXELS)
    real = movie.copy()
    guess = movie.copy()+40
    a = dict(observed_tick=np.arange(len(real))+24,seed=2,predicted_canvas=guess,observed_canvas=real)
    ref = dict(times=entry.PRED,call=[1],tick=[24],seed=[2],now=entry.pool(real[0])[None],
               before=entry.pool(real[list(entry.PRED)])[None],guess=entry.pool(guess[list(entry.PRED)])[None])
    tmp = tmp_path/"call_001.npz"
    np.savez_compressed(tmp,**a)
    sample = list(entry.archived(tmp_path,ref))[0]
    np.testing.assert_array_equal(sample[:,0,0,0],[0,3,9,43,49,55])
    real[10:] = 134
    np.savez_compressed(tmp,**a)
    np.testing.assert_array_equal(list(entry.archived(tmp_path,ref))[0],sample)
    def fake(m,x,b):
        return np.full((1,192,1,7,26),x[0,0,0,0],np.float32)
    monkeypatch.setattr(entry,"encode",fake)
    z,keys,count = entry.encode_set([sample,sample],None,True)
    np.testing.assert_array_equal(entry.unpack(z)[:,:,0,0,0],np.tile([0,3,9,43,49,55],(2,1)))
    np.testing.assert_array_equal(keys[0],keys[1])
    assert count==6


def test_branch_images():
    files = list(Path("cross").glob("*.npz"))
    if not files:
        pytest.skip("Needs a CPU observation")
    with np.load(files[0],allow_pickle=False) as f:
        z = list(entry.crossed(dict(f)))
    for i in (0,1):
        np.testing.assert_array_equal(z[i][3:],z[i+2][3:])
