"""Verify the isolation intervention independently of Praxis weights."""
import numpy as np
import pytest
from praxis_factorial import noise_override, check_draws, CELLS, task_order


class FakeTensor:
    def __init__(self,x):
        self.x=x

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.x


def raw(shape, seed, salt):
    return FakeTensor(np.random.default_rng(int(seed)*1000003+salt).standard_normal(shape))


def test_seeds_and_repeats():
    draws=[]
    for cell in CELLS:
        log={}
        draw=noise_override(raw,0,1,cell,log)
        for salt in [0,1]:
            draw((10,3),14342,salt)
        with pytest.raises(ValueError,match="Extra"):
            draw((2,),14342,0)
        with pytest.raises(ValueError,match="Unexpected"):
            draw((2,),14342,2)
        draws.append(log)
    check_draws(draws,14342)
    assert draws[0]==draws[-1]
    draws[1]["action"]=(14342,"mutated")
    with pytest.raises(RuntimeError,match="Random draws"):
        check_draws(draws,14342)


def test_eighteen_distinct_tasks():
    assert len(set(task_order()))==18
