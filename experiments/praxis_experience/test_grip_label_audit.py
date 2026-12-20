import numpy as np
import pytest

from grip_label_audit import compare


def test_each_pair_counts_once_and_all_tied_states_are_kept():
    tape = np.zeros((3,6),bool)
    cut,full = tape.copy(),tape.copy()
    full[0,1] = full[1,4] = cut[0,1] = True
    tape[0,2] = True
    r = compare(tape,cut,full)
    assert r["total_pairs"]==45
    assert r["tape_vs_full"] == dict(reversed=1,tied=9,agreed=0,total=10,informative_states=2)
    assert r["cut_vs_full"]["agreed"]==r["cut_vs_full"]["tied"]==5
    assert r["rows_tape_cols_cut"]==[[0,0,1],[0,5,4],[0,0,0]]


def test_reject_cut_success_without_ever_succeeding():
    blank = np.zeros((1,6),bool)
    with pytest.raises(ValueError):
        compare(blank, ~blank, blank)
