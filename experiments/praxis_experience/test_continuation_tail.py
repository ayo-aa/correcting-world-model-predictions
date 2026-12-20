"""Check the two allocations remain separate and skip completed episodes."""
from continuation_tail import groups


def test_disjoint_batches(tmp_path):
    dest = tmp_path/"archive"
    dest.mkdir()
    for i in range(88):
        (tmp_path/f"x-{i}.npz").touch()
    for i in [*range(15), 86]:
        (dest/f"x-{i}.npz").touch()
    b = groups(tmp_path, dest, 4, 48)
    assert [p.stem for p in next(b)] == ["x-84", "x-85", "x-87"]
    assert len([p for group in b for p in group]) == 36
    (dest/"x-47.npz").touch()
    rows = [int(p.stem.split("-")[1]) for row in groups(tmp_path, dest, 4, 48) for p in row]
    assert min(rows) == 60
