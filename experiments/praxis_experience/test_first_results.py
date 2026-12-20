"""Check the denominators and late-hit treatment for common continuation."""
import numpy as np
from first_results import summary


def row(task, step=None, good=None, bad=None):
    def result(z):
        return dict(success=int(z != "miss"), retained=int(z=="yes"),
                    dropped=int(z=="drop"), late=int(z=="late"), ticks=21, checks=0)
    return dict(step=step, task=task, applied=step, delivered_before_hit=step is not None,
                outcome={} if step is None else {"feedback":result(good),"wrong":result(bad)})


def test_agreement_is_zero_paired_effect():
    panel=summary([row("a"), row("b")])
    assert panel["disputed"] == 0
    assert panel["success"]["conditional"] is None
    assert panel["success"]["all_starts"] == 0


def test_late_success_and_failed_check_are_distinct():
    rows = [row("a",21,"late","miss"), row("a"), row("b",45,"drop","yes"), row("b")]
    panel=summary(rows)
    assert panel["starts"] == 4 and panel["disputed"] == 2
    assert panel["feedback"]["late"] == panel["feedback"]["dropped"] == 1
    assert panel["wrong"]["late"] == panel["wrong"]["dropped"] == 0
    assert np.isclose(panel["success"]["conditional"], .5)
    assert np.isclose(panel["success"]["all_starts"], .25)
    assert np.isclose(panel["retained"]["all_starts"], -.25)
    assert panel["retained"]["losses"] == 1
