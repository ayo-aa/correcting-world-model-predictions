"""Checks for paired action selection and sensor reuse."""
import unittest
import numpy as np

from paired_layouts import Paired
from predict_grip import decide, controls
from score_grip import attainable, compare, count, expand, matrix, pick, sensitivity, summarize


class GripTests(unittest.TestCase):
    def setUp(self):
        self.y = np.zeros((4,6,2),bool)
        self.y[0,1,0] = True
        self.y[0,2,1] = True
        self.y[1,3] = True
        self.y[2,0] = True
        self.y[3,0,1] = True
        self.stat = Paired([0,0,1,1],["a","a","b","b"],200)
        self.prob = np.tile(np.array([0.,1.])[None,:,None],(4,1,3))
        self.active = np.array([True,True,False,True])
        self.q = self.y[self.active].astype(float)
        self.correct = expand(decide(self.q, self.prob),self.active)
        self.none = np.zeros_like(self.correct)

    def test_prior_and_known(self):
        self.assertEqual(self.correct.shape,(4,4,2,3))
        self.assertTrue((self.correct[:,2]==0).all())
        self.assertEqual(count(pick(self.y,self.correct)),7.)
        prior = expand(decide(self.q, np.full_like(self.prob,.5)),self.active)
        self.assertEqual(count(pick(self.y,prior)),6.)
        report = attainable(self.y)
        self.assertEqual((report["shared"],report["informed"],report["disjoint"]),(6,7,1))
        self.assertEqual(report["unattainable"],1)
        known = compare(self.y,self.correct,prior,self.stat)
        self.assertEqual((known["rescues"],known["losses"],known["mean"]),(1.,0.,.125))

    def test_observation_controls_preserve_draws(self):
        s = {k:self.prob for k in ("p_geometry","p_learned","p_original")}
        c = sensitivity(s,self.q,self.y,self.active,self.stat,self.correct)
        self.assertEqual(c["swap"]["success"],5.)
        self.assertEqual(c["independent"]["success"],6.)
        self.assertEqual(c["perfect"]["success"],7.)
        self.assertEqual(c["equal"]["success"],6.)
        self.assertEqual(c["independent"]["matched_minus_alternative"]["mean"],.125)

    def test_tray_only_fixed_and_ties(self):
        base, key = controls(self.y,[1],3)
        self.assertEqual(key,3)
        self.assertTrue((decide(base["validation"],self.prob)==3).all())
        self.assertTrue((decide(np.ones_like(self.q), self.prob)==0).all())
        with self.assertRaises(AssertionError):
            decide(self.q, self.prob+1.)

    def test_repeated_sensor_draws_are_not_new_samples(self):
        selected = pick(self.y,self.correct)
        np.testing.assert_array_equal(matrix(selected), matrix(np.tile(selected,(1,1,1,9))))
        before = compare(self.y,self.correct,self.none,self.stat)
        after = compare(self.y,np.tile(self.correct,(1,1,1,9)),np.tile(self.none,(1,1,1,9)),self.stat)
        self.assertEqual(before,after)
        self.assertEqual(before["rescues"],4.)
        self.assertEqual(before["losses"],0.)
        self.assertEqual(before["different"],4.)

    def test_late_checks_are_separate(self):
        y = self.y
        late = y.copy()
        late[1:] = False
        kept = y.copy()
        kept[[0,1]] = False
        continuous = kept.copy()
        continuous[3] = False
        s = summarize([y,kept,continuous,late],self.correct,self.none,self.stat)
        self.assertEqual([s[k] for k in ("success","retained","continuous","late",
                                       "verified_failure_after_hit")],[7.,3.,2.,2.,2.])

    def test_reject_bad_choice(self):
        with self.assertRaises(ValueError):
            expand(self.none, self.active)
        with self.assertRaises(ValueError):
            expand(self.none[:,:3]-1, self.active)
        with self.assertRaises(ValueError):
            expand(self.none[:,:3]+6,self.active)


if __name__=="__main__":
    unittest.main()
