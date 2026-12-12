import unittest
import numpy as np
from study import HORIZON, WARM, Q, POLICIES, schedule, score, cutoff

class StudyTests(unittest.TestCase):
    def test_completion(self):
        for name in POLICIES:
            positions = schedule(name, np.random.default_rng(2), 40)
            self.assertEqual(positions.shape, (40,Q))
            self.assertTrue(np.all((positions >= 0) & (positions < HORIZON)))
            self.assertTrue(np.all(np.diff(positions, axis=1) > 0))

    def test_no_future_events(self):
        rng = np.random.default_rng(2)
        original = rng.choice([-1,1],size=(8,WARM+HORIZON))
        changed = original.copy()
        changed[:,WARM+32:] *= -1
        for w in (24,64):
            np.testing.assert_array_equal(score(original,w)[:,:32], score(changed,w)[:,:32])

    def test_calibration_with_ties(self):
        rng = np.random.default_rng(9)
        data = rng.integers(0,12,size=(500,32))
        self.assertLessEqual((data.max(axis=1) > cutoff(data)).mean(), .1)

if __name__ == '__main__':
    unittest.main()
