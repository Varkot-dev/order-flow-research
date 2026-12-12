import unittest

import numpy as np
from experiment import early_counts, features, simulate


class Checks(unittest.TestCase):
    def test_features_are_causal_and_side_symmetric(self):
        day = simulate(14, 'frontloaded')
        np.testing.assert_array_equal(features(day.signs)[:120], features(day.signs[:120]))
        np.testing.assert_array_equal(features(day.signs), features(-day.signs))

    def test_control_and_treatment_share_background(self):
        day = simulate(11, 'uniform')
        np.testing.assert_array_equal(day.signs[~day.active], day.background[~day.active])
        self.assertTrue(np.any(day.signs[day.active] != day.background[day.active]))

    def test_early_alerts_count_once_and_exclude_halfway_event(self):
        # Two fills in each episode. First fill reaches exactly half.
        active = np.array([0, 1, 1, 1, 1, 0, 1, 1, 1], dtype=bool)
        child = np.array([0, 0, 0, 1, 1, 0, 0, 1, 1], dtype=bool)
        scores = np.array([0, 1, 1, 0, 0, 0, 0, 1, 0])
        null = np.array([0, 0, 0, 0, 0, 0, 1, 0, 0])
        np.testing.assert_array_equal(early_counts(active, child, scores, null, 1), [2, 1, 1])

    def test_reproducibility(self):
        first = simulate(23, 'bursty')
        second = simulate(23, 'bursty')
        for field in ('signs', 'background', 'active', 'child'):
            np.testing.assert_array_equal(getattr(first, field), getattr(second, field))
        self.assertFalse(np.array_equal(first.signs, simulate(24, 'bursty').signs))


if __name__ == '__main__':
    unittest.main()
