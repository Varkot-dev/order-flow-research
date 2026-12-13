import unittest

import numpy as np

# schedules puts the repository root on the path and exposes the modules it reuses.
from schedules import (EARLY, SIDES, WINDOW, early_alert, expand, inject, per_window, prices, reassign,
                       research, risk, study, summarize, windows)


class ScheduleTests(unittest.TestCase):
    def test_windows_keep_order_and_drop_remainder(self):
        tapes = windows(np.arange(2 * WINDOW + 10))
        self.assertEqual(tapes.shape, (2, WINDOW))
        np.testing.assert_array_equal(tapes.ravel(), np.arange(2 * WINDOW))

    def test_both_sides_share_each_window(self):
        tapes = np.random.default_rng(1).choice([-1, 1], size=(3, WINDOW))
        background, sides = expand(tapes)
        np.testing.assert_array_equal(background[::2], tapes)
        np.testing.assert_array_equal(background[1::2], tapes)
        np.testing.assert_array_equal(sides, np.tile(SIDES, 3))
        np.testing.assert_array_equal(per_window([1, 3, 5, 7, 0, 0]), [2, 6, 0])

    def test_prices_start_at_arrival(self):
        mid = prices(np.random.default_rng(3), 4000)
        self.assertEqual(mid.shape, (4000, study.HORIZON))
        np.testing.assert_array_equal(mid[:, 0], 0)
        self.assertAlmostEqual(np.diff(mid, axis=1).std(), .45, places=2)
        np.testing.assert_array_equal(mid, prices(np.random.default_rng(3), 4000))

    def test_noise_free_cost_is_the_conditional_mean(self):
        rng = np.random.default_rng(4)
        ticks = np.arange(24) * 4 + rng.integers(4, size=(50, 24))
        background, sides = expand(rng.choice([-1, 1], size=(25, WINDOW)))
        _, cost = research.measure(ticks, background, sides, np.zeros((50, study.HORIZON)), 1.)
        np.testing.assert_allclose(cost, risk.moments(ticks)[0], rtol=0, atol=1e-13)

    def test_inject_replaces_only_fill_ticks(self):
        background, sides = expand(-np.ones((1, WINDOW), dtype=int))
        ticks = study.schedule("even", None, 2)
        observed = inject(background, ticks, sides)
        changed = np.argwhere(observed != background)
        np.testing.assert_array_equal(changed[:, 0], 0)
        np.testing.assert_array_equal(changed[:, 1], study.WARM + ticks[0])
        np.testing.assert_array_equal(observed[1], background[1])

    def test_early_alert_window_and_tie(self):
        scores = np.zeros((5, WINDOW))
        scores[0, study.WARM - 1] = 1
        scores[1, study.WARM] = .5
        scores[2, study.WARM + EARLY - 1] = 1
        scores[3, study.WARM + EARLY] = 1
        scores[4, study.WARM + 1] = .49
        np.testing.assert_array_equal(early_alert(scores, .5), [False, True, True, False, False])

    def test_reassign_keeps_side_and_moves_window(self):
        ticks = np.arange(6)[:, None] * 100 + np.arange(24)
        moved = reassign(ticks, 2, 1)
        np.testing.assert_array_equal(moved[[0, 1, 2, 3, 4, 5], 0], [200, 300, 400, 500, 0, 100])
        np.testing.assert_array_equal(np.sort(moved, axis=0), np.sort(ticks, axis=0))

    def test_bootstrap_is_stratified_and_paired(self):
        boots = [np.random.default_rng(5).integers(n, size=(200, n)) for n in (3, 1)]
        self.assertEqual(summarize([np.zeros(3), np.ones(1)], boots), [.25, .25, .25])
        self.assertEqual(summarize([np.full(3, .1), np.full(1, .1)], boots), [.1, .1, .1])
        est, lo, hi = summarize([np.array([0., 1., 2.]), np.zeros(1)], boots)
        self.assertEqual(est, .75)
        self.assertLess(lo, est)
        self.assertGreater(hi, est)


if __name__ == '__main__':
    unittest.main()
