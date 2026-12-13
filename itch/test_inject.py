import json
import unittest

import numpy as np
from inject import BLOCK, ROOT, SCHEDULES, imbalance, inject, inject_and_score, streams

from detector import experiment as lab

MODEL = json.loads((ROOT / "results" / "model.json").read_text())


def python_score(paths):
    """The frozen model in numpy, standing in for the Go replay binary."""
    return [1 / (1 + np.exp(-(lab.features(s) @ MODEL["Weights"] + MODEL["Bias"]))) for s in paths]


def persistent_tape(seed, n):
    """Synthetic stand-in for a real tape: runs of repeated signs, like the lag-1 correlation of 0.3-0.55."""
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1, 1], n)
    for i in np.flatnonzero(rng.random(n) < 0.6):
        signs[i] = signs[i - 1]
    return signs


class InjectionChecks(unittest.TestCase):
    def test_matches_simulator_draw_for_draw(self):
        for schedule in SCHEDULES:
            for seed in (3, 17):
                day = lab.simulate(seed, schedule)
                rng = np.random.default_rng(seed)
                n = len(day.signs)
                # Consume the background draws in simulate()'s order, then inject.
                rng.choice([-1, 1], n // 64), rng.random(n), rng.random(n)
                ours = inject(rng, day.background, schedule)
                for field in ("signs", "active", "child", "background"):
                    np.testing.assert_array_equal(getattr(ours, field), getattr(day, field))

    def test_only_children_change_and_tail_is_untouched(self):
        tape = persistent_tape(1, 10 * BLOCK + 100)
        day = inject(np.random.default_rng(5), tape, "bursty")
        np.testing.assert_array_equal(day.signs[~day.child], tape[~day.child])
        self.assertFalse(np.any(day.active[10 * BLOCK:]))
        self.assertTrue(np.all(day.active[day.child]))
        for block in day.active[:10 * BLOCK].reshape(10, BLOCK):
            # At most one contiguous window per block, never touching a block edge.
            self.assertLessEqual(np.sum(np.diff(block.astype(int)) == 1), 1)
            self.assertFalse(block[0] or block[-1])
        for start, end in zip(*[np.flatnonzero(np.diff(np.r_[0, day.active.astype(int), 0]) == k) for k in (1, -1)]):
            self.assertEqual(len(set(day.signs[start:end][day.child[start:end]])), 1)

    def test_tape_is_not_modified(self):
        tape = persistent_tape(2, 4 * BLOCK)
        copy = tape.copy()
        inject(np.random.default_rng(0), tape, "uniform")
        np.testing.assert_array_equal(tape, copy)

    def test_seeds_depend_on_symbol_not_order(self):
        a = streams(7, "AAPL", 2)["bursty"][1].generate_state(4)
        np.testing.assert_array_equal(a, streams(7, "AAPL", 2)["bursty"][1].generate_state(4))
        self.assertFalse(np.array_equal(a, streams(7, "MSFT", 2)["bursty"][1].generate_state(4)))

    def test_rule_is_the_24_trade_baseline(self):
        signs = np.r_[np.ones(30, int), -np.ones(10, int)]
        rule = imbalance(signs)
        self.assertEqual(rule[0], 1)
        self.assertAlmostEqual(rule[-1], (14 - 10) / 24)

    def test_untouched_control_and_in_sample_thresholds(self):
        tape = persistent_tape(4, 24 * BLOCK)
        out = inject_and_score(tape, MODEL["Threshold"], streams(1, "TEST", 3), python_score)
        control = python_score([tape])[0]
        for name in SCHEDULES:
            s = out["schedules"][name]
            g, b = s["logistic"], s["imbalance_24"]
            self.assertGreater(s["parents"], 0)
            # Same untouched tape for every schedule, so flag rates agree across schedules.
            self.assertEqual(g["frozen"]["untouched_flag_rate"], np.mean(control >= MODEL["Threshold"]))
            self.assertGreaterEqual(b["untouched_95th"]["untouched_flag_rate"], 0.05)
            self.assertGreaterEqual(g["untouched_95th"]["untouched_flag_rate"], 0.05)
            # Injected children add same-side imbalance, so injected tapes rank above chance.
            self.assertGreater(g["roc_auc"], g["untouched_vs_labels_roc_auc"])
            for a in (g["frozen"], g["untouched_95th"], b["untouched_95th"]):
                e = a["early"]
                self.assertLessEqual(e["early_hits"], e["episodes_with_fills"])
                self.assertLessEqual(e["episodes_with_fills"], s["parents"])


if __name__ == "__main__":
    unittest.main()
