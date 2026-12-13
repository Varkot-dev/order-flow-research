"""Tests for itch/calibrate.py on synthetic signs only: no network and no real tapes.

Run from the repository root:
    OPENBLAS_NUM_THREADS=1 python -m unittest discover -s itch
The end-to-end test calls the Go replay binary at the repository root and builds it when missing.
"""
import contextlib
import hashlib
import io
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from calibrate import (EXISTING, LAGS, QUANTILE, ROOT, autocorrelation, calibrate, day_seeds, fit, main,
                       markov_regime, run_lengths, simulate_days, split_runs)

from detector import experiment as lab
from itch import study


def ensure_replay():
    if (ROOT / "replay").exists():
        return
    go = shutil.which("go")
    if go is None:
        raise unittest.SkipTest("Go toolchain not found and replay is missing")
    subprocess.run([go, "build", "-buildvcs=false", "-o", "replay", "."], cwd=ROOT, check=True)


def synthetic_days(family, params, lengths, buy_shares, seed):
    """'Real' days drawn from a known model with seeds unrelated to the fitting seeds."""
    seeds = np.random.SeedSequence(seed).spawn(len(lengths))
    return simulate_days(family, params, list(zip(lengths, buy_shares)), [[s] for s in seeds])


def fit_to(signs, family, **kw):
    days = [(len(s), float(np.mean(s > 0))) for s in signs]
    seeds = [day_seeds(1, "TEST", 0, str(i), 2) for i in range(len(signs))]
    target = np.mean([autocorrelation(s) for s in signs], axis=0)
    return fit(family, days, seeds, target, **kw)


class SpecialCaseTests(unittest.TestCase):
    def test_existing_simulator_draw_for_draw(self):
        for seed in (0, 3, 17):
            ours = markov_regime(np.random.default_rng(seed), 16 * 256, 0.5, **EXISTING)
            np.testing.assert_array_equal(ours, lab.simulate(seed, "uniform").background)

    def test_reproduces_committed_simulator_autocorrelation(self):
        # The 12 fresh background days behind results/itch_tapes.json: lag 1 0.207, lag 8 0.029.
        seeds = np.random.SeedSequence(2019).spawn(12)
        ours = np.concatenate([markov_regime(np.random.default_rng(s), 4096, 0.5, **EXISTING) for s in seeds])
        want = json.loads((ROOT / "results" / "itch_tapes.json").read_text())["simulated_background"]
        got = study.autocorrelation(ours.astype(float))
        for lag, value in want["autocorrelation"].items():
            self.assertAlmostEqual(got[int(lag)], value, delta=1e-12)
        self.assertEqual(len(ours), want["trades"])


class GeneratorTests(unittest.TestCase):
    def test_buy_share_is_matched(self):
        rng = np.random.default_rng(0)
        for signs in (markov_regime(rng, 200_000, 0.58, 0.45, 0.12),
                      split_runs(rng, 200_000, 0.58, 2, 1.8, 0.2, "pareto"),
                      split_runs(rng, 200_000, 0.58, 3, 5.0, 0.3, "geometric")):
            self.assertTrue(set(np.unique(signs)) <= {-1, 1})
            self.assertAlmostEqual(np.mean(signs > 0), 0.58, delta=0.02)

    def test_run_length_laws(self):
        u = 1 - np.random.default_rng(1).random(400_000)
        pareto = run_lengths(u, "pareto", 1.5)
        for length in (1, 2, 5, 20):
            self.assertAlmostEqual(np.mean(pareto >= length), length ** -1.5, delta=0.004)
        self.assertAlmostEqual(run_lengths(u, "geometric", 4.0).mean(), 4.0, delta=0.03)
        self.assertTrue(np.all(run_lengths(u, "geometric", 1.0) == 1))

    def test_one_parent_without_noise_is_runs(self):
        # Geometric runs of mean m from one stream: lag-1 autocorrelation 1 - 1/m.
        signs = split_runs(np.random.default_rng(2), 300_000, 0.5, 1, 4.0, 0.0, "geometric")
        self.assertAlmostEqual(autocorrelation(signs)[0], 0.75, delta=0.01)

    def test_pareto_decays_slower_than_geometric(self):
        rng = np.random.default_rng(3)
        pareto = autocorrelation(split_runs(rng, 300_000, 0.5, 1, 1.8, 0.1, "pareto"))
        geometric = autocorrelation(split_runs(rng, 300_000, 0.5, 1, 3.0, 0.1, "geometric"))
        self.assertGreater(pareto[LAGS.index(16)] / pareto[0], 5 * geometric[LAGS.index(16)] / geometric[0])

    def test_common_random_numbers(self):
        days, seeds = [(500, 0.5)], [day_seeds(1, "X", 0, "d", 2)]
        a = simulate_days("split_pareto", {"parents": 2, "tail": 1.5, "noise": 0.2}, days, seeds)
        b = simulate_days("split_pareto", {"parents": 2, "tail": 1.5, "noise": 0.2}, days, seeds)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)


class RecoveryTests(unittest.TestCase):
    def test_recovers_markov_regime(self):
        truth = {"repeat": 0.4, "drift": 0.12}
        signs = synthetic_days("markov_regime", truth, [60_000] * 3, [0.55, 0.47, 0.5], 99)
        params, _ = fit_to(signs, "markov_regime")
        self.assertAlmostEqual(params["repeat"], 0.4, delta=0.03)
        self.assertAlmostEqual(params["drift"], 0.12, delta=0.03)

    def test_recovers_split_pareto(self):
        truth = {"parents": 1, "tail": 1.6, "noise": 0.2}
        signs = synthetic_days("split_pareto", truth, [60_000] * 3, [0.52, 0.48, 0.5], 98)
        params, _ = fit_to(signs, "split_pareto", parents=(1, 2, 3))
        self.assertEqual(params["parents"], 1)
        self.assertAlmostEqual(params["tail"], 1.6, delta=0.15)
        self.assertAlmostEqual(params["noise"], 0.2, delta=0.06)


class CalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ensure_replay()

    def test_threshold_flags_five_percent_of_its_own_background(self):
        days, seeds = [(3000, 0.5), (2500, 0.55)], [day_seeds(1, "X", 1, d, 3) for d in "ab"]
        threshold, profile, scores = calibrate("markov_regime", EXISTING, days, seeds)
        self.assertEqual(len(scores), 3 * (3000 - 64) + 3 * (2500 - 64))
        self.assertAlmostEqual(np.mean(scores >= threshold), 1 - QUANTILE, delta=0.01)
        self.assertEqual(profile.shape, (len(LAGS),))


class MainTests(unittest.TestCase):
    DATES = ("2000-01-03", "2000-01-04", "2000-01-05")

    @classmethod
    def setUpClass(cls):
        ensure_replay()
        cls.tmp = tempfile.TemporaryDirectory()
        base = Path(cls.tmp.name)
        cls.signs = synthetic_days("split_pareto", {"parents": 1, "tail": 1.8, "noise": 0.1},
                                   [1500, 1800, 1200], [0.55, 0.45, 0.5], 5)
        cls.dirs = []
        for date, signs in zip(cls.DATES, cls.signs):
            d = base / date
            d.mkdir()
            rows = "".join(f"{34_200_000_000_000 + 1000 * i},{s},100,1\n" for i, s in enumerate(signs))
            (d / "ZZZ.trades.csv").write_text("timestamp_ns,sign,shares,fills\n" + rows)
            cls.dirs.append(d)
        committed = ROOT / "results" / "itch_calibration.json"
        before = hashlib.sha256(committed.read_bytes()).hexdigest() if committed.exists() else None
        cls.outs = [base / "a.json", base / "b.json"]
        cls.stdout = io.StringIO()
        for out, jobs in zip(cls.outs, ("1", "2")):
            argv = [*[f"--day={d}={p}" for d, p in zip(cls.DATES, cls.dirs)], "--out", str(out),
                    "--fit-replicates", "1", "--calibration-replicates", "2", "--max-parents", "2",
                    "--jobs", jobs, "ZZZ"]
            with contextlib.redirect_stdout(cls.stdout):
                main(argv)
        cls.unchanged = before == (hashlib.sha256(committed.read_bytes()).hexdigest() if committed.exists() else None)
        cls.result = json.loads(cls.outs[0].read_text())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_deterministic_and_leaves_committed_output_alone(self):
        self.assertEqual(self.outs[0].read_bytes(), self.outs[1].read_bytes())
        self.assertTrue(self.unchanged)

    def test_every_day_is_held_out_once(self):
        folds = self.result["symbols"]["ZZZ"]["folds"]
        self.assertEqual(list(folds), list(self.DATES))
        for held, fold in folds.items():
            self.assertEqual(fold["fit_days"], [d for d in self.DATES if d != held])
            self.assertEqual(set(fold["heldout_alert_rate"]),
                             {"frozen_threshold", "other_real_days_threshold", "existing_simulator",
                              "markov_regime", "split_geometric", "split_pareto"})
            for v in fold["heldout_alert_rate"].values():
                self.assertTrue(0 <= v <= 1)
            for k, v in fold["simulated"].items():
                self.assertEqual(set(v["autocorrelation"]), {str(lag) for lag in LAGS})
            self.assertLessEqual(fold["simulated"]["split_pareto"]["parameters"]["parents"], 2)

    def test_rates_recomputed_from_replay_scores(self):
        scores = [s[64:] for s in study.score(self.signs)]
        r = self.result["symbols"]["ZZZ"]
        frozen = self.result["frozen_threshold"]
        for i, (held, fold) in enumerate(r["folds"].items()):
            other = float(np.quantile(np.concatenate([s for j, s in enumerate(scores) if j != i]), 0.95))
            self.assertAlmostEqual(fold["thresholds"]["other_real_days"], other, delta=1e-12)
            self.assertAlmostEqual(fold["heldout_alert_rate"]["other_real_days_threshold"],
                                   float(np.mean(scores[i] >= other)), delta=1e-12)
            self.assertAlmostEqual(fold["heldout_alert_rate"]["frozen_threshold"],
                                   float(np.mean(scores[i] >= frozen)), delta=1e-12)
            for family in ("markov_regime", "split_pareto"):
                t = fold["thresholds"][family]
                self.assertAlmostEqual(fold["heldout_alert_rate"][family], float(np.mean(scores[i] >= t)), delta=1e-12)

    def test_existing_simulator_keeps_its_parameters(self):
        for fold in self.result["symbols"]["ZZZ"]["folds"].values():
            self.assertEqual(fold["simulated"]["existing_simulator"]["parameters"], EXISTING)

    def test_summary_counts_every_symbol_day(self):
        for v in self.result["summary"]["heldout_alert_rate"].values():
            self.assertEqual(v["count"], len(self.DATES))
        self.assertIn("ZZZ 2000-01-03", self.stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
