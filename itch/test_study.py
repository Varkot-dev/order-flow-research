"""Tests for itch/study.py on synthetic signs only: no network and no real tapes.

Run from the repository root:
    python -m unittest discover -s itch
score() and main() call the Go replay binary at the repository root. setUpClass builds it
with `go build -buildvcs=false -o replay .` when it is missing and skips when Go is unavailable.
"""
import contextlib
import hashlib
import importlib.util
import io
import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

# Load by path under a unique name so this never collides with execution/study.py.
_SPEC = importlib.util.spec_from_file_location("itch_study", Path(__file__).resolve().with_name("study.py"))
study = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(study)

ROOT = study.ROOT
MODEL = json.loads((ROOT / "results" / "model.json").read_text())
WINDOWS = (8, 24, 64)


def ensure_replay():
    """Build the replay binary at the repository root if it is missing, else skip."""
    if (ROOT / "replay").exists():
        return
    go = shutil.which("go")
    if go is None:
        raise unittest.SkipTest(f"Go toolchain not found and {ROOT / 'replay'} is missing; "
                                "install Go or run `go build -buildvcs=false -o replay .` from the repository root")
    subprocess.run([go, "build", "-buildvcs=false", "-o", "replay", "."], cwd=ROOT, check=True)


def reference_scores(signs, model=MODEL):
    """Detector formula from main.go, recomputed from explicit windows rather than a ring buffer.

    After observing sign t, window w holds signs[max(0, t-w+1) : t+1]; its feature is
    |sum| / min(w, t+1). The score is the logistic of bias + weights . features.
    """
    signs = [int(s) for s in signs]
    out = []
    for t in range(len(signs)):
        z = model["Bias"]
        for weight, w in zip(model["Weights"], WINDOWS):
            z += weight * (abs(sum(signs[max(0, t - w + 1):t + 1])) / min(w, t + 1))
        out.append(1 / (1 + math.exp(-z)))
    return np.array(out)


def persistent_signs(rng, n, repeat):
    signs = np.empty(n, dtype=np.int64)
    signs[0] = 1
    for i in range(1, n):
        signs[i] = signs[i - 1] if rng.random() < repeat else rng.choice([-1, 1])
    return signs


class AutocorrelationTests(unittest.TestCase):
    def test_hand_computed_period_four(self):
        # [1, 1, -1, -1] repeated 32 times: mean 0 and x @ x = 128.
        # Lag-1 products alternate +1, -1 over 127 terms (sum 1); lag 2 is -1 on all 126 terms;
        # lags 8, 24 and 64 are multiples of the period, so every product is +1.
        signs = np.tile([1.0, 1.0, -1.0, -1.0], 32)
        expected = {1: 1 / 128, 2: -126 / 128, 8: 120 / 128, 24: 104 / 128, 64: 64 / 128}
        got = study.autocorrelation(signs)
        self.assertEqual(set(got), set(study.LAGS))
        for lag, value in expected.items():
            self.assertAlmostEqual(got[lag], value, places=15, msg=f"lag {lag}")
            self.assertIsInstance(got[lag], float)

    def test_hand_computed_nonzero_mean(self):
        # Mean 0.5, deviations [0.5, 0.5, 0.5, -1.5], sum of squares 3.
        # Lag 1: 0.25 + 0.25 - 0.75 = -0.25; lag 2: 0.25 - 0.75 = -0.5.
        got = study.autocorrelation(np.array([1.0, 1.0, 1.0, -1.0]))
        self.assertAlmostEqual(got[1], -0.25 / 3, places=15)
        self.assertAlmostEqual(got[2], -0.5 / 3, places=15)

    def test_matches_numpy_correlate_on_random_signs(self):
        rng = np.random.default_rng(11)
        for n in (65, 500, 4096):
            signs = rng.choice([-1.0, 1.0], size=n, p=[0.4, 0.6])
            x = signs - signs.mean()
            full = np.correlate(x, x, mode="full")  # index n - 1 is lag 0
            got = study.autocorrelation(signs)
            for lag in study.LAGS:
                self.assertAlmostEqual(got[lag], full[n - 1 + lag] / full[n - 1], delta=1e-12,
                                       msg=f"n={n} lag={lag}")

    def test_integer_tape_column_gives_same_result(self):
        # main() passes signs.astype(float); confirm integer input would not change the answer.
        signs = np.random.default_rng(3).choice([-1, 1], size=300)
        a, b = study.autocorrelation(signs), study.autocorrelation(signs.astype(float))
        for lag in study.LAGS:
            self.assertAlmostEqual(a[lag], b[lag], delta=1e-15)


class AlertRateTests(unittest.TestCase):
    def test_warmup_is_excluded(self):
        self.assertEqual(study.WARMUP, 64)
        scores = np.concatenate([np.ones(64), np.zeros(36)])
        self.assertEqual(study.alert_rate([scores], 0.5), 0.0)
        # Index 64 is the first scored trade.
        scores[64] = 1.0
        self.assertAlmostEqual(study.alert_rate([scores], 0.5), 1 / 36, places=15)

    def test_threshold_boundary_is_inclusive(self):
        threshold = MODEL["Threshold"]
        below = np.nextafter(threshold, 0.0)
        tail = np.array([threshold, below, threshold, below])
        scores = np.concatenate([np.zeros(64), tail])
        self.assertEqual(study.alert_rate([scores], threshold), 0.5)
        self.assertEqual(study.alert_rate([scores], np.nextafter(threshold, 1.0)), 0.0)

    def test_paths_are_pooled_by_trade_with_their_own_warmup(self):
        # 10 post-warm-up trades all alerting, 30 none: pooled 10/40, not the per-path mean 0.5.
        a = np.concatenate([np.zeros(64), np.ones(10)])
        b = np.concatenate([np.ones(64), np.zeros(30)])
        self.assertAlmostEqual(study.alert_rate([a, b], 0.5), 10 / 40, places=15)


class ScoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ensure_replay()

    def test_round_trip_matches_reference_formula(self):
        rng = np.random.default_rng(5)
        tapes = [np.array([1]), np.array([-1, -1, 1]), rng.choice([-1, 1], size=200),
                 persistent_signs(rng, 150, 0.9)]
        scores = study.score(tapes)
        self.assertEqual(len(scores), len(tapes))
        for signs, got in zip(tapes, scores):
            self.assertEqual(got.shape, (len(signs),))
            self.assertTrue(np.all((got > 0) & (got < 1)))
            np.testing.assert_allclose(got, reference_scores(signs), rtol=0, atol=1e-12)

    def test_paths_are_independent(self):
        # Each JSON line resets detector state: scoring a tape alone or after another is identical.
        rng = np.random.default_rng(8)
        a, b = rng.choice([-1, 1], size=120), rng.choice([-1, 1], size=90)
        alone = study.score([b])[0]
        after = study.score([a, b])[1]
        np.testing.assert_array_equal(alone, after)

    def test_accepts_int64_tape_column(self):
        tape = np.array([[0, 1, 100, 1], [1, -1, 200, 2], [2, -1, 50, 1]], dtype=np.int64)
        np.testing.assert_allclose(study.score([tape[:, 1]])[0], reference_scores([1, -1, -1]),
                                   rtol=0, atol=1e-12)


class MainTests(unittest.TestCase):
    SYMBOLS = ("AAA", "BBB")

    @classmethod
    def setUpClass(cls):
        ensure_replay()
        cls.tmp = tempfile.TemporaryDirectory()
        tapes = Path(cls.tmp.name)
        rng = np.random.default_rng(21)
        cls.signs = {"AAA": persistent_signs(rng, 400, 0.9), "BBB": rng.choice([-1, 1], size=300)}
        cls.summaries = {}
        for k, symbol in enumerate(cls.SYMBOLS):
            signs = cls.signs[symbol]
            n = len(signs)
            fills = rng.integers(1, 4, size=n)
            rows = np.column_stack([np.arange(n) * 1000 + 34_200_000_000_000, signs,
                                    rng.integers(1, 500, size=n), fills])
            with open(tapes / f"{symbol}.trades.csv", "w") as f:
                f.write("timestamp_ns,sign,shares,fills\n")
                for row in rows:
                    f.write(",".join(str(int(v)) for v in row) + "\n")
            summary = {"Symbol": symbol, "PrintableInHours": int(fills.sum()) + 7 * k,
                       "MultiFillTrades": int((fills > 1).sum()), "BuyShare": float((signs > 0).mean()),
                       "HiddenShares": 1500 + k, "DisplayedShares": 8500 + 3 * k,
                       "AtHeadShare": 0.97 - 0.01 * k, "Orphans": k, "Crossed": 2 * k,
                       "AtHeadShareE": 0.98 - 0.01 * k, "AtHeadShareC": 0.4 + 0.1 * k,
                       "EndOfMessages": True, "OpenOrders": 0}
            (tapes / f"{symbol}.summary.json").write_text(json.dumps(summary))
            cls.summaries[symbol] = summary

        committed = ROOT / "results" / "itch_tapes.json"
        before = hashlib.sha256(committed.read_bytes()).hexdigest() if committed.exists() else None
        cls.out = tapes / "out" / "study.json"
        cls.out.parent.mkdir()
        argv = ["study.py", "--tapes", str(tapes), "--date", "2000-01-03", "--out", str(cls.out), *cls.SYMBOLS]
        stdout = io.StringIO()
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(stdout):
            study.main()
        cls.stdout = stdout.getvalue()
        cls.committed_unchanged = before == (hashlib.sha256(committed.read_bytes()).hexdigest()
                                             if committed.exists() else None)
        cls.result = json.loads(cls.out.read_text())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_does_not_touch_committed_results(self):
        self.assertTrue(self.committed_unchanged)

    def test_header_fields(self):
        self.assertEqual(self.result["date"], "2000-01-03")
        self.assertEqual(self.result["threshold"], MODEL["Threshold"])
        self.assertEqual(self.result["warmup"], study.WARMUP)
        self.assertEqual(list(self.result["symbols"]), list(self.SYMBOLS))

    def test_simulated_background_reproduces_committed_output(self):
        # The background block does not depend on the tapes, so it must match results/itch_tapes.json.
        committed = json.loads((ROOT / "results" / "itch_tapes.json").read_text())
        if committed["threshold"] != MODEL["Threshold"]:
            self.skipTest("results/itch_tapes.json was produced with a different model.json")
        got, want = self.result["simulated_background"], committed["simulated_background"]
        self.assertEqual(got["trades"], want["trades"])
        self.assertAlmostEqual(got["alert_rate"], want["alert_rate"], delta=1e-12)
        for lag, value in want["autocorrelation"].items():
            self.assertAlmostEqual(got["autocorrelation"][lag], value, delta=1e-12)

    def test_summary_fields_are_copied_and_derived(self):
        for symbol in self.SYMBOLS:
            r, s, n = self.result["symbols"][symbol], self.summaries[symbol], len(self.signs[symbol])
            self.assertEqual(r["trades"], n)
            self.assertEqual(r["executions"], s["PrintableInHours"])
            self.assertAlmostEqual(r["multi_fill_trades"], s["MultiFillTrades"] / n, places=15)
            self.assertEqual(r["buy_share"], s["BuyShare"])
            self.assertAlmostEqual(r["hidden_share_of_volume"],
                                   s["HiddenShares"] / (s["HiddenShares"] + s["DisplayedShares"]), places=15)
            self.assertEqual(r["executions_at_queue_head"], s["AtHeadShare"])
            self.assertEqual(r["orphans"], s["Orphans"])
            self.assertEqual(r["crossed_updates"], s["Crossed"])
            self.assertEqual(r["e_fills_at_queue_head"], s["AtHeadShareE"])
            self.assertEqual(r["c_fills_at_queue_head"], s["AtHeadShareC"])
            self.assertEqual(r["open_orders_at_end"], 0)

    def test_autocorrelation_and_alert_rates_from_tape_signs(self):
        threshold = MODEL["Threshold"]
        rng = np.random.default_rng(7)  # study.main() draws one permutation per symbol, in order
        for symbol in self.SYMBOLS:
            r, signs = self.result["symbols"][symbol], self.signs[symbol]
            want_ac = study.autocorrelation(signs.astype(float))
            for lag in study.LAGS:
                self.assertAlmostEqual(r["autocorrelation"][str(lag)], want_ac[lag], delta=1e-12)
            real = reference_scores(signs)[study.WARMUP:]
            shuffled = reference_scores(rng.permutation(signs))[study.WARMUP:]
            self.assertAlmostEqual(r["alert_rate"], float(np.mean(real >= threshold)), delta=1e-12)
            self.assertAlmostEqual(r["alert_rate_shuffled"], float(np.mean(shuffled >= threshold)), delta=1e-12)

    def test_persistent_tape_alerts_more_than_its_shuffle(self):
        r = self.result["symbols"]["AAA"]
        self.assertGreater(r["autocorrelation"]["1"], 0.5)
        self.assertGreater(r["alert_rate"], r["alert_rate_shuffled"])

    def test_prints_one_line_per_symbol(self):
        lines = self.stdout.strip().splitlines()
        self.assertEqual(len(lines), 1 + len(self.SYMBOLS))
        self.assertTrue(lines[0].startswith("simulated background: alert "))
        for line, symbol in zip(lines[1:], self.SYMBOLS):
            self.assertTrue(line.startswith(f"{symbol}: {len(self.signs[symbol])} trades"), line)


if __name__ == "__main__":
    unittest.main()


class TransferTest(unittest.TestCase):
    def test_fitted_day_flags_its_own_share(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("itch_transfer", ROOT / "itch" / "transfer.py")
        transfer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(transfer)
        rng = np.random.default_rng(0)
        warm = transfer.WARMUP
        a = np.r_[np.full(warm, 9.0), rng.random(10_000)]
        b = np.r_[np.full(warm, 9.0), rng.random(10_000) * 2]  # a shifted distribution
        fitted, rates = transfer.transfer({"a": a, "b": b})
        self.assertAlmostEqual(rates["a"]["a"], 0.05, delta=0.001)
        self.assertAlmostEqual(rates["b"]["b"], 0.05, delta=0.001)
        self.assertGreater(rates["a"]["b"], 0.4)  # b's scores exceed a's cutoff far more often
        self.assertLess(rates["b"]["a"], 0.001)
        self.assertGreater(fitted["b"], fitted["a"])


class IncompleteSessionTest(unittest.TestCase):
    def test_open_orders_or_missing_end_event_are_rejected(self):
        for bad in ({"EndOfMessages": False, "OpenOrders": 0}, {"EndOfMessages": True, "OpenOrders": 3}):
            with tempfile.TemporaryDirectory() as tmp:
                tapes = Path(tmp)
                (tapes / "X.trades.csv").write_text("timestamp_ns,sign,shares,fills\n1,1,100,1\n")
                (tapes / "X.summary.json").write_text(json.dumps(bad))
                argv = ["study.py", "--tapes", tmp, "--date", "2000-01-03", "--out", str(tapes / "o.json"), "X"]
                with mock.patch.object(sys, "argv", argv), self.assertRaises(SystemExit) as cm:
                    study.main()
                self.assertIn("incomplete session", str(cm.exception))
