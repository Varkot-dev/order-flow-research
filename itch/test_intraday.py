"""Tests for itch/intraday.py on synthetic tapes only: no network and no real tapes.

Run from the repository root:
    OPENBLAS_NUM_THREADS=1 python -m unittest discover -s itch
The end-to-end test calls the Go replay binary and builds it when it is missing.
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
import intraday as it
from itch import study

ROOT = it.ROOT
THRESHOLD = json.loads((ROOT / "results" / "model.json").read_text())["Threshold"]
MINUTE = 60 * 10**9


def ensure_replay():
    if (ROOT / "replay").exists():
        return
    go = shutil.which("go")
    if go is None:
        raise unittest.SkipTest("Go toolchain not found and replay binary is missing")
    subprocess.run([go, "build", "-buildvcs=false", "-o", "replay", "."], cwd=ROOT, check=True)


def write_day(directory, symbol, timestamps, signs, fills, complete=True):
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / f"{symbol}.trades.csv", "w") as f:
        f.write("timestamp_ns,sign,shares,fills\n")
        for t, s, k in zip(timestamps, signs, fills):
            f.write(f"{t},{s},100,{k}\n")
    (directory / f"{symbol}.summary.json").write_text(json.dumps(
        {"Symbol": symbol, "EndOfMessages": complete, "OpenOrders": 0 if complete else 3}))


def even_timestamps(per_bin):
    """per_bin[b] trades spread evenly across bin b."""
    out = []
    for b, n in enumerate(per_bin):
        start = it.OPEN_NS + b * it.BIN_NS
        out += [start + j * (it.BIN_NS // max(n, 1)) for j in range(n)]
    return np.array(out, dtype=np.int64)


def persistent(rng, n, stay=0.7):
    s = rng.choice([-1, 1], n)
    for i in range(1, n):
        if rng.random() < stay:
            s[i] = s[i - 1]
    return s


class Binning(unittest.TestCase):
    def test_thirteen_labels(self):
        labels = it.bin_labels()
        self.assertEqual(it.BINS, 13)
        self.assertEqual(len(labels), 13)
        self.assertEqual((labels[0], labels[1], labels[-1]), ("09:30", "10:00", "15:30"))

    def test_boundaries(self):
        ts = [it.OPEN_NS, it.OPEN_NS + 30 * MINUTE - 1, it.OPEN_NS + 30 * MINUTE,
              it.CLOSE_NS - 30 * MINUTE - 1, it.CLOSE_NS - 30 * MINUTE, it.CLOSE_NS - 1]
        self.assertEqual(it.clock_bin(ts).tolist(), [0, 0, 1, 11, 12, 12])
        self.assertEqual(it.OPEN_NS, 34_200 * 10**9)
        self.assertEqual(it.CLOSE_NS, 57_600 * 10**9)

    def test_outside_regular_hours_is_refused(self):
        for t in (it.OPEN_NS - 1, it.CLOSE_NS, it.CLOSE_NS + MINUTE):
            with self.assertRaises(ValueError):
                it.clock_bin([it.OPEN_NS, t])


class Placebo(unittest.TestCase):
    def setUp(self):
        self.bins = it.clock_bin(even_timestamps([50, 0, 7, 1, 120] + [3] * 8))

    def test_values_stay_in_their_bin(self):
        positions = np.arange(len(self.bins))
        out = it.shuffle_within_bins(positions, self.bins, np.random.default_rng(1))
        np.testing.assert_array_equal(self.bins[out], self.bins)
        for b in np.unique(self.bins):
            m = self.bins == b
            self.assertEqual(sorted(out[m]), sorted(positions[m]))
        self.assertFalse(np.array_equal(out, positions))

    def test_keeps_bin_buy_share_and_input(self):
        signs = persistent(np.random.default_rng(3), len(self.bins))
        before = signs.copy()
        out = it.shuffle_within_bins(signs, self.bins, np.random.default_rng(2))
        np.testing.assert_array_equal(signs, before)
        for b in np.unique(self.bins):
            m = self.bins == b
            self.assertEqual(out[m].sum(), signs[m].sum())

    def test_seeded(self):
        signs = persistent(np.random.default_rng(3), len(self.bins))
        a = it.shuffle_within_bins(signs, self.bins, np.random.default_rng(it.tape_seed("2000-01-03", "X")))
        b = it.shuffle_within_bins(signs, self.bins, np.random.default_rng(it.tape_seed("2000-01-03", "X")))
        np.testing.assert_array_equal(a, b)


class BinStats(unittest.TestCase):
    def test_counts_rates_and_warmup(self):
        ts = even_timestamps([100, 0, 50] + [0] * 10)
        n = len(ts)
        signs = np.where(np.arange(n) % 3 == 0, -1, 1)
        fills = np.where(np.arange(n) < 100, 1, 3)
        tape = np.column_stack([ts, signs, np.full(n, 100), fills])
        real = np.where(np.arange(n) < 70, 1.0, 0.0)   # alerts at positions 0-69, 64-69 after warm-up
        rows = it.bin_stats(tape, real, [real.copy()], threshold=0.5, sim_rate=0.1)
        self.assertEqual(len(rows), 13)
        b0, b1, b2 = rows[0], rows[1], rows[2]
        self.assertEqual((b0["trades"], b0["scored_trades"], b0["alerts"]), (100, 100 - study.WARMUP, 6))
        self.assertAlmostEqual(b0["alert_rate"], 6 / 36)
        self.assertAlmostEqual(b0["trades_per_minute"], 100 / 30)
        self.assertAlmostEqual(b0["excess_alerts_over_simulation"], 6 - 0.1 * 36)
        self.assertEqual(b0["ordering_alerts"], 0)
        self.assertAlmostEqual(b0["alert_rate_shuffled"], b0["alert_rate"])
        self.assertAlmostEqual(b0["buy_share"], float((signs[:100] > 0).mean()))
        self.assertEqual(b0["mean_fills"], 1)
        self.assertAlmostEqual(b0["lag1_autocorrelation"], study.autocorrelation(signs[:100].astype(float))[1])
        self.assertEqual((b2["trades"], b2["scored_trades"], b2["alerts"], b2["mean_fills"]), (50, 50, 0, 3))
        self.assertIsNone(b1["alert_rate"])
        self.assertIsNone(b1["lag1_autocorrelation"])
        self.assertIsNone(b1["buy_share"])
        self.assertEqual(sum(r["trades"] for r in rows), n)

    def test_constant_bin_has_no_autocorrelation(self):
        self.assertIsNone(it.lag_correlation(np.ones(40), 1))
        self.assertIsNone(it.lag_correlation(np.array([1, -1]), 1))


class Spearman(unittest.TestCase):
    def test_monotone_and_ties(self):
        self.assertAlmostEqual(it.spearman([1, 2, 3, 4], [10, 20, 30, 45]), 1)
        self.assertAlmostEqual(it.spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1)
        want = np.corrcoef([1, 2.5, 2.5, 4], [1, 3, 2, 4])[0, 1]
        self.assertAlmostEqual(it.spearman([1, 2, 2, 3], [1, 3, 2, 4]), want)

    def test_missing_and_degenerate(self):
        self.assertAlmostEqual(it.spearman([1, None, 2, 3], [1, 5, 2, 3]), 1)
        self.assertIsNone(it.spearman([1, 2, None], [1, 2, 3]))
        self.assertIsNone(it.spearman([1, 1, 1], [1, 2, 3]))


class EndToEnd(unittest.TestCase):
    SYMBOLS = ("AAA", "BBB")

    @classmethod
    def setUpClass(cls):
        ensure_replay()
        cls.tmp = tempfile.TemporaryDirectory()
        base = Path(cls.tmp.name)
        rng = np.random.default_rng(11)
        cls.tapes = {}
        cls.dirs = {}
        for d, date in enumerate(("2000-01-03", "2000-01-04")):
            cls.dirs[date] = base / date
            per_bin = [60 - 3 * b + 10 * d for b in range(13)]
            ts = even_timestamps(per_bin)
            bins = it.clock_bin(ts)
            fills = rng.integers(1, 4, len(ts))
            tapes = {"AAA": persistent(rng, len(ts)),
                     # One sign per bin: a within-bin shuffle cannot change this tape.
                     "BBB": np.where(bins % 2 == 0, 1, -1)}
            for symbol, signs in tapes.items():
                write_day(cls.dirs[date], symbol, ts, signs, fills)
                cls.tapes[date, symbol] = np.column_stack([ts, signs, np.full(len(ts), 100), fills])
        committed = ROOT / "results" / "itch_intraday.json"
        before = hashlib.sha256(committed.read_bytes()).hexdigest() if committed.exists() else None
        cls.out = base / "out" / "intraday.json"
        cls.argv = [*(f"--day={date}={p}" for date, p in cls.dirs.items()), "--shuffles", "3",
                    "--out", str(cls.out), *cls.SYMBOLS]
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            it.main(cls.argv)
        cls.stdout = stdout.getvalue()
        cls.result = json.loads(cls.out.read_text())
        after = hashlib.sha256(committed.read_bytes()).hexdigest() if committed.exists() else None
        cls.committed_unchanged = before == after

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_does_not_touch_committed_results(self):
        self.assertTrue(self.committed_unchanged)

    def test_structure(self):
        r = self.result
        self.assertEqual(r["bins"], it.bin_labels())
        self.assertEqual(r["threshold"], THRESHOLD)
        self.assertEqual(list(r["days"]), list(self.dirs))
        for date in self.dirs:
            for symbol in self.SYMBOLS:
                rows = r["days"][date][symbol]["bins"]
                n = len(self.tapes[date, symbol])
                self.assertEqual(len(rows), 13)
                self.assertEqual(sum(x["trades"] for x in rows), n)
                self.assertEqual(sum(x["scored_trades"] for x in rows), n - study.WARMUP)
        for s in self.SYMBOLS:
            self.assertEqual(set(r["summary"]["table"][s]), set(it.bin_labels()))
            shares = r["summary"]["concentration"][s]
            self.assertAlmostEqual(sum(x["trade_share"] for x in shares.values()), 1)
        ia = r["summary"]["intensity"]["alert_rate"]["all_bins"]
        self.assertEqual(set(ia["per_symbol"]), set(self.SYMBOLS))

    def test_alerts_match_direct_scoring(self):
        for (date, symbol), tape in self.tapes.items():
            scores = study.score([tape[:, 1]])[0]
            bins = it.clock_bin(tape[:, 0])
            alert = (scores >= THRESHOLD) & (np.arange(len(tape)) >= study.WARMUP)
            got = [x["alerts"] for x in self.result["days"][date][symbol]["bins"]]
            self.assertEqual(got, [int(alert[bins == b].sum()) for b in range(13)])
            whole = self.result["days"][date][symbol]["alert_rate"]
            self.assertAlmostEqual(whole, float(np.mean(scores[study.WARMUP:] >= THRESHOLD)))

    def test_placebo_is_the_seeded_within_bin_shuffle(self):
        tape = self.tapes["2000-01-04", "AAA"]
        bins = it.clock_bin(tape[:, 0])
        rng = np.random.default_rng(it.tape_seed("2000-01-04", "AAA"))
        shuffled = study.score([it.shuffle_within_bins(tape[:, 1], bins, rng) for _ in range(3)])
        scored = np.arange(len(tape)) >= study.WARMUP
        mean_alert = np.mean([s >= THRESHOLD for s in shuffled], axis=0)
        for b, row in enumerate(self.result["days"]["2000-01-04"]["AAA"]["bins"]):
            m = (bins == b) & scored
            self.assertAlmostEqual(row["alert_rate_shuffled"], mean_alert[m].mean())

    def test_constant_bins_survive_the_placebo(self):
        for date in self.dirs:
            for row in self.result["days"][date]["BBB"]["bins"]:
                self.assertAlmostEqual(row["alert_rate_shuffled"], row["alert_rate"])
                self.assertAlmostEqual(row["ordering_alerts"], 0)

    def test_deterministic(self):
        again = Path(self.tmp.name) / "again.json"
        argv = [a if not a.endswith("intraday.json") else str(again) for a in self.argv]
        with contextlib.redirect_stdout(io.StringIO()):
            it.main(argv)
        self.assertEqual(again.read_text(), self.out.read_text())

    def test_prints_table(self):
        lines = self.stdout.strip().splitlines()
        self.assertEqual(len(lines), 2 + 13 + 1)
        self.assertTrue(lines[2].startswith("09:30"))
        self.assertTrue(lines[14].startswith("15:30"))

    def test_incomplete_session_is_refused(self):
        bad = Path(self.tmp.name) / "bad"
        write_day(bad, "AAA", even_timestamps([80] + [0] * 12), np.ones(80, int), np.ones(80, int), complete=False)
        with self.assertRaises(SystemExit), contextlib.redirect_stdout(io.StringIO()):
            it.main([f"--day=2000-01-05={bad}", "--out", str(bad / "o.json"), "AAA"])


if __name__ == "__main__":
    unittest.main()
