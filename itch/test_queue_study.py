"""Tests for queue_study.py on synthetic itchqueue CSVs and summaries."""
import contextlib
import importlib.util
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("itch_queue_study", ROOT / "itch" / "queue_study.py")
qs = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(qs)

HEADER = ("join_ns,side,price,rel_ticks,join_class,ahead_shares,ahead_orders,best_shares,opp_shares,"
          "spread_ticks,shares,replace,outcome,end_msg,filled_shares,fills,first_fill_ns,life_ns,through_ns")


def row(ahead, shares, outcome, join_class="best", wait=None, join_ns=1):
    fills = 1 if outcome in ("filled", "partly_cancelled") else 0
    end = {"filled": "E", "partly_cancelled": "X", "cancelled": "D"}.get(outcome, "")
    w = "" if wait is None else str(wait)
    return (f"{join_ns},B,1000000,0,{join_class},{ahead},1,{ahead},100,1,{shares},0,{outcome},{end},"
            f"{shares if fills else 0},{fills},{w},5000,")


def write_day(directory, symbol, rows, end=True):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{symbol}.queue.csv").write_text(HEADER + "\n" + "".join(r + "\n" for r in rows))
    (directory / f"{symbol}.queue.json").write_text(json.dumps({
        "Symbol": symbol, "EndOfMessages": end, "ClosedAtEOF": not end, "OpenNs": 0, "CloseNs": 10,
        "Joins": len(rows), "ReplaceJoins": 0, "Jumped": 0, "JumpedUnfilled": 0, "Orphans": 0, "Crossed": 0}))


def simulated_rows(rng, n):
    """Fill probability falls with queue ahead and with own size."""
    rows = []
    for _ in range(n):
        ahead = int(rng.choice([0, 50, 300, 1500, 8000, 30000]))
        shares = int(rng.choice([1, 100, 1000]))
        p = 1 / (1 + math.exp(-(1.5 - 0.35 * math.log1p(ahead) - 0.4 * math.log(shares))))
        outcome = "filled" if rng.random() < p else "cancelled"
        if rng.random() < 0.02:
            outcome = "open"
        rows.append(row(ahead, shares, outcome, wait=1000 if outcome == "filled" else None))
    # Deep joins at empty levels: nothing ahead, never fill. The default model leaves them out.
    rows += [row(0, 100, "cancelled", "deeper") for _ in range(n // 4)]
    return rows


class StatsTests(unittest.TestCase):
    def test_wilson(self):
        lo, hi = qs.wilson(5, 10)
        self.assertAlmostEqual(lo, 0.2365931, places=6)
        self.assertAlmostEqual(hi, 0.7634069, places=6)
        lo, hi = qs.wilson(0, 10)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.2775328, places=6)
        self.assertTrue(all(math.isnan(v) for v in qs.wilson(0, 0)))

    def test_auc_counts_ties_half(self):
        self.assertAlmostEqual(qs.auc([1, 0, 1, 0], [1, 1, 2, 0]), 3.5 / 4)
        self.assertTrue(math.isnan(qs.auc([1, 1], [0.2, 0.3])))
        rng = np.random.default_rng(1)
        y = rng.random(500) < 0.3
        s = np.round(rng.random(500) + 0.3 * y, 1)  # many ties
        pairs = [(a > b) + 0.5 * (a == b) for a in s[y] for b in s[~y]]
        self.assertAlmostEqual(qs.auc(y, s), float(np.mean(pairs)), places=12)

    def test_logistic_recovers_coefficients(self):
        rng = np.random.default_rng(2)
        x = np.column_stack([np.ones(40000), rng.normal(size=40000), rng.normal(size=40000)])
        w = np.array([-0.5, 1.2, -0.7])
        y = (rng.random(40000) < qs.predict(w, x)).astype(float)
        np.testing.assert_allclose(qs.fit_logistic(x, y), w, atol=0.06)

    def test_calibrated_probabilities_score_as_calibrated(self):
        rng = np.random.default_rng(3)
        p = rng.uniform(0.05, 0.95, 50000)
        y = (rng.random(50000) < p).astype(float)
        c = qs.calibration(y, p)
        self.assertAlmostEqual(c["calibration_slope"], 1, delta=0.05)
        self.assertAlmostEqual(c["calibration_intercept"], 0, delta=0.05)
        self.assertEqual(sum(b["n"] for b in c["reliability"]), 50000)
        for b in c["reliability"]:
            self.assertAlmostEqual(b["observed"], b["mean_predicted"], delta=0.03)


class TableTests(unittest.TestCase):
    def test_day_tables(self):
        rows = [
            row(0, 100, "filled", "improve", wait=2_000_000_000),
            row(0, 100, "cancelled", "improve"),
            row(100, 100, "partly_cancelled", "best", wait=4_000_000_000),
            row(101, 100, "cancelled", "best"),
            row(500, 100, "filled", "behind1", wait=6_000_000_000),
            row(501, 100, "cancelled", "behind1"),
            row(10000, 100, "cancelled", "deeper"),
            row(10001, 100, "open", "best"),  # censored: counted, not rated
        ]
        with tempfile.TemporaryDirectory() as d:
            write_day(d, "SYM", rows)
            _, data = qs.load(d, "SYM")
        t = qs.day_tables(data)
        self.assertEqual((t["orders"], t["censored_open"]), (8, 1))
        self.assertEqual(t["outcomes"], {"cancelled": 4, "filled": 2, "open": 1, "partly_cancelled": 1})
        o = t["overall"]
        self.assertEqual((o["n"], o["fills"], o["full_fills"]), (7, 3, 2))
        self.assertAlmostEqual(o["median_wait_to_first_fill_s"], 4.0)
        self.assertEqual(list(o["ci95"]), list(qs.wilson(3, 7)))
        by_class = {r["join_class"]: (r["n"], r["fills"]) for r in t["by_join_class"]}
        self.assertEqual(by_class, {"improve": (2, 1), "best": (2, 1), "behind1": (2, 1), "deeper": (1, 0),
                                    "empty": (0, 0)})
        self.assertTrue(math.isnan(t["by_join_class"][-1]["fill_rate"]))
        by_ahead = {r["bucket"]: (r["n"], r["fills"]) for r in t["by_ahead_shares"]["all"]}
        self.assertEqual(by_ahead, {"0": (2, 1), "1-100": (1, 1), "101-500": (2, 1), "501-2000": (1, 0),
                                    "2001-10000": (1, 0), ">10000": (0, 0)})
        best = {r["bucket"]: r["n"] for r in t["by_ahead_shares"]["best"]}
        self.assertEqual(best["1-100"] + best["101-500"] + best[">10000"], 2)

    def test_load_checks(self):
        with tempfile.TemporaryDirectory() as d:
            write_day(d, "SYM", [row(0, 1, "filled")], end=False)
            with self.assertRaisesRegex(ValueError, "end-of-messages"):
                qs.load(d, "SYM")
            qs.load(d, "SYM", partial=True)
            write_day(d, "SYM", [row(0, 1, "exploded")])
            with self.assertRaisesRegex(ValueError, "unknown outcomes"):
                qs.load(d, "SYM")
            write_day(d, "SYM", [row(0, 1, "filled")])
            (Path(d) / "SYM.queue.csv").write_text(HEADER + "\n")
            with self.assertRaisesRegex(ValueError, "0 rows"):
                qs.load(d, "SYM")
            with self.assertRaisesRegex(ValueError, "not OTHER"):
                (Path(d) / "OTHER.queue.json").write_text(json.dumps({"Symbol": "SYM"}))
                qs.load(d, "OTHER")


class EndToEndTests(unittest.TestCase):
    def test_two_days_model_beats_queue_only_baseline(self):
        rng = np.random.default_rng(4)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for day in ("a", "b", "c"):
                write_day(d / day, "SYM", simulated_rows(rng, 4000))
            out = d / "out.json"
            with contextlib.redirect_stdout(io.StringIO()) as log:
                qs.main(["--day", f"2019-01-0{1}={d / 'a'}", "--day", f"2019-01-02={d / 'b'}",
                         "--day", f"2019-01-03={d / 'c'}", "--out", str(out), "SYM"])
            self.assertIn("held out 2019-01-03", log.getvalue())
            text = out.read_text()
            self.assertNotIn("NaN", text)
            r = json.loads(text)
            with contextlib.redirect_stdout(io.StringIO()):
                qs.main(["--day", f"2019-01-01={d / 'a'}", "--day", f"2019-01-02={d / 'b'}",
                         "--model-classes", "all", "--out", str(out), "SYM"])
            pooled = json.loads(out.read_text())
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                qs.main(["--day", f"x={d / 'a'}", "--model-classes", "best,nowhere", "SYM"])
        self.assertEqual(r["model_join_classes"], ["best"])
        self.assertEqual(pooled["model_join_classes"], qs.CLASSES)
        days = r["symbols"]["SYM"]["days"]
        best_n = {k: next(c["n"] for c in t["by_join_class"] if c["join_class"] == "best") for k, t in days.items()}
        self.assertEqual(r["symbols"]["SYM"]["leave_one_day_out"]["2019-01-03"]["test_n"], best_n["2019-01-03"])
        e = pooled["symbols"]["SYM"]["leave_one_day_out"]["2019-01-01"]
        self.assertEqual(e["test_n"], days["2019-01-01"]["overall"]["n"])
        self.assertFalse(r["probe"])
        lodo = r["symbols"]["SYM"]["leave_one_day_out"]
        self.assertEqual(set(lodo), {"2019-01-01", "2019-01-02", "2019-01-03"})
        for e in lodo.values():
            self.assertEqual(len(e["train_days"]), 2)
            self.assertGreater(e["auc_gain"], 0.02)
            c = e["model"]["coefficients"]
            self.assertAlmostEqual(c["log1p_ahead_shares"], -0.35, delta=0.08)
            self.assertAlmostEqual(c["log_shares"], -0.4, delta=0.08)
            self.assertAlmostEqual(e["model"]["calibration_slope"], 1, delta=0.2)
            self.assertLess(e["model"]["brier"], e["baseline"]["brier"])
        day = r["symbols"]["SYM"]["days"]["2019-01-01"]
        self.assertEqual(day["orders"], 5000)
        self.assertGreater(day["censored_open"], 0)
        rates = [b["fill_rate"] for b in day["by_ahead_shares"]["best"]]
        self.assertTrue(all(a > b for a, b in zip(rates, rates[1:])), rates)
        # Zero ahead pooled over classes mixes in the deep joins that never fill.
        self.assertLess(day["by_ahead_shares"]["all"][0]["fill_rate"], rates[0])

    def test_one_day_skips_model_and_rejects_bad_day(self):
        with tempfile.TemporaryDirectory() as d:
            write_day(d, "SYM", simulated_rows(np.random.default_rng(5), 300), end=False)
            out = Path(d) / "out.json"
            with contextlib.redirect_stdout(io.StringIO()):
                qs.main(["--partial", "--day", f"2019-12-30={d}", "--out", str(out), "SYM"])
            r = json.loads(out.read_text())
            self.assertTrue(r["probe"])
            self.assertIn("skipped", r["symbols"]["SYM"]["leave_one_day_out"])
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                qs.main(["--day", "nodir", "SYM"])


if __name__ == "__main__":
    unittest.main()
