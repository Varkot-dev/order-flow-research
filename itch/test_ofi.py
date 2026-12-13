"""Tests for the order-flow imbalance study in ofi.py, on synthetic quotes only."""
import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("itch_ofi", ROOT / "itch" / "ofi.py")
ofi = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ofi)

S = 1_000_000_000  # one second in ns

# timestamp, bid, bid size, ask, ask size; each step changes one thing, with its e_n by hand.
HAND = np.array([
    [0 * S // 2, 1000, 100, 1002, 200],
    [1 * S // 2, 1000, 150, 1002, 200],  # bid size up 50:            +50
    [2 * S // 2 + 1, 1001, 30, 1002, 200],  # bid improves, 30 new:  +30
    [5 * S // 2, 1000, 80, 1002, 200],   # bid falls, old 30 lost:    -30
    [6 * S // 2, 1000, 80, 1001, 40],    # ask improves, 40 new:      -40
    [7 * S // 2, 1000, 80, 1001, 10],    # ask size down 30:          +30
    [8 * S // 2, 1000, 80, 1003, 500],   # ask retreats, old 10 gone: +10
    [9 * S // 2, 1001, 5, 1004, 7],      # both move up: 5 + 500     +505
], dtype=np.int64)
HAND_E = [50, 30, -30, -40, 30, 10, 505]


def write_day(directory, symbol, quotes, end=True, open_orders=0):
    directory.mkdir(parents=True, exist_ok=True)
    rows = "\n".join(",".join(str(int(v)) for v in r) for r in quotes)
    (directory / f"{symbol}.quotes.csv").write_text("timestamp_ns,bid,bid_size,ask,ask_size\n" + rows + "\n")
    (directory / f"{symbol}.quotes.json").write_text(json.dumps(
        {"EndOfMessages": end, "OpenOrders": open_orders, "Orphans": 0, "QuoteRows": len(quotes),
         "OpenNs": int(quotes[0][0]), "CloseNs": int(quotes[-1][0])}))


def random_quotes(rng, n=4000, start=34_200 * S):
    """A one-tick-spread book whose bid and ask step together when one side's queue empties."""
    rows, t, bid, qb, qa = [], start, 1_000_000, 500, 500
    for _ in range(n):
        t += int(rng.integers(1, 3 * S // 10))
        qb += int(rng.integers(-150, 151))
        qa += int(rng.integers(-150, 151))
        if qb <= 0:
            bid, qb, qa = bid - 100, int(rng.integers(100, 900)), int(rng.integers(100, 900))
        elif qa <= 0:
            bid, qb, qa = bid + 100, int(rng.integers(100, 900)), int(rng.integers(100, 900))
        rows.append([t, bid, qb, bid + 100, qa])
    return np.array(rows, dtype=np.int64)


class Arithmetic(unittest.TestCase):
    def test_event_ofi_by_hand(self):
        self.assertEqual(ofi.event_ofi(HAND).tolist(), HAND_E)

    def test_clean(self):
        q = np.array([
            [1, 1000, 10, 1001, 10],
            [2, 1000, 10, 0, 0],      # one-sided
            [3, 1000, 10, 1000, 5],   # locked, collapsed away by the next row
            [3, 1001, 10, 1000, 5],   # crossed
            [4, 999, 10, 1001, 10],
            [4, 999, 20, 1001, 10],   # last state at ts 4 is kept
        ], dtype=np.int64)
        c, counts = ofi.clean(q)
        self.assertEqual(c[:, 0].tolist(), [1, 4])
        self.assertEqual(c[1].tolist(), [4, 999, 20, 1001, 10])
        self.assertEqual(counts, {"rows": 6, "same_timestamp_collapsed": 2, "one_sided_dropped": 1,
                                  "locked_or_crossed_dropped": 1, "states_used": 2})

    def test_clock_intervals(self):
        # Boundaries at 0, 1, 2, 3 and 4 s: states in effect are rows 0, 1, 2 (1.0 s + 1 ns is after
        # the boundary, so row 1), 4 and 6.
        b = ofi.clock_bounds(HAND[:, 0], 1)
        self.assertEqual(b.tolist(), [0, 1, 2, 4, 6])
        iv = ofi.intervals(HAND, b, tick=1)
        self.assertEqual(iv["ofi"].tolist(), [50, 30, -70, 40])
        self.assertEqual(iv["updates"].tolist(), [1, 1, 2, 2])
        depth = (HAND[:, 2] + HAND[:, 4]) / 2
        self.assertAlmostEqual(iv["depth"][2], depth[2:5].mean())
        # Mids at the boundaries, with a tick of one price unit: 1001, 1001, 1001.5, 1000.5, 1001.5.
        self.assertEqual(iv["dmid"].tolist(), [0, 0.5, -1, 1])
        np.testing.assert_allclose(ofi.intervals(HAND, b)["dmid"], iv["dmid"] / 100)  # default tick
        np.testing.assert_allclose(iv["x"], iv["ofi"] / iv["depth"])

    def test_empty_clock_interval(self):
        q = np.array([[0, 1000, 10, 1001, 30], [5 * S, 1001, 10, 1002, 30]], dtype=np.int64)
        iv = ofi.intervals(q, ofi.clock_bounds(q[:, 0], 1), tick=1)
        self.assertEqual(iv["ofi"].tolist(), [0, 0, 0, 0, 10 + 30])
        self.assertEqual(iv["depth"][0], 20)
        self.assertEqual(iv["dmid"].tolist(), [0, 0, 0, 0, 1])

    def test_event_intervals(self):
        iv = ofi.intervals(HAND, ofi.event_bounds(len(HAND), 3))
        self.assertEqual(iv["ofi"].tolist(), [sum(HAND_E[:3]), sum(HAND_E[3:6])])  # last update dropped
        self.assertEqual(iv["updates"].tolist(), [3, 3])


class Regression(unittest.TestCase):
    def days(self, beta_now, beta_next, n=5000, noise=0.3, seed=0):
        """Interval data where y_k = beta_now x_k + beta_next x_k-1 + noise."""
        rng = np.random.default_rng(seed)
        out = {}
        for d in ("d1", "d2", "d3"):
            x = rng.normal(size=n)
            y = beta_now * x + noise * rng.normal(size=n)
            y[1:] += beta_next * x[:-1]
            out[d] = {"x": x, "dmid": y}
        return out

    def test_ols_recovers_coefficients(self):
        rng = np.random.default_rng(1)
        x1, x2 = rng.normal(size=(2, 20000))
        y = 0.25 + 1.5 * x1 - 0.7 * x2 + 0.1 * rng.normal(size=20000)
        np.testing.assert_allclose(ofi.ols([x1, x2], y), [0.25, 1.5, -0.7], atol=0.01)

    def test_lodo_contemporaneous(self):
        r = ofi.lodo(self.days(3.0, 0.0), 0)
        for held, coef in r["ofi"]["coef"].items():
            np.testing.assert_allclose(coef, [0, 3.0], atol=0.02, err_msg=held)
        pooled = r["ofi"]["pooled"]
        self.assertAlmostEqual(pooled["r2_vs_zero"], 1 - 0.09 / 9.09, delta=0.005)
        self.assertGreater(pooled["hit_rate"], 0.95)
        self.assertEqual(pooled["n"], 15000)

    def test_lodo_next(self):
        r = ofi.lodo(self.days(0.0, 2.0), 1)
        for coef in r["ofi"]["coef"].values():
            np.testing.assert_allclose(coef, [0, 2.0], atol=0.02)
        self.assertAlmostEqual(r["ofi"]["pooled"]["r2_vs_zero"], 1 - 0.09 / 4.09, delta=0.005)
        self.assertEqual(r["zero"]["pooled"]["r2_vs_zero"], 0)
        self.assertIsNone(r["zero"]["pooled"]["hit_rate"])
        self.assertLess(abs(r["lagged_mid"]["pooled"]["r2_vs_zero"]), 0.005)
        self.assertLess(abs(r["train_mean"]["pooled"]["r2_vs_zero"]), 0.005)
        self.assertEqual(len(r["train_mean"]["coef"]["d1"]), 1)
        self.assertEqual(r["ofi"]["pooled"]["n"], 3 * 4999)  # one pair lost per day

    def test_held_out_day_is_not_used_for_fitting(self):
        days = self.days(0.0, 2.0)
        days["d3"]["dmid"] = -days["d3"]["dmid"]  # the held-out day reverses the relation
        r = ofi.lodo(days, 1)
        np.testing.assert_allclose(r["ofi"]["coef"]["d3"], [0, 2.0], atol=0.02)
        self.assertLess(r["ofi"]["per_day"]["d3"]["r2_vs_zero"], -1)
        self.assertLess(r["ofi"]["per_day"]["d3"]["hit_rate"], 0.1)


class CLI(unittest.TestCase):
    def run_main(self, argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ofi.main(argv)
        return out.getvalue()

    def test_end_to_end(self):
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            argv = ["--seconds", "1", "10", "--events", "20", "--out", str(tmp / "o.json")]
            for i, d in enumerate(["2000-01-03", "2000-01-04", "2000-01-05"]):
                write_day(tmp / d, "AAA", random_quotes(rng))
                write_day(tmp / d, "BBB", random_quotes(rng, n=2000))
                argv += ["--day", f"{d}={tmp / d}"]
            text = self.run_main(argv + ["AAA", "BBB"])
            self.assertIn("wrote", text)
            r = json.loads((tmp / "o.json").read_text())
            self.assertEqual(set(r["symbols"]), {"AAA", "BBB"})
            res = r["symbols"]["AAA"]
            self.assertEqual(set(res["intervals"]), {"clock_1s", "clock_10s", "events_20"})
            self.assertEqual(res["states"]["2000-01-03"]["states_used"], 4000)
            ev = res["intervals"]["events_20"]
            self.assertEqual(ev["per_day"]["2000-01-04"]["intervals"], 4000 // 20 - 1)
            # Mid moves here only when a queue empties, which OFI records: the fit is mechanical.
            self.assertGreater(ev["contemporaneous"]["ofi"]["pooled"]["r2_vs_zero"], 0.2)
            self.assertEqual(set(ev["next"]), {"zero", "train_mean", "ofi", "lagged_mid", "ofi_plus_lagged_mid"})
            self.assertEqual(set(ev["next"]["ofi"]["per_day"]), {"2000-01-03", "2000-01-04", "2000-01-05"})
            self.assertTrue(r["sessions"]["BBB"]["2000-01-05"]["EndOfMessages"])

    def test_refusals(self):
        rng = np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            write_day(tmp / "a", "AAA", random_quotes(rng, n=200))
            write_day(tmp / "b", "AAA", random_quotes(rng, n=200), end=False)
            out = ["--out", str(tmp / "o.json")]
            with self.assertRaisesRegex(SystemExit, "two distinct days"):
                self.run_main(out + ["--day", f"x={tmp / 'a'}", "AAA"])
            with self.assertRaisesRegex(SystemExit, "two distinct days"):
                self.run_main(out + ["--day", f"x={tmp / 'a'}", "--day", f"x={tmp / 'b'}", "AAA"])
            both = ["--day", f"x={tmp / 'a'}", "--day", f"y={tmp / 'b'}", "AAA"]
            with self.assertRaisesRegex(SystemExit, "incomplete session"):
                self.run_main(out + both)
            self.assertFalse((tmp / "o.json").exists())
            self.run_main(out + ["--partial"] + both)
            self.assertTrue((tmp / "o.json").exists())


if __name__ == "__main__":
    unittest.main()
