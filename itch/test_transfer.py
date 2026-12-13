"""Tests for the leave-one-day-out threshold check in transfer.py, on synthetic data.

The CLI test calls the Go replay binary at the repository root; it is built with
`go build -buildvcs=false -o replay .` when missing, and the test skips when Go is unavailable.
"""
import contextlib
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

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("itch_transfer_lodo", ROOT / "itch" / "transfer.py")
transfer = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(transfer)
WARM = transfer.WARMUP


def ensure_replay():
    if (ROOT / "replay").exists():
        return
    go = shutil.which("go")
    if go is None:
        raise unittest.SkipTest("Go toolchain not found and replay is missing")
    subprocess.run([go, "build", "-buildvcs=false", "-o", "replay", "."], cwd=ROOT, check=True)


def tape(post):
    """A full score array whose post-warm-up part is `post`; the warm-up holds values that would
    distort every quantile if they were not dropped."""
    return np.r_[np.full(WARM, 1e9), np.asarray(post, float)]


class PooledQuantileTests(unittest.TestCase):
    def test_pooled_threshold_is_quantile_of_concatenation(self):
        # 0..199 pooled: numpy's linear rule puts the 95th percentile at index 0.95 * 199 = 189.05.
        self.assertAlmostEqual(transfer.pooled_threshold([np.arange(100.), np.arange(100., 200.)]),
                               189.05, places=12)
        # Unequal sizes: the larger day dominates. 0..9 and 10..999 -> index 0.95 * 999 = 949.05.
        self.assertAlmostEqual(transfer.pooled_threshold([np.arange(10.), np.arange(10., 1000.)]),
                               949.05, places=12)

    def test_lodo_thresholds_and_rates_by_hand(self):
        scores = {"X": {"a": tape(np.arange(100.)), "b": tape(np.arange(100., 200.)),
                        "c": tape(np.arange(200.))},
                  "Y": {"a": tape(np.arange(100.) * 2), "b": tape(np.arange(100.) * 2),
                        "c": tape(np.arange(100.) * 2)}}
        res = transfer.lodo(scores)
        # Hold out c for X: fit on a and b -> 189.05; c = 0..199 has 190..199 at or above: 10/200.
        x_c = res["per_symbol"]["X"]["c"]
        self.assertEqual(x_c["calibration_days"], ["a", "b"])
        self.assertAlmostEqual(x_c["threshold"], 189.05, places=12)
        self.assertEqual(x_c["flag_rate"], 10 / 200)
        # Hold out a for X: fit on b and c = 100..199 plus 0..199 (300 values, sorted index
        # 0.95 * 299 = 284.05). Sorted: 0..99 once, then 100..199 twice; index 284 -> 192, 285 -> 192.
        x_a = res["per_symbol"]["X"]["a"]
        self.assertAlmostEqual(x_a["threshold"], 192.0, places=12)
        self.assertEqual(x_a["flag_rate"], 0.0)
        # Y's days are identical: 95th percentile of 0,2,...,198 (x2 copies) and rate 5/100.
        y_a = res["per_symbol"]["Y"]["a"]
        expect = np.quantile(np.r_[np.arange(100.) * 2, np.arange(100.) * 2], 0.95)
        self.assertAlmostEqual(y_a["threshold"], expect, places=12)
        self.assertEqual(y_a["flag_rate"], 0.05)
        # Pooled across symbols, held-out c: b and a of both symbols.
        pool = np.concatenate([np.arange(100.), np.arange(100., 200.), np.arange(100.) * 2,
                               np.arange(100.) * 2])
        thr = float(np.quantile(pool, 0.95))
        self.assertAlmostEqual(res["pooled"]["c"]["threshold"], thr, places=12)
        self.assertEqual(res["pooled"]["c"]["flag_rate"]["X"], float(np.mean(np.arange(200.) >= thr)))
        both = np.r_[np.arange(200.), np.arange(100.) * 2]
        self.assertEqual(res["pooled"]["c"]["flag_rate_all_symbols"], float(np.mean(both >= thr)))

    def test_identical_days_hold_nominal_rate_everywhere(self):
        rng = np.random.default_rng(1)
        same = rng.permutation(np.arange(1000.))
        scores = {s: {d: tape(same) for d in "abcd"} for s in ("X", "Y")}
        res = transfer.lodo(scores)
        for by_k in res["curve"].values():
            for v in by_k.values():
                self.assertLess(v["max_abs_dev"], 1e-3)


class SubsetTests(unittest.TestCase):
    def test_enumeration(self):
        subsets = transfer.calibration_subsets(list("abcd"), "b")
        self.assertEqual(subsets, [("a",), ("c",), ("d",), ("a", "c"), ("a", "d"), ("c", "d"),
                                   ("a", "c", "d")])
        self.assertEqual(transfer.calibration_subsets(["a", "b"], "a"), [("b",)])

    def test_curve_case_counts_and_k1_matches_pairwise_transfer(self):
        rng = np.random.default_rng(2)
        days = [f"d{i}" for i in range(5)]
        scores = {s: {d: tape(rng.random(500) * (1 + i / 3)) for i, d in enumerate(days)}
                  for s in ("X", "Y", "Z")}
        res = transfer.lodo(scores)
        n = len(days)
        for mode in ("per_symbol", "pooled"):
            self.assertEqual(sorted(res["curve"][mode]), list(range(1, n)))
            for k, v in res["curve"][mode].items():
                self.assertEqual(v["cases"], n * math.comb(n - 1, k) * 3)
        # Size-1 subsets per symbol are exactly the off-diagonal of the one-day transfer matrix.
        devs = []
        for s in scores:
            _, rates = transfer.transfer(scores[s])
            mine = [abs(rates[f][t] - 0.05) for f in days for t in days if f != t]
            self.assertAlmostEqual(res["curve_by_symbol"]["per_symbol"][s][1]["mean_abs_dev"],
                                   np.mean(mine), places=12)
            self.assertEqual(res["curve_by_symbol"]["pooled"][s][2]["cases"], n * math.comb(n - 1, 2))
            devs += mine
        self.assertAlmostEqual(res["curve"]["per_symbol"][1]["mean_abs_dev"], np.mean(devs), places=12)

    def test_rejects_mismatched_days(self):
        with self.assertRaises(ValueError):
            transfer.lodo({"X": {"a": tape([1.]), "b": tape([1.])}, "Y": {"a": tape([1.])}})
        with self.assertRaises(ValueError):
            transfer.lodo({"X": {"a": tape([1.])}})


class DiagnosticsTests(unittest.TestCase):
    def test_features_and_within_symbol_rank_correlation(self):
        signs = {"X": {"a": np.array([1, 1, 1, -1]), "b": np.array([1, -1, 1, -1])},
                 "Y": {"a": np.array([-1, -1, -1, 1]), "b": np.array([1, 1, 1, -1])}}
        lodo = {"X": {"a": {"flag_rate": 0.08}, "b": {"flag_rate": 0.02}},
                "Y": {"a": {"flag_rate": 0.01}, "b": {"flag_rate": 0.09}}}
        d = transfer.day_diagnostics(signs, lodo)
        rows = {(r["symbol"], r["day"]): r for r in d["rows"]}
        self.assertEqual(rows["X", "a"]["buy_share"], 0.75)
        self.assertEqual(rows["Y", "a"]["buy_share"], 0.25)
        self.assertEqual(rows["Y", "a"]["abs_imbalance"], 0.5)
        # 1,-1,1,-1 alternates: three lag-1 products of -1 over a sum of squares of 4.
        self.assertAlmostEqual(rows["X", "b"]["lag1_autocorrelation"], -0.75)
        self.assertEqual(d["points"], 4)
        # Centred buy share: Y.a -0.25, X.b -0.125, X.a 0.125, Y.b 0.25; centred rate: Y.a -0.04,
        # X.b -0.03, X.a 0.03, Y.b 0.04. Same order, so the rank correlation is 1.
        self.assertAlmostEqual(d["spearman_vs_held_out_rate_within_symbol"]["buy_share"], 1.0)


class CliTests(unittest.TestCase):
    def test_end_to_end_on_tiny_tapes(self):
        ensure_replay()
        rng = np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            argv = ["transfer.py", "--lodo", "--out", str(tmp / "lodo.json")]
            signs = {}
            for i, day in enumerate(["2000-01-03", "2000-01-04", "2000-01-05"]):
                folder = tmp / day
                folder.mkdir()
                for sym, persist in (("AAA", 0.5 + 0.1 * i), ("BBB", 0.6)):
                    x = [1]
                    for _ in range(299):
                        x.append(x[-1] if rng.random() < persist else -x[-1])
                    signs.setdefault(sym, {})[day] = np.array(x)
                    lines = ["timestamp_ns,sign,shares,fills"] + [f"{t},{s},100,1" for t, s in enumerate(x)]
                    (folder / f"{sym}.trades.csv").write_text("\n".join(lines) + "\n")
                argv += ["--day", f"{day}={folder}"]
            argv += ["AAA", "BBB"]
            with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()) as out:
                transfer.main()
            self.assertIn("held-out flag rate", out.getvalue())
            r = json.loads((tmp / "lodo.json").read_text())
        self.assertEqual(r["days"], ["2000-01-03", "2000-01-04", "2000-01-05"])
        self.assertEqual(r["trades"]["AAA"]["2000-01-04"], 300)
        self.assertEqual(sorted(r["curve"]["per_symbol"]), ["1", "2"])
        self.assertEqual(r["curve"]["per_symbol"]["2"]["cases"], 3 * 1 * 2)
        self.assertEqual(r["diagnostics"]["points"], 6)
        # Recompute one held-out rate directly from the replay scores.
        scores = transfer.score_all(signs)
        post = {d: scores["AAA"][d][WARM:] for d in signs["AAA"]}
        thr = np.quantile(np.r_[post["2000-01-03"], post["2000-01-04"]], 0.95)
        held = r["per_symbol"]["AAA"]["2000-01-05"]
        self.assertAlmostEqual(held["threshold"], thr, places=12)
        self.assertAlmostEqual(held["flag_rate"], float(np.mean(post["2000-01-05"] >= thr)), places=12)

    def test_lodo_needs_two_days(self):
        argv = ["transfer.py", "--lodo", "--day", "2000-01-03=/nonexistent", "AAA"]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit):
            transfer.main()


if __name__ == "__main__":
    unittest.main()
