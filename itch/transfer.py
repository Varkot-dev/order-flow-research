"""Does a threshold fitted on real days hold on another day?

The frozen threshold was set on simulated background and flags far more than 5% of real trades.
Here the threshold is refitted at the 95th percentile of real post-warm-up scores and applied
unchanged to a day it was not fitted on.

Default mode (results/itch_transfer.json): fit on one day for a symbol, apply to every other day.

--lodo mode (results/itch_lodo.json): leave one day out. For each held-out day the threshold is the
95th percentile of the post-warm-up scores of all other days concatenated, (a) per symbol and (b)
pooled across symbols. Concatenation weights each day and symbol by its number of trades. It also
fits on every subset of 1..N-1 other days to show how the held-out error shrinks with more
calibration days, and lists each day's lag-1 autocorrelation and buy share beside its held-out rate
(descriptive only).

Write tapes with itchsigns -trades into one directory per day, build replay
(go build -buildvcs=false -o replay .), then from the root:
    python itch/transfer.py --day 2019-07-30=DIR --day 2019-10-30=DIR ... AAPL MSFT INTC SPY

results/itch_lodo.json was produced with:
    S=/tmp/claude-0/s/997924404839/scratchpad
    OPENBLAS_NUM_THREADS=1 python itch/transfer.py --lodo \
        --day 2019-07-30=$S/final_07302019 --day 2019-08-30=$S/final_08302019 \
        --day 2019-10-30=$S/final_10302019 --day 2019-12-30=$S/final_12302019 AAPL MSFT INTC SPY
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from itch.study import WARMUP, autocorrelation, score  # noqa: E402

NOMINAL = 0.05


def transfer(scores_by_day, quantile=0.95):
    """Flag rate on each test day (columns) for a threshold fitted on each day (rows)."""
    days = list(scores_by_day)
    post = {d: s[WARMUP:] for d, s in scores_by_day.items()}
    fitted = {d: float(np.quantile(post[d], quantile)) for d in days}
    rates = {f: {t: float(np.mean(post[t] >= fitted[f])) for t in days} for f in days}
    return fitted, rates


def pooled_threshold(post_scores, quantile=0.95):
    """Quantile of the concatenation of already warm-up-trimmed score arrays."""
    return float(np.quantile(np.concatenate(list(post_scores)), quantile))


def calibration_subsets(days, held_out):
    """Every non-empty subset of the days other than held_out, smallest first."""
    others = [d for d in days if d != held_out]
    return [c for k in range(1, len(others) + 1) for c in itertools.combinations(others, k)]


def lodo(scores, quantile=0.95):
    """Leave-one-day-out flag rates. scores: {symbol: {day: full score array}} with the same days.

    Returns {"per_symbol": {...}, "pooled": {...}, "curve": {...}}. per_symbol[sym][day] holds the
    threshold fitted on that symbol's other days and the held-out rate. pooled[day] holds the
    threshold fitted on every symbol's other days and the held-out rate per symbol and overall.
    curve[mode][k] summarises |held-out rate - 5%| over all held-out days, symbols and calibration
    subsets of size k; curve_by_symbol[mode][symbol][k] does the same for one symbol.
    """
    symbols = list(scores)
    days = list(scores[symbols[0]])
    if len(days) < 2 or any(list(scores[s]) != days for s in symbols):
        raise ValueError("need at least two days, the same for every symbol")
    post = {s: {d: scores[s][d][WARMUP:] for d in days} for s in symbols}
    nominal = 1 - quantile

    def rate(sym, day, threshold):
        return float(np.mean(post[sym][day] >= threshold))

    per_symbol = {s: {} for s in symbols}
    pooled = {}
    devs = {"per_symbol": {}, "pooled": {}}
    for held in days:
        for subset in calibration_subsets(days, held):
            k = len(subset)
            full = k == len(days) - 1
            pooled_thr = pooled_threshold((post[s][d] for s in symbols for d in subset), quantile)
            if full:
                rates = {s: rate(s, held, pooled_thr) for s in symbols}
                pooled[held] = {
                    "calibration_days": list(subset), "threshold": pooled_thr, "flag_rate": rates,
                    "flag_rate_all_symbols": float(np.mean(np.concatenate(
                        [post[s][held] for s in symbols]) >= pooled_thr)),
                }
            for s in symbols:
                thr = pooled_threshold((post[s][d] for d in subset), quantile)
                r = rate(s, held, thr)
                devs["per_symbol"].setdefault(k, []).append(abs(r - nominal))
                devs["pooled"].setdefault(k, []).append(abs(rate(s, held, pooled_thr) - nominal))
                if full:
                    per_symbol[s][held] = {"calibration_days": list(subset), "threshold": thr,
                                           "flag_rate": r}
    def summary(v):
        return {"cases": len(v), "mean_abs_dev": float(np.mean(v)),
                "median_abs_dev": float(np.median(v)), "max_abs_dev": float(np.max(v))}

    curve = {mode: {k: summary(v) for k, v in sorted(by_k.items())} for mode, by_k in devs.items()}
    # Each held-out day contributes len(symbols) cases per subset, symbols in order.
    curve_by_symbol = {mode: {s: {k: summary(v[i::len(symbols)]) for k, v in sorted(by_k.items())}
                              for i, s in enumerate(symbols)}
                       for mode, by_k in devs.items()}
    return {"per_symbol": per_symbol, "pooled": pooled, "curve": curve,
            "curve_by_symbol": curve_by_symbol}


def day_diagnostics(signs, per_symbol_lodo):
    """Per symbol and day: lag-1 autocorrelation, buy share, |mean sign| and the per-symbol held-out rate.

    Also the Spearman rank correlation, over every (symbol, day), between the held-out rate and
    each feature after subtracting the symbol's mean over days. Descriptive only: with a handful of
    days per symbol it is no test of anything.
    """
    rows = []
    for s, by_day in signs.items():
        for d, x in by_day.items():
            rows.append({"symbol": s, "day": d, "trades": int(len(x)),
                         "lag1_autocorrelation": autocorrelation(x.astype(float))[1],
                         "buy_share": float(np.mean(x > 0)),
                         "abs_imbalance": float(abs(np.mean(x))),
                         "held_out_flag_rate": per_symbol_lodo[s][d]["flag_rate"]})

    def centred(key):
        means = {s: np.mean([r[key] for r in rows if r["symbol"] == s]) for s in signs}
        return np.array([r[key] - means[r["symbol"]] for r in rows])

    def spearman(a, b):
        ra, rb = (np.argsort(np.argsort(v)).astype(float) for v in (a, b))
        return float(np.corrcoef(ra, rb)[0, 1])

    target = centred("held_out_flag_rate")
    keys = ("lag1_autocorrelation", "buy_share", "abs_imbalance")
    corr = {key: spearman(centred(key), target) for key in keys}
    return {"rows": rows, "spearman_vs_held_out_rate_within_symbol": corr, "points": len(rows)}


def load_signs(days, symbols):
    return {s: {d: np.loadtxt(Path(p) / f"{s}.trades.csv", delimiter=",", skiprows=1,
                              dtype=np.int64, ndmin=2)[:, 1] for d, p in days.items()}
            for s in symbols}


def score_all(signs):
    keys = [(s, d) for s, by_day in signs.items() for d in by_day]
    out = score([signs[s][d] for s, d in keys])
    scores = {s: {} for s in signs}
    for (s, d), x in zip(keys, out):
        scores[s][d] = x
    return scores


def run_lodo(days, symbols, out, quantile=0.95):
    signs = load_signs(days, symbols)
    scores = score_all(signs)
    res = lodo(scores, quantile)
    result = {"quantile": quantile, "warmup": WARMUP, "days": list(days), "symbols": symbols,
              "trades": {s: {d: int(len(x)) for d, x in by_day.items()} for s, by_day in signs.items()},
              **res, "diagnostics": day_diagnostics(signs, res["per_symbol"])}
    out.write_text(json.dumps(result, indent=1) + "\n")
    nominal = 1 - quantile
    print("held-out flag rate (per-symbol threshold / pooled-across-symbols threshold)")
    print("symbol " + " ".join(f"{d:>15}" for d in days))
    for s in symbols:
        print(f"{s:6} " + " ".join(f"{res['per_symbol'][s][d]['flag_rate']:6.3f} / "
                                   f"{res['pooled'][d]['flag_rate'][s]:6.3f}" for d in days))
    for mode, by_k in res["curve"].items():
        print(f"{mode}: mean |rate - {nominal:.2f}| by calibration days " + ", ".join(
            f"{k}: {v['mean_abs_dev']:.4f} (n={v['cases']})" for k, v in by_k.items()))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", action="append", required=True, help="DATE=DIR")
    ap.add_argument("--lodo", action="store_true", help="leave one day out (default out itch_lodo.json)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("symbols", nargs="+")
    args = ap.parse_args()
    days = dict(item.split("=", 1) for item in args.day)
    if args.lodo:
        if len(days) < 2:
            ap.error("--lodo needs at least two --day")
        run_lodo(days, args.symbols, args.out or ROOT / "results" / "itch_lodo.json")
        return
    out = args.out or ROOT / "results" / "itch_transfer.json"
    frozen = json.loads((ROOT / "results" / "model.json").read_text())["Threshold"]
    result = {"frozen_threshold": frozen, "quantile": 0.95, "warmup": WARMUP, "symbols": {}}
    for symbol in args.symbols:
        signs = {d: np.loadtxt(Path(p) / f"{symbol}.trades.csv", delimiter=",", skiprows=1,
                               dtype=np.int64, ndmin=2)[:, 1] for d, p in days.items()}
        scores = dict(zip(signs, score(list(signs.values()))))
        fitted, rates = transfer(scores)
        result["symbols"][symbol] = {
            "trades": {d: len(s) for d, s in signs.items()},
            "lag1_autocorrelation": {d: autocorrelation(s.astype(float))[1] for d, s in signs.items()},
            "frozen_alert_rate": {d: float(np.mean(s[WARMUP:] >= frozen)) for d, s in scores.items()},
            "fitted_threshold": fitted,
            "flag_rate": rates,
        }
    out.write_text(json.dumps(result, indent=1) + "\n")
    for symbol, r in result["symbols"].items():
        off = [v for f, row in r["flag_rate"].items() for t, v in row.items() if f != t]
        print(f"{symbol}: frozen alert {min(r['frozen_alert_rate'].values()):.3f}-"
              f"{max(r['frozen_alert_rate'].values()):.3f}; refitted on another day "
              f"{min(off):.3f}-{max(off):.3f}")


if __name__ == "__main__":
    main()
