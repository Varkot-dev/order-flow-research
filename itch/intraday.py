"""When during the trading day are real Nasdaq trade signs most persistent, and when does the frozen detector alert?

Each full regular-hours tape is scored once with the frozen model (results/model.json), exactly as
study.py does, and the first WARMUP trades of the day are ignored. Trades are then grouped into 13
thirty-minute clock bins from 9:30 to 16:00 Eastern. Per bin: trades, trades per minute, alert rate,
lag-1 and lag-8 sign autocorrelation within the bin, mean fills per trade and buy share.

Placebo: the signs are permuted within each bin (seeded from the date and symbol), the whole
shuffled tape is rescored, and the bin's alert rate is averaged over the replicates. A within-bin
shuffle keeps each bin's buy share, so alerts that survive it come from that bin's imbalance;
alerts that disappear came from the order of trades inside the bin. The detector's 64-trade window
can reach back into the previous bin, which is shuffled too.

Excess over simulation is alerts minus the simulated background rate (12 fresh days, the same
seeds as study.py) times the bin's scored trades. Simulation has no clock, so the same rate applies
to every bin. The trades-per-minute versus alert-rate relationship is a Spearman rank correlation,
descriptive only. Nothing here identifies who traded.

Write tapes with itchsigns -trades and -summary into one directory per day, build replay
(go build -buildvcs=false -o replay .), then from the repository root:
    OPENBLAS_NUM_THREADS=1 python itch/intraday.py \\
      --day 2019-07-30=tapes/07302019 --day 2019-08-30=tapes/08302019 \\
      --day 2019-10-30=tapes/10302019 --day 2019-12-30=tapes/12302019 AAPL MSFT INTC SPY
writes results/itch_intraday.json (8 within-bin shuffles per tape, seeded from SEED, date and symbol).
"""
import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from detector import experiment as lab  # noqa: E402
from itch.study import WARMUP, autocorrelation, score  # noqa: E402

OPEN_NS = (9 * 3600 + 30 * 60) * 10**9   # 9:30 Eastern, nanoseconds since midnight
CLOSE_NS = 16 * 3600 * 10**9             # 16:00
BIN_NS = 30 * 60 * 10**9
BINS = (CLOSE_NS - OPEN_NS) // BIN_NS     # 13
BIN_MINUTES = BIN_NS / 60e9
SEED = 2024
SHUFFLES = 8
MIDDAY = tuple(range(1, BINS - 1))


def bin_labels():
    out = []
    for b in range(BINS):
        minutes = (OPEN_NS + b * BIN_NS) // (60 * 10**9)
        out.append(f"{minutes // 60:02d}:{minutes % 60:02d}")
    return out


def clock_bin(timestamps):
    """Index of the 30-minute bin for each timestamp; regular hours are [9:30, 16:00)."""
    t = np.asarray(timestamps, dtype=np.int64)
    if t.size and (t.min() < OPEN_NS or t.max() >= CLOSE_NS):
        raise ValueError("timestamp outside regular hours [9:30, 16:00)")
    return ((t - OPEN_NS) // BIN_NS).astype(np.int64)


def shuffle_within_bins(signs, bins, rng):
    """Permute signs only among trades of the same bin; returns a new array."""
    signs = np.asarray(signs)
    out = signs.copy()
    for b in np.unique(bins):
        idx = np.flatnonzero(bins == b)
        out[idx] = signs[idx[rng.permutation(len(idx))]]
    return out


def tape_seed(date, symbol):
    return np.random.SeedSequence([SEED, zlib.crc32(f"{date}/{symbol}".encode())])


def lag_correlation(signs, lag):
    """study.autocorrelation at one lag, None when the bin is too short or has one sign only."""
    x = np.asarray(signs, dtype=float)
    if len(x) <= lag + 1 or np.all(x == x[0]):
        return None
    return autocorrelation(x)[lag]


def bin_stats(tape, real, shuffled, threshold, sim_rate):
    """Per-bin statistics for one tape.

    tape: int array with columns timestamp_ns, sign, shares, fills.
    real: scores for the tape; shuffled: list of scores for within-bin shuffled replicates.
    """
    bins = clock_bin(tape[:, 0])
    signs, fills = tape[:, 1], tape[:, 3]
    scored = np.arange(len(signs)) >= WARMUP
    alert = real >= threshold
    alert_shuf = np.mean([s >= threshold for s in shuffled], axis=0) if shuffled else np.full(len(signs), np.nan)
    rows = []
    for b, label in enumerate(bin_labels()):
        m = bins == b
        ms = m & scored
        n, k = int(m.sum()), int(ms.sum())
        alerts = int(alert[ms].sum())
        alerts_shuf = float(alert_shuf[ms].sum())
        rows.append({
            "start": label,
            "trades": n,
            "trades_per_minute": n / BIN_MINUTES,
            "scored_trades": k,
            "alerts": alerts,
            "alert_rate": alerts / k if k else None,
            "alerts_shuffled": alerts_shuf,
            "alert_rate_shuffled": alerts_shuf / k if k else None,
            "ordering_alert_rate": (alerts - alerts_shuf) / k if k else None,
            "excess_alerts_over_simulation": alerts - sim_rate * k,
            "ordering_alerts": alerts - alerts_shuf,
            "lag1_autocorrelation": lag_correlation(signs[m], 1),
            "lag8_autocorrelation": lag_correlation(signs[m], 8),
            "mean_fills": float(fills[m].mean()) if n else None,
            "buy_share": float((signs[m] > 0).mean()) if n else None,
        })
    return rows


def _ranks(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(1, len(x) + 1)
    _, inv = np.unique(x, return_inverse=True)
    return (np.bincount(inv, r) / np.bincount(inv))[inv]  # ties share their average rank


def spearman(x, y):
    """Rank correlation over pairs where both values exist; None if fewer than 3 or no variation."""
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    if len(pairs) < 3:
        return None
    rx, ry = _ranks([p[0] for p in pairs]), _ranks([p[1] for p in pairs])
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def _mean(values):
    v = [x for x in values if x is not None]
    return float(np.mean(v)) if v else None


def _pooled(rows, bins, num, den):
    d = sum(rows[b][den] for b in bins)
    return sum(rows[b][num] for b in bins) / d if d else None


def intensity_relationship(days, symbols, field, bins=tuple(range(BINS))):
    """Spearman of trades per minute against `field` across bins: pooled, per symbol, per symbol-day."""
    def pts(syms, ds):
        rows = [days[d][s]["bins"][b] for s in syms for d in ds for b in bins]
        return [r["trades_per_minute"] for r in rows], [r[field] for r in rows]

    per_day = {s: {d: spearman(*pts([s], [d])) for d in days} for s in symbols}
    within = [v for s in symbols for v in per_day[s].values() if v is not None]
    return {
        "pooled": spearman(*pts(symbols, list(days))),
        "per_symbol": {s: spearman(*pts([s], list(days))) for s in symbols},
        "per_symbol_day": per_day,
        "per_symbol_day_mean": _mean(within),
        "per_symbol_day_positive": sum(v > 0 for v in within),
        "per_symbol_day_count": len(within),
    }


def summarize(days, symbols, sim_rate):
    labels = bin_labels()
    table = {}
    open_close = {}
    concentration = {}
    for s in symbols:
        rows = [days[d][s]["bins"] for d in days]
        table[s] = {}
        for b in range(BINS):
            cell = {f: _mean([r[b][f] for r in rows]) for f in
                    ("alert_rate", "alert_rate_shuffled", "lag1_autocorrelation",
                     "trades_per_minute", "buy_share", "mean_fills")}
            day_rates = [r[b]["alert_rate"] for r in rows if r[b]["alert_rate"] is not None]
            cell["alert_rate_day_range"] = [min(day_rates), max(day_rates)] if day_rates else None
            table[s][labels[b]] = cell

        # Pooled over days: share of scored trades, of excess alerts over simulation and of ordering alerts.
        def shares(bins, rows=rows):
            out = {}
            for name, f in (("trade_share", "scored_trades"), ("excess_share", "excess_alerts_over_simulation"),
                            ("ordering_share", "ordering_alerts")):
                total = sum(r[b][f] for r in rows for b in range(BINS))
                out[name] = sum(r[b][f] for r in rows for b in bins) / total if total else None
            return out

        concentration[s] = {labels[b]: shares((b,)) for b in range(BINS)}
        open_close[s] = {}
        for name, bins in (("open", (0,)), ("midday", MIDDAY), ("close", (BINS - 1,))):
            open_close[s][name] = {
                "alert_rate": _mean([_pooled(r, bins, "alerts", "scored_trades") for r in rows]),
                "alert_rate_shuffled": _mean([_pooled(r, bins, "alerts_shuffled", "scored_trades") for r in rows]),
                "lag1_autocorrelation": _mean([_mean([r[b]["lag1_autocorrelation"] for b in bins]) for r in rows]),
                "trades_per_minute": _mean([_mean([r[b]["trades_per_minute"] for b in bins]) for r in rows]),
                **shares(bins),
            }
        open_close[s]["top_alert_bin_by_day"] = {d: _top_bin(days[d][s]["bins"], "alert_rate") for d in days}
        open_close[s]["top_lag1_bin_by_day"] = {d: _top_bin(days[d][s]["bins"], "lag1_autocorrelation") for d in days}
    return {
        "note": ("table: mean over days of per-bin values; open_close: alert rates pooled over the bins of each "
                 "period within a day, then averaged over days; shares (open_close and concentration) pooled over "
                 "days and taken of the symbol's whole-day total; excess "
                 "over simulation = alerts - simulated rate x scored trades, ordering = alerts - within-bin "
                 "shuffled alerts (mean over replicates)"),
        "simulated_alert_rate": sim_rate,
        "table": table,
        "open_close": open_close,
        "concentration": concentration,
        "intensity": {f: {"all_bins": intensity_relationship(days, symbols, f),
                          "midday_bins": intensity_relationship(days, symbols, f, MIDDAY)}
                      for f in ("alert_rate", "ordering_alert_rate", "lag1_autocorrelation")},
    }


def _top_bin(rows, field):
    values = [(r[field], r["start"]) for r in rows if r[field] is not None]
    return max(values)[1] if values else None


def load_tape(directory, symbol):
    summary_path = Path(directory) / f"{symbol}.summary.json"
    summary = json.loads(summary_path.read_text())
    if not summary["EndOfMessages"] or summary["OpenOrders"]:
        raise SystemExit(f"{summary_path}: incomplete session (EndOfMessages={summary['EndOfMessages']}, "
                         f"OpenOrders={summary['OpenOrders']})")
    return np.loadtxt(Path(directory) / f"{symbol}.trades.csv", delimiter=",", skiprows=1,
                      dtype=np.int64, ndmin=2)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", action="append", required=True, help="DATE=DIR, repeatable")
    ap.add_argument("--shuffles", type=int, default=SHUFFLES)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "itch_intraday.json")
    ap.add_argument("symbols", nargs="+")
    args = ap.parse_args(argv)
    days_in = dict(item.split("=", 1) for item in args.day)
    threshold = json.loads((ROOT / "results" / "model.json").read_text())["Threshold"]

    # Same 12 fresh background days as study.py.
    sim_days = [lab.simulate(seed, "uniform").background for seed in np.random.SeedSequence(2019).spawn(12)]
    sim_rate = float(np.mean(np.concatenate([s[WARMUP:] for s in score(sim_days)]) >= threshold))
    sim_lag1 = autocorrelation(np.concatenate(sim_days).astype(float))[1]

    days = {}
    for date, directory in days_in.items():
        days[date] = {}
        for symbol in args.symbols:
            tape = load_tape(directory, symbol)
            bins = clock_bin(tape[:, 0])
            rng = np.random.default_rng(tape_seed(date, symbol))
            shuffled = [shuffle_within_bins(tape[:, 1], bins, rng) for _ in range(args.shuffles)]
            scores = score([tape[:, 1], *shuffled])
            rows = bin_stats(tape, scores[0], scores[1:], threshold, sim_rate)
            k = len(tape) - min(len(tape), WARMUP)
            days[date][symbol] = {
                "trades": len(tape),
                "alert_rate": float(np.mean(scores[0][WARMUP:] >= threshold)) if k else None,
                "alert_rate_shuffled_within_bins": float(np.mean([np.mean(s[WARMUP:] >= threshold)
                                                                  for s in scores[1:]])) if k and shuffled else None,
                "bins": rows,
            }

    result = {"threshold": threshold, "warmup": WARMUP, "bin_minutes": BIN_MINUTES, "bins": bin_labels(),
              "shuffles": args.shuffles, "seed": SEED,
              "simulated_background": {"trades": int(sum(map(len, sim_days))), "alert_rate": sim_rate,
                                       "lag1_autocorrelation": sim_lag1},
              "summary": summarize(days, args.symbols, sim_rate), "days": days}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")

    table = result["summary"]["table"]
    print(f"simulated background alert {sim_rate:.3f}; alert rate by bin, mean over {len(days)} day(s)")
    print("bin    " + " ".join(f"{s:>6}" for s in args.symbols))
    for label in bin_labels():
        cells = [table[s][label]["alert_rate"] for s in args.symbols]
        print(f"{label}  " + " ".join("     -" if c is None else f"{c:6.3f}" for c in cells))
    ia = result["summary"]["intensity"]["alert_rate"]["all_bins"]
    print(f"Spearman(trades/min, alert rate): pooled {ia['pooled']}, "
          f"per symbol-day mean {ia['per_symbol_day_mean']}")


if __name__ == "__main__":
    main()
