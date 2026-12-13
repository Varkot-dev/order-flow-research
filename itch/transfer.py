"""Does a threshold fitted on one real day hold on other days?

The frozen threshold was set on simulated background and flags far more than 5% of real trades.
Here the threshold is refitted at the 95th percentile of one real day's post-warm-up scores for a
symbol, then applied unchanged to the same symbol on every other day.

Write tapes with itchsigns -trades into one directory per day, build replay, then from the root:
    python itch/transfer.py --day 2019-07-30=DIR --day 2019-10-30=DIR ... AAPL MSFT INTC SPY
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from itch.study import WARMUP, autocorrelation, score  # noqa: E402


def transfer(scores_by_day, quantile=0.95):
    """Flag rate on each test day (columns) for a threshold fitted on each day (rows)."""
    days = list(scores_by_day)
    post = {d: s[WARMUP:] for d, s in scores_by_day.items()}
    fitted = {d: float(np.quantile(post[d], quantile)) for d in days}
    rates = {f: {t: float(np.mean(post[t] >= fitted[f])) for t in days} for f in days}
    return fitted, rates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", action="append", required=True, help="DATE=DIR")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "itch_transfer.json")
    ap.add_argument("symbols", nargs="+")
    args = ap.parse_args()
    days = dict(item.split("=", 1) for item in args.day)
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
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    for symbol, r in result["symbols"].items():
        off = [v for f, row in r["flag_rate"].items() for t, v in row.items() if f != t]
        print(f"{symbol}: frozen alert {min(r['frozen_alert_rate'].values()):.3f}-"
              f"{max(r['frozen_alert_rate'].values()):.3f}; refitted on another day "
              f"{min(off):.3f}-{max(off):.3f}")


if __name__ == "__main__":
    main()
