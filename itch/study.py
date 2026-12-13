"""Score real Nasdaq trade tapes with the frozen detector and compare them with its simulated background.

Run itchsigns with -trades and -summary for each symbol first, then from the repository root:
    python itch/study.py --tapes DIR --date 2019-12-30 AAPL MSFT INTC SPY
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from detector import experiment as lab  # noqa: E402

LAGS = (1, 2, 8, 24, 64)
WARMUP = 64


def score(signs):
    """Post-trade probabilities from the Go replay binary, one independent path per tape."""
    requests = "\n".join(json.dumps(dict(Policy="score", Signs=[int(s) for s in row])) for row in signs)
    out = subprocess.run([ROOT / "replay", ROOT / "results" / "model.json"], input=requests,
                         text=True, check=True, stdout=subprocess.PIPE).stdout
    return [np.array(json.loads(line)["Scores"]) for line in out.splitlines()]


def autocorrelation(signs):
    x = signs - signs.mean()
    return {lag: float(x[lag:] @ x[:-lag] / (x @ x)) for lag in LAGS}


def alert_rate(scores, threshold):
    return float(np.mean(np.concatenate([s[WARMUP:] for s in scores]) >= threshold))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tapes", type=Path, required=True)
    ap.add_argument("--date", required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "itch_tapes.json")
    ap.add_argument("symbols", nargs="+")
    args = ap.parse_args()
    threshold = json.loads((ROOT / "results" / "model.json").read_text())["Threshold"]
    rng = np.random.default_rng(7)

    # Fresh background days, independent of the calibration draws in research.py.
    days = [lab.simulate(seed, "uniform").background for seed in np.random.SeedSequence(2019).spawn(12)]
    sim = np.concatenate(days).astype(float)
    result = {"date": args.date, "threshold": threshold, "warmup": WARMUP,
              "simulated_background": {"trades": len(sim), "alert_rate": alert_rate(score(days), threshold),
                                       "autocorrelation": autocorrelation(sim)},
              "symbols": {}}
    for symbol in args.symbols:
        summary = json.loads((args.tapes / f"{symbol}.summary.json").read_text())
        # A complete session ends with Nasdaq's end-of-messages event and an empty book.
        if not summary["EndOfMessages"] or summary["OpenOrders"]:
            raise SystemExit(f"{symbol}: incomplete session (EndOfMessages={summary['EndOfMessages']}, "
                             f"OpenOrders={summary['OpenOrders']})")
        tape = np.loadtxt(args.tapes / f"{symbol}.trades.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
        signs = tape[:, 1]
        # A shuffle keeps the day's buy share and removes ordering.
        real, shuffled = score([signs, rng.permutation(signs)])
        hidden, shown = summary["HiddenShares"], summary["DisplayedShares"]
        result["symbols"][symbol] = {
            "trades": len(signs),
            "executions": summary["PrintableInHours"],
            "multi_fill_trades": summary["MultiFillTrades"] / len(signs),
            "buy_share": summary["BuyShare"],
            "hidden_share_of_volume": hidden / (hidden + shown),
            "executions_at_queue_head": summary["AtHeadShare"],
            "e_fills_at_queue_head": summary["AtHeadShareE"],
            "c_fills_at_queue_head": summary["AtHeadShareC"],
            "open_orders_at_end": summary["OpenOrders"],
            "orphans": summary["Orphans"],
            "crossed_updates": summary["Crossed"],
            "autocorrelation": autocorrelation(signs.astype(float)),
            "alert_rate": alert_rate([real], threshold),
            "alert_rate_shuffled": alert_rate([shuffled], threshold),
        }
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    s = result["simulated_background"]
    print(f"simulated background: alert {s['alert_rate']:.3f}, lag-1 autocorrelation {s['autocorrelation'][1]:.3f}")
    for symbol, r in result["symbols"].items():
        print(f"{symbol}: {r['trades']} trades, at head {r['executions_at_queue_head']:.3f}, "
              f"lag-1 {r['autocorrelation'][1]:.3f}, alert {r['alert_rate']:.3f}, shuffled {r['alert_rate_shuffled']:.3f}")


if __name__ == "__main__":
    main()
