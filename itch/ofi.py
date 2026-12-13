"""Does order-flow imbalance at the best quotes predict the next mid-price change?

Order-flow imbalance (OFI) follows Cont, Kukanov and Stoikov (2014), "The price impact of order
book events". Between consecutive top-of-book states n-1 and n, with bid price and size (Pb, qb)
and ask price and size (Pa, qa),

    e_n = 1{Pb_n >= Pb_n-1} qb_n - 1{Pb_n <= Pb_n-1} qb_n-1
        - 1{Pa_n <= Pa_n-1} qa_n + 1{Pa_n >= Pa_n-1} qa_n-1

and OFI over an interval is the sum of e_n over the states that arrive in it. Positive OFI is net
buying pressure at the touch: bids added or raised, asks removed or lifted.

For each interval k this script computes the mid change in ticks, y_k, and x_k = OFI_k / D_k, where
D_k is the mean of (qb + qa) / 2 over the states in effect during the interval (the state at its
start and every state that arrives in it). Intervals are either fixed clock intervals from the
first state of the day (--seconds) or fixed counts of quote states after the cleaning described
below (--events); a trailing partial interval is dropped. The regressions,
each OLS with an intercept, pooled over the training days:

    contemporaneous   y_k   on x_k              (how much of the move OFI accounts for)
    next              y_k+1 on x_k              (does OFI forecast the next interval)
    baselines         y_k+1 = 0 ("zero"), the training days' mean ("train_mean"),
                      y_k+1 on y_k ("lagged_mid"); also y_k+1 on x_k and y_k ("ofi_plus_lagged_mid")

The intercept carries the training days' drift. Over a short or trending sample it can decide the
sign of most forecasts, so compare "ofi" with "train_mean", not only with "zero".

Evaluation is leave-one-day-out: for each held-out day the coefficients come from every other day.
Out-of-sample R^2 is 1 - SSE / sum(y^2), measured against a forecast of zero, so the zero forecast
scores 0 and a negative value is worse than predicting no change. Sign hit rate is the share of
intervals with a nonzero mid change and a nonzero forecast where the signs agree. "pooled" sums
squared errors and hits over all held-out days. Each day's own in-sample contemporaneous fit is
also reported, for comparison with the paper.

Quote states come from cmd/itchquotes. Before computing OFI, rows that share a nanosecond
timestamp are collapsed to the last one (a state that lasted no time is not observable), then
states with an empty side or with bid >= ask are dropped. Prices are in 1/10000 dollars; the tick
is --tick (default 100, one cent).

Reproduce. Build the extractor (go build -buildvcs=false -o itchquotes ./cmd/itchquotes), then for
each session, with D the file date and DIR an empty directory:

    set -o pipefail
    curl -sf "https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/$D.NASDAQ_ITCH50.gz" | gzip -dc |
      tee >(./itchquotes -symbol MSFT -quotes $DIR/MSFT.quotes.csv -summary $DIR/MSFT.quotes.json -) \\
          >(./itchquotes -symbol INTC -quotes $DIR/INTC.quotes.csv -summary $DIR/INTC.quotes.json -) \\
          >(./itchquotes -symbol SPY -quotes $DIR/SPY.quotes.csv -summary $DIR/SPY.quotes.json -) |
      ./itchquotes -symbol AAPL -quotes $DIR/AAPL.quotes.csv -summary $DIR/AAPL.quotes.json -

Then, from the repository root:

    OPENBLAS_NUM_THREADS=1 python itch/ofi.py --day 2019-07-30=quotes/07302019 \\
        --day 2019-08-30=quotes/08302019 --day 2019-10-30=quotes/10302019 \\
        --day 2019-12-30=quotes/12302019 AAPL MSFT INTC SPY

which writes results/itch_ofi.json. Each day directory needs SYMBOL.quotes.csv and
SYMBOL.quotes.json; a summary without the end-of-messages event, or with orders still open, is
refused unless --partial is given.

Boundaries: Nasdaq's displayed book only, not the consolidated NBBO; hidden and midpoint liquidity
are invisible; the regression is linear and pooled over the whole session, including the open.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TICK = 100
MODELS = {  # name: feature columns, from x (scaled OFI) and lag (previous mid change)
    "train_mean": (),  # intercept only: the training days' average move
    "ofi": ("x",),
    "lagged_mid": ("lag",),
    "ofi_plus_lagged_mid": ("x", "lag"),
}


def load_quotes(path):
    """Rows of timestamp_ns, bid, bid_size, ask, ask_size as int64."""
    q = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
    if q.shape[1] != 5:
        raise ValueError(f"{path}: want 5 columns, got {q.shape[1]}")
    if len(q) and np.any(np.diff(q[:, 0]) < 0):
        raise ValueError(f"{path}: timestamps go backwards")
    return q


def clean(q):
    """Keep the last state of each timestamp, then drop one-sided and locked or crossed states."""
    last = np.append(q[1:, 0] != q[:-1, 0], True) if len(q) else np.zeros(0, bool)
    c = q[last]
    one_sided = (c[:, 2] == 0) | (c[:, 4] == 0)
    crossed = ~one_sided & (c[:, 1] >= c[:, 3])
    counts = {"rows": int(len(q)), "same_timestamp_collapsed": int(len(q) - len(c)),
              "one_sided_dropped": int(one_sided.sum()), "locked_or_crossed_dropped": int(crossed.sum())}
    c = c[~(one_sided | crossed)]
    counts["states_used"] = int(len(c))
    return c, counts


def event_ofi(q):
    """e_n for each transition between consecutive states: length len(q) - 1."""
    pb, qb, pa, qa = (q[:, i] for i in (1, 2, 3, 4))
    return ((pb[1:] >= pb[:-1]) * qb[1:] - (pb[1:] <= pb[:-1]) * qb[:-1]
            - (pa[1:] <= pa[:-1]) * qa[1:] + (pa[1:] >= pa[:-1]) * qa[:-1])


def clock_bounds(ts, seconds):
    """Row index of the state in effect at each clock boundary from the first state on."""
    step = int(round(seconds * 1e9))
    k = (int(ts[-1]) - int(ts[0])) // step
    edges = int(ts[0]) + step * np.arange(k + 1, dtype=np.int64)
    return np.searchsorted(ts, edges, side="right") - 1


def event_bounds(n_states, n):
    """Row index at every n-th state: interval k covers the transitions into rows (b_k, b_k+1]."""
    return np.arange(0, n_states, n)


def intervals(q, bounds, tick=TICK):
    """Per interval between consecutive bounds: OFI, mean depth, x = OFI / depth, mid change in ticks."""
    E = np.concatenate([[0], np.cumsum(event_ofi(q))])
    depth = (q[:, 2] + q[:, 4]) / 2
    C = np.concatenate([[0.0], np.cumsum(depth)])
    mid2 = q[:, 1] + q[:, 3]  # twice the mid, exact in integers
    a, b = bounds[:-1], bounds[1:]
    ofi = (E[b] - E[a]).astype(float)
    d = (C[b + 1] - C[a]) / (b - a + 1)
    return {"ofi": ofi, "depth": d, "x": ofi / d, "dmid": (mid2[b] - mid2[a]) / (2 * tick),
            "updates": b - a}


def design(iv, horizon):
    """Targets and features for one day. horizon 0: same interval; 1: the next one."""
    x, y = iv["x"], iv["dmid"]
    if horizon == 0:
        return {"y": y, "x": x, "lag": np.full(len(y), np.nan)}
    # y_k+1 on x_k and y_k; the first interval has no predecessor, the last no successor.
    return {"y": y[1:], "x": x[:-1], "lag": y[:-1]}


def ols(cols, y):
    """Coefficients [intercept, *slopes] by least squares."""
    X = np.column_stack([np.ones(len(y))] + list(cols))
    return np.linalg.lstsq(X, y, rcond=None)[0]


def predict(coef, cols, n):
    return coef[0] + (np.column_stack(cols) @ coef[1:] if cols else np.zeros(n))


def score(y, yhat):
    """Raw sums so held-out days can be pooled."""
    nz = (y != 0) & (yhat != 0)
    return {"n": int(len(y)), "sse": float(np.sum((y - yhat) ** 2)), "sst0": float(np.sum(y ** 2)),
            "signed": int(nz.sum()), "hits": int(np.sum(np.sign(y[nz]) == np.sign(yhat[nz]))),
            "zero_moves": int(np.sum(y == 0))}


def finish(s):
    """Rates from raw sums."""
    return {"n": s["n"], "r2_vs_zero": 1 - s["sse"] / s["sst0"] if s["sst0"] > 0 else None,
            "hit_rate": s["hits"] / s["signed"] if s["signed"] else None, "signed": s["signed"],
            "zero_move_share": s["zero_moves"] / s["n"] if s["n"] else None}


def in_sample(iv):
    """One day's own contemporaneous fit: slope, intercept, centred R^2."""
    x, y = iv["x"], iv["dmid"]
    if len(y) < 3 or np.var(x) == 0 or np.var(y) == 0:
        return None
    a, b = ols([x], y)
    r = y - a - b * x
    return {"n": int(len(y)), "intercept": float(a), "beta": float(b),
            "r2": float(1 - np.sum(r ** 2) / np.sum((y - y.mean()) ** 2))}


def lodo(by_day, horizon):
    """Leave-one-day-out scores. by_day: {day: interval dict}. Returns {model: {per_day, pooled, coef}}."""
    days = list(by_day)
    data = {d: design(by_day[d], horizon) for d in days}
    models = {"ofi": MODELS["ofi"]} if horizon == 0 else MODELS
    out = {"zero": {"per_day": {}}} if horizon else {}
    for name in models:
        out[name] = {"per_day": {}, "coef": {}}
    pooled = {name: None for name in out}
    for held in days:
        train = [data[d] for d in days if d != held]
        test = data[held]
        y_tr = np.concatenate([t["y"] for t in train])
        for name in out:
            cols = models.get(name, ())
            if name == "zero":
                coef = np.zeros(1)
            else:
                coef = ols([np.concatenate([t[c] for t in train]) for c in cols], y_tr)
                out[name]["coef"][held] = [float(v) for v in coef]
            s = score(test["y"], predict(coef, [test[c] for c in cols], len(test["y"])))
            out[name]["per_day"][held] = finish(s)
            pooled[name] = s if pooled[name] is None else {k: pooled[name][k] + s[k] for k in s}
    for name in out:
        out[name]["pooled"] = finish(pooled[name])
    return out


def check_summary(path, partial):
    s = json.loads(Path(path).read_text())
    if not partial and (not s["EndOfMessages"] or s["OpenOrders"]):
        raise SystemExit(f"{path}: incomplete session (EndOfMessages={s['EndOfMessages']}, "
                         f"OpenOrders={s['OpenOrders']}); pass --partial to accept it")
    return {k: s[k] for k in ("EndOfMessages", "Truncated", "OpenOrders", "Orphans", "QuoteRows",
                              "OpenNs", "CloseNs") if k in s}


def study(quotes, seconds, events, tick=TICK):
    """quotes: {symbol: {day: raw quote array}}. Returns the result dict without metadata."""
    out = {}
    specs = [(f"clock_{s:g}s", lambda ts, n, s=s: clock_bounds(ts, s)) for s in seconds]
    specs += [(f"events_{n}", lambda ts, m, n=n: event_bounds(m, n)) for n in events]
    for sym, days in quotes.items():
        cleaned = {d: clean(q) for d, q in days.items()}
        res = {"states": {d: c[1] for d, c in cleaned.items()}, "intervals": {}}
        for name, bounds in specs:
            by_day = {}
            for d, (q, _) in cleaned.items():
                if len(q) < 3:
                    raise SystemExit(f"{sym} {d}: fewer than 3 usable quote states")
                by_day[d] = intervals(q, bounds(q[:, 0], len(q)), tick)
            res["intervals"][name] = {
                "per_day": {d: {"intervals": int(len(iv["dmid"])),
                                "mean_updates": float(np.mean(iv["updates"])),
                                "mean_depth": float(np.mean(iv["depth"])),
                                "dmid_std_ticks": float(np.std(iv["dmid"])),
                                "in_sample_contemporaneous": in_sample(iv)}
                            for d, iv in by_day.items()},
                "contemporaneous": lodo(by_day, 0),
                "next": lodo(by_day, 1),
            }
        out[sym] = res
    return out


def parse_day(text):
    day, sep, path = text.partition("=")
    if not sep or not day or not path:
        raise argparse.ArgumentTypeError(f"want DATE=DIR, got {text!r}")
    return day, Path(path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--day", type=parse_day, action="append", required=True, metavar="DATE=DIR")
    ap.add_argument("--seconds", type=float, nargs="+", default=[1, 10])
    ap.add_argument("--events", type=int, nargs="+", default=[10, 100])
    ap.add_argument("--tick", type=int, default=TICK, help="tick in 1/10000 dollars")
    ap.add_argument("--partial", action="store_true", help="accept summaries of incomplete sessions")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "itch_ofi.json")
    ap.add_argument("symbols", nargs="+")
    args = ap.parse_args(argv)
    days = dict(args.day)
    if len(days) < 2 or len(days) != len(args.day):
        raise SystemExit("need at least two distinct days for leave-one-day-out")
    if any(s <= 0 for s in args.seconds) or any(n < 1 for n in args.events):
        raise SystemExit("interval lengths must be positive")
    quotes, sessions = {}, {}
    for sym in args.symbols:
        quotes[sym], sessions[sym] = {}, {}
        for d, path in days.items():
            sessions[sym][d] = check_summary(path / f"{sym}.quotes.json", args.partial)
            quotes[sym][d] = load_quotes(path / f"{sym}.quotes.csv")
    result = {
        "description": "Cont-Kukanov-Stoikov OFI at Nasdaq's best displayed quotes; leave-one-day-out "
                       "OLS of mid change in ticks on OFI / mean depth. r2_vs_zero is out of sample "
                       "against a zero forecast.",
        "days": {d: str(p) for d, p in days.items()},
        "tick": args.tick, "seconds": args.seconds, "events": args.events, "partial": args.partial,
        "sessions": sessions,
        "symbols": study(quotes, args.seconds, args.events, args.tick),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")

    def fmt(v):
        return "  n/a " if v is None else f"{v:+.3f}"

    for sym, res in result["symbols"].items():
        for name, r in res["intervals"].items():
            c, n = r["contemporaneous"]["ofi"]["pooled"], r["next"]
            print(f"{sym:5} {name:11} contemporaneous R2 {fmt(c['r2_vs_zero'])} hit {fmt(c['hit_rate'])} | next R2 "
                  + " ".join(f"{m} {fmt(n[m]['pooled']['r2_vs_zero'])}" for m in ("train_mean", "ofi",
                                                                                 "lagged_mid"))
                  + f" | next hit ofi {fmt(n['ofi']['pooled']['hit_rate'])}"
                  f" mean {fmt(n['train_mean']['pooled']['hit_rate'])}"
                  f" lag {fmt(n['lagged_mid']['pooled']['hit_rate'])}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
