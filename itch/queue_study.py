"""How likely is a displayed Nasdaq limit order to fill, given its place in the queue?

Input: one CSV row per displayed order that joined the book in regular hours, written by
cmd/itchqueue from the rebuilt FIFO book (see its doc comment for the columns). An order
"fills" if any of its shares executed before it was cancelled or replaced (outcome filled or
partly_cancelled); "fills fully" if every remaining share executed. Orders still resting at
the close (outcome open) are censored: they are counted and left out of every rate.

Per symbol and day: fill rates with 95% Wilson intervals by join price relative to the
own-side best (improve / best / behind1 / deeper / empty) and by displayed shares queued
ahead at join, for all joins and for joins at the best or one tick behind.

Per symbol, leave one day out: a logistic model of "fills" on log(1 + shares ahead) and
log(own shares), fitted on the other days pooled, scored on the held-out day (ROC AUC,
Brier score, log loss, calibration intercept and slope, ten-bin reliability table), against
a baseline on log(1 + shares ahead) alone. Needs at least two days. By default the model sees
only orders that joined at the best price, where shares ahead is the queue the order must wait
behind; pooled over every join, zero shares ahead mixes orders that set a new best with orders
that open an empty level deep in the book (--model-classes all to pool anyway).

Reproduce, from the repository root, with D the file date and DIR an empty directory per day:
    go build -buildvcs=false -o itchqueue ./cmd/itchqueue
    set -o pipefail
    curl -sf "https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/$D.NASDAQ_ITCH50.gz" | gzip -dc |
      tee >(./itchqueue -symbol MSFT -out $DIR/MSFT.queue.csv -summary $DIR/MSFT.queue.json -) \\
          >(./itchqueue -symbol INTC -out $DIR/INTC.queue.csv -summary $DIR/INTC.queue.json -) \\
          >(./itchqueue -symbol SPY -out $DIR/SPY.queue.csv -summary $DIR/SPY.queue.json -) |
      ./itchqueue -symbol AAPL -out $DIR/AAPL.queue.csv -summary $DIR/AAPL.queue.json -
    OPENBLAS_NUM_THREADS=1 python itch/queue_study.py --day 2019-07-30=DIR1 --day 2019-08-30=DIR2 \\
        --day 2019-10-30=DIR3 --day 2019-12-30=DIR4 AAPL MSFT INTC SPY

Output: results/itch_queue.json (--out to change). A summary without Nasdaq's end-of-messages
event is refused unless --partial is given, which marks the output as a probe.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

CLASSES = ["improve", "best", "behind1", "deeper", "empty"]
# Displayed shares queued ahead at join: [lo, hi) bucket edges.
AHEAD_EDGES = [0, 1, 101, 501, 2001, 10001, math.inf]
AHEAD_LABELS = ["0", "1-100", "101-500", "501-2000", "2001-10000", ">10000"]
FILLED = {"filled", "partly_cancelled"}
OUTCOMES = {"filled", "partly_cancelled", "cancelled", "open"}
CAVEATS = [
    "Nasdaq displayed book only: hidden and reserve liquidity and other venues are invisible, so "
    "queue ahead understates the true queue and fills elsewhere are not seen.",
    "Orders joining between the start of regular hours and the opening cross, or resting into "
    "the closing cross, are filled by auctions rather than by queue priority.",
    "An order still resting at the close is censored (outcome open) and excluded from rates; "
    "orders that tend to live long are under-represented among the rest.",
    "A replace ('U') ends the old order's life (end_msg U) and starts a new one at the back of "
    "the queue, so one trading intention can produce several rows.",
    "Fill probability conditions on the order's own cancel decision: traders cancel when the "
    "queue looks bad, so these are not fill probabilities for an order left resting.",
]


def wilson(k, n, z=1.959963984540054):
    """95% Wilson score interval for k successes in n trials; (nan, nan) when n == 0."""
    if n == 0:
        return math.nan, math.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def _num(col, dtype=float):
    """Column of strings to numbers; empty fields become nan."""
    if dtype is float:
        return np.array([float(x) if x else math.nan for x in col], dtype=float)
    return np.array(col, dtype=dtype)


def load_csv(path):
    """Columns of an itchqueue CSV as numpy arrays."""
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        cols = list(zip(*r)) or [()] * len(header)
    raw = dict(zip(header, cols))
    need = {"join_ns", "join_class", "ahead_shares", "ahead_orders", "shares", "outcome",
            "first_fill_ns", "life_ns"}
    if missing := need - set(raw):
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    d = {
        "join_ns": _num(raw["join_ns"], np.int64),
        "join_class": np.array(raw["join_class"], dtype=object),
        "ahead_shares": _num(raw["ahead_shares"], np.int64),
        "ahead_orders": _num(raw["ahead_orders"], np.int64),
        "shares": _num(raw["shares"], np.int64),
        "outcome": np.array(raw["outcome"], dtype=object),
        "first_fill_ns": _num(raw["first_fill_ns"]),
        "life_ns": _num(raw["life_ns"], np.int64),
    }
    if bad := set(d["outcome"]) - OUTCOMES:
        raise ValueError(f"{path}: unknown outcomes {sorted(bad)}")
    if bad := set(d["join_class"]) - set(CLASSES):
        raise ValueError(f"{path}: unknown join classes {sorted(bad)}")
    return d


def load(directory, symbol, partial=False):
    """Summary and CSV columns for one symbol and day. Refuses a cut-off file unless partial."""
    directory = Path(directory)
    summary = json.loads((directory / f"{symbol}.queue.json").read_text())
    if summary.get("Symbol") != symbol:
        raise ValueError(f"{directory}: summary is for {summary.get('Symbol')}, not {symbol}")
    if not summary.get("EndOfMessages") and not partial:
        raise ValueError(f"{directory}/{symbol}: no end-of-messages event; pass --partial for a probe")
    data = load_csv(directory / f"{symbol}.queue.csv")
    if len(data["outcome"]) != summary["Joins"]:
        raise ValueError(f"{directory}/{symbol}: {len(data['outcome'])} rows, summary says {summary['Joins']}")
    return summary, data


def ahead_bucket(ahead):
    return np.searchsorted(np.array(AHEAD_EDGES[1:-1]), ahead, side="right")


def rate_row(outcome, first_fill_ns):
    """Fill counts, rates and intervals over rows that are not censored."""
    n = len(outcome)
    k_any = int(sum(o in FILLED for o in outcome))
    k_full = int(sum(o == "filled" for o in outcome))
    lo, hi = wilson(k_any, n)
    flo, fhi = wilson(k_full, n)
    waits = first_fill_ns[~np.isnan(first_fill_ns)]
    return {
        "n": n, "fills": k_any, "fill_rate": k_any / n if n else math.nan, "ci95": [lo, hi],
        "full_fills": k_full, "full_fill_rate": k_full / n if n else math.nan, "full_ci95": [flo, fhi],
        "median_wait_to_first_fill_s": float(np.median(waits)) / 1e9 if len(waits) else math.nan,
    }


def day_tables(data):
    """Fill-rate tables for one symbol and day."""
    done = data["outcome"] != "open"
    out, cls, ahead = data["outcome"][done], data["join_class"][done], data["ahead_shares"][done]
    wait = data["first_fill_ns"][done]
    bucket = ahead_bucket(ahead)

    def by_ahead(mask):
        return [dict(bucket=lab, **rate_row(out[mask & (bucket == i)], wait[mask & (bucket == i)]))
                for i, lab in enumerate(AHEAD_LABELS)]

    every = np.ones(len(out), bool)
    return {
        "orders": int(len(done)),
        "censored_open": int((~done).sum()),
        "outcomes": {o: int((data["outcome"] == o).sum()) for o in sorted(OUTCOMES)},
        "overall": rate_row(out, wait),
        "by_join_class": [dict(join_class=c, **rate_row(out[cls == c], wait[cls == c])) for c in CLASSES],
        "by_ahead_shares": {
            "all": by_ahead(every),
            "best": by_ahead(cls == "best"),
            "behind1": by_ahead(cls == "behind1"),
        },
    }


# --- logistic model -----------------------------------------------------------------------

def features(data, full=True):
    x = [np.log1p(data["ahead_shares"].astype(float))]
    if full:
        x.append(np.log(data["shares"].astype(float)))
    return np.column_stack([np.ones(len(x[0]))] + x)


def labels(data):
    return np.array([o in FILLED for o in data["outcome"]], dtype=float)


def fit_logistic(x, y, iters=50, tol=1e-10, ridge=1e-8):
    """Maximum-likelihood logistic regression by Newton's method; x includes the intercept."""
    w = np.zeros(x.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(x @ w)))
        g = x.T @ (y - p)
        h = (x * (p * (1 - p))[:, None]).T @ x + ridge * np.eye(x.shape[1])
        step = np.linalg.solve(h, g)
        w += step
        if np.max(np.abs(step)) < tol:
            break
    return w


def predict(w, x):
    return 1 / (1 + np.exp(-(x @ w)))


def auc(y, s):
    """ROC AUC with ties counted half (Mann-Whitney)."""
    y = np.asarray(y, bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return math.nan
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    start = np.cumsum(counts) - counts
    ranks = (start + (counts + 1) / 2)[inv]
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def calibration(y, p, bins=10):
    """Scores of predicted probabilities p for outcomes y."""
    eps = 1e-12
    pc = np.clip(p, eps, 1 - eps)
    logit = np.log(pc / (1 - pc))
    intercept, slope = fit_logistic(np.column_stack([np.ones(len(p)), logit]), y)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    which = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, max(len(edges) - 2, 0))
    table = [{"n": int(m.sum()), "mean_predicted": float(p[m].mean()), "observed": float(y[m].mean())}
             for b in range(max(len(edges) - 1, 1)) if (m := which == b).any()]
    return {
        "auc": auc(y, p),
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))),
        "mean_predicted": float(p.mean()), "observed_rate": float(y.mean()),
        "calibration_intercept": float(intercept), "calibration_slope": float(slope),
        "reliability": table,
    }


def leave_one_day_out(days, classes=("best",)):
    """days: {date: data} for one symbol, censored rows dropped. One entry per held-out day.
    Only rows whose join_class is in classes are used."""
    if len(days) < 2:
        return {"skipped": "needs at least two days"}
    days = {k: {c: v[np.isin(d["join_class"], list(classes))] for c, v in d.items()} for k, d in days.items()}
    out = {}
    for held in days:
        train = [d for k, d in days.items() if k != held]
        test = days[held]
        y_tr = np.concatenate([labels(d) for d in train])
        y_te = labels(test)
        entry = {"train_days": [k for k in days if k != held], "train_n": int(len(y_tr)), "test_n": int(len(y_te))}
        for name, full in (("model", True), ("baseline", False)):
            w = fit_logistic(np.vstack([features(d, full) for d in train]), y_tr)
            coef = ["intercept", "log1p_ahead_shares"] + (["log_shares"] if full else [])
            entry[name] = {"coefficients": dict(zip(coef, map(float, w))),
                           **calibration(y_te, predict(w, features(test, full)))}
        entry["auc_gain"] = entry["model"]["auc"] - entry["baseline"]["auc"]
        out[held] = entry
    return out


def uncensored(data):
    keep = data["outcome"] != "open"
    return {k: v[keep] for k, v in data.items()}


def study(days, symbols, partial=False, model_classes=("best",)):
    """days: {date: directory}. Returns the JSON-ready result."""
    result = {
        "question": "Probability that a displayed Nasdaq limit order joining in regular hours fills "
                    "(any shares) before it is cancelled or replaced, by queue position at join.",
        "label": "fills = outcome filled or partly_cancelled; open (still resting at the close) is "
                 "censored and excluded",
        "probe": bool(partial),
        "ahead_share_buckets": AHEAD_LABELS,
        "model_join_classes": list(model_classes),
        "caveats": CAVEATS,
        "days": {k: str(v) for k, v in days.items()},
        "symbols": {},
    }
    for sym in symbols:
        per_day, model_days = {}, {}
        for date, directory in days.items():
            summary, data = load(directory, sym, partial)
            t = day_tables(data)
            t["end_of_messages"] = bool(summary.get("EndOfMessages"))
            t["closed_at_eof"] = bool(summary.get("ClosedAtEOF"))
            t["regular_hours_ns"] = [summary.get("OpenNs"), summary.get("CloseNs")]
            t["replace_joins"] = summary.get("ReplaceJoins")
            t["jumped"], t["jumped_unfilled"] = summary.get("Jumped"), summary.get("JumpedUnfilled")
            t["book_orphans"], t["book_crossed"] = summary.get("Orphans"), summary.get("Crossed")
            per_day[date] = t
            model_days[date] = uncensored(data)
        result["symbols"][sym] = {"days": per_day, "leave_one_day_out": leave_one_day_out(model_days, model_classes)}
    return result


def _clean(o):
    """nan to None so the output is strict JSON."""
    if isinstance(o, float):
        return None if math.isnan(o) else o
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--day", action="append", required=True, help="DATE=DIR holding SYMBOL.queue.{csv,json}")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "itch_queue.json")
    ap.add_argument("--partial", action="store_true", help="accept files without end-of-messages (probe)")
    ap.add_argument("--model-classes", default="best",
                    help="comma-separated join classes the model is fitted and scored on, or 'all'")
    ap.add_argument("symbols", nargs="+")
    a = ap.parse_args(argv)
    classes = CLASSES if a.model_classes == "all" else a.model_classes.split(",")
    if bad := set(classes) - set(CLASSES):
        ap.error(f"unknown join classes {sorted(bad)}")
    days = {}
    for spec in a.day:
        date, sep, directory = spec.partition("=")
        if not sep or not date or not directory:
            ap.error(f"--day wants DATE=DIR, got {spec!r}")
        if date in days:
            ap.error(f"day {date} given twice")
        days[date] = Path(directory)
    result = study(days, a.symbols, a.partial, classes)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(_clean(result), indent=1) + "\n")
    for sym, r in result["symbols"].items():
        for date, t in r["days"].items():
            o = t["overall"]
            print(f"{sym} {date}: {t['orders']} orders, {t['censored_open']} open; "
                  f"fill {o['fill_rate']:.3f}, full {o['full_fill_rate']:.3f}")
        for date, e in r["leave_one_day_out"].items() if "skipped" not in r["leave_one_day_out"] else []:
            print(f"  held out {date}: AUC model {e['model']['auc']:.3f}, baseline {e['baseline']['auc']:.3f}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
