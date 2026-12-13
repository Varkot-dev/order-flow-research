"""Compare even and adaptive schedules on the same real Nasdaq sign windows with simulated prices.

Signs are real; prices are not. Each tape is cut into non-overlapping 160-trade windows
(64 warm-up + 96 events). For each window and side, the Go replay binary places 24 child
fills under the even and adaptive policies. Both policies, and the reassigned placebo, see
the same simulated price path for that window and side. Every cost is therefore a
simulated cost on a real sign sequence.

Run itchsigns with -trades for each symbol first, build replay, then from the repository root:
    OPENBLAS_NUM_THREADS=1 python itch/schedules.py --tapes DIR --date 2019-12-30 AAPL MSFT INTC SPY
"""
import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import research  # noqa: E402
import risk  # noqa: E402
from execution import study  # noqa: E402

WINDOW = study.WARM + study.HORIZON
EARLY = 32
SIDES = np.array([1, -1])
DRAWS = 2000
POLICIES = ("even", "adaptive", "reassigned")


def windows(signs):
    """Non-overlapping 160-trade windows in session order. A short final remainder is dropped."""
    n = len(signs) // WINDOW
    return np.asarray(signs[:n * WINDOW], dtype=int).reshape(n, WINDOW)


def expand(tapes):
    """One row per (window, side), window-major: buy then sell on the same signs."""
    return np.repeat(tapes, len(SIDES), axis=0), np.tile(SIDES, len(tapes))


def prices(rng, rows):
    """Midprice path from arrival (tick 0 = 0) with independent N(0, 0.45 bps) increments, as in research.py."""
    return np.pad(rng.normal(0, .45, (rows, study.HORIZON - 1)).cumsum(axis=1), ((0, 0), (1, 0)))


def inject(background, ticks, sides):
    """The tape an observer would see: child fills replace the real signs at their ticks."""
    observed = background.copy()
    observed[np.arange(len(ticks))[:, None], study.WARM + ticks] = sides[:, None]
    return observed


def early_alert(scores, threshold):
    """Frozen detector alert: a post-event score at or above threshold in the first 32 events after warm-up."""
    return (scores[:, study.WARM:study.WARM + EARLY] >= threshold).any(axis=1)


def reassign(ticks, sides_per_window, shift):
    """Give each window the adaptive schedule computed for the same side on the window `shift` places later."""
    return np.roll(ticks.reshape(-1, sides_per_window, ticks.shape[1]), -shift, axis=0).reshape(ticks.shape)


def per_window(values, sides_per_window=len(SIDES)):
    """Average the buy and sell rows of each window, so windows are the resampling unit."""
    return np.asarray(values, dtype=float).reshape(-1, sides_per_window).mean(axis=1)


def summarize(groups, boots):
    """Estimate and 95% bootstrap interval of the window mean, resampling windows within each group."""
    values = np.concatenate(groups)
    means = sum(g[b].sum(axis=1) for g, b in zip(groups, boots, strict=True)) / len(values)
    lo, hi = np.quantile(means, [.025, .975])
    return [round(float(v), 5) for v in (values.mean(), lo, hi)]


def simulate_symbol(signs, model, cutoff, rng):
    """Row-level outcomes for every policy on one symbol's windows."""
    tapes = windows(signs)
    background, sides = expand(tapes)
    mid = prices(rng, len(background))
    scores, ticks = {}, {}
    for policy in ("even", "adaptive"):
        scores[policy], ticks[policy] = research.replay(background, policy, sides)
    ticks["reassigned"] = reassign(ticks["adaptive"], len(SIDES), len(tapes) // 2)
    # Score every observed tape from scratch; even and adaptive must reproduce the policy run.
    rescored = {p: research.replay(inject(background, ticks[p], sides))[0] for p in POLICIES}
    for p in ("even", "adaptive"):
        np.testing.assert_allclose(rescored[p], scores[p], rtol=0, atol=1e-15)
    unseen, _ = research.replay(tapes)
    rows = {"no_parent": {"detector_alert": early_alert(unseen, model["Threshold"]).astype(float),
                          "observer_alert": (study.score(tapes, 24)[:, :EARLY].max(axis=1) > cutoff).astype(float)}}
    for p in POLICIES:
        observer, cost = research.measure(ticks[p], background, sides, mid, cutoff)
        expected, _ = risk.moments(ticks[p])
        rows[p] = {"cost": cost, "expected_cost": expected, "observer_alert": per_window(observer),
                   "detector_alert": per_window(early_alert(rescored[p], model["Threshold"])),
                   "mean_tick": ticks[p].mean(axis=1), "forced": (ticks[p] % 4 == 3).mean(axis=1)}
    return len(tapes), len(signs) - len(tapes) * WINDOW, rows


def describe(rows, boots):
    """Policy levels and paired differences for one symbol or the pool (lists of per-symbol rows)."""
    def windowed(p, key):
        return [r[p][key] if key.endswith("alert") else per_window(r[p][key]) for r in rows]

    out = {"policies": {}, "paired": {}}
    for p in ("no_parent",) + POLICIES:
        level = {k: summarize([100 * v for v in windowed(p, k)], boots)
                 for k in ("detector_alert", "observer_alert")}
        level = {k.replace("alert", "alert_pct"): v for k, v in level.items()}
        if p != "no_parent":
            cost = np.concatenate([r[p]["cost"] for r in rows])
            level.update(cost_bps=summarize(windowed(p, "cost"), boots),
                         expected_cost_bps=summarize(windowed(p, "expected_cost"), boots),
                         worst_5pct_mean_bps=round(float(np.sort(cost)[-len(cost) // 20:].mean()), 5),
                         mean_tick=round(float(np.concatenate(windowed(p, "mean_tick")).mean()), 5),
                         forced_last_slot=round(float(np.concatenate(windowed(p, "forced")).mean()), 5))
        out["policies"][p] = level
    for base in ("even", "reassigned"):
        delta = {}
        for key, scale, name in [("cost", 1, "cost_bps"), ("expected_cost", 1, "expected_cost_bps"),
                                 ("detector_alert", 100, "detector_alert_pp"),
                                 ("observer_alert", 100, "observer_alert_pp")]:
            delta[name] = summarize([scale * (a - b) for a, b in
                                     zip(windowed("adaptive", key), windowed(base, key))], boots)
        out["paired"]["adaptive_minus_" + base] = delta
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tapes", type=Path, required=True)
    ap.add_argument("--date", required=True)
    ap.add_argument("--seed", type=int, default=20191230)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "itch_schedules.json")
    ap.add_argument("symbols", nargs="+")
    args = ap.parse_args()
    start = time.perf_counter()
    model = json.loads((ROOT / "results" / "model.json").read_text())
    # The same strict imbalance cutoff as research.py: its first 4,096 calibration tapes.
    cutoff = study.cutoff(study.score(study.tape(np.random.default_rng(20261212), 4096), 24))

    rows, boots, result = [], [], {
        "date": args.date, "seed": args.seed, "threshold": model["Threshold"], "observer_cutoff": cutoff,
        "window": WINDOW, "early_events": EARLY, "bootstrap_draws": DRAWS,
        "label": "Simulated cost on real Nasdaq sign sequences; prices are simulated and independent of signs.",
        "symbols": {}}
    for symbol in args.symbols:
        tape = np.loadtxt(args.tapes / f"{symbol}.trades.csv", delimiter=",", skiprows=1, dtype=np.int64)
        # Per-symbol streams so a symbol's prices and draws do not depend on the order of arguments.
        price_stream, draw_stream = np.random.SeedSequence([args.seed, zlib.crc32(symbol.encode())]).spawn(2)
        n, dropped, symbol_rows = simulate_symbol(tape[:, 1], model, cutoff, np.random.default_rng(price_stream))
        boot = np.random.default_rng(draw_stream).integers(n, size=(DRAWS, n))
        rows.append(symbol_rows)
        boots.append(boot)
        result["symbols"][symbol] = {"windows": n, "trades_dropped": dropped, **describe([symbol_rows], [boot])}
    result["pooled"] = {"windows": sum(r["windows"] for r in result["symbols"].values()), **describe(rows, boots)}
    args.out.write_text(json.dumps(result, indent=1) + "\n")

    print("Simulated cost on real sign windows. Adaptive minus even (and minus reassigned), 95% window bootstrap.")
    print(f"{'':7}{'windows':>8}  {'cost, bps':>26}  {'expected cost, bps':>26}  "
          f"{'detector alert, pp':>24}  {'observer alert, pp':>24}")

    def cell(x, digits):
        return f"{x[0]:+.{digits}f} [{x[1]:+.{digits}f}, {x[2]:+.{digits}f}]"
    for name, r in list(result["symbols"].items()) + [("pooled", result["pooled"])]:
        for base in ("even", "reassigned"):
            d = r["paired"]["adaptive_minus_" + base]
            label = name if base == "even" else "  vs re"
            count = str(r["windows"]) if base == "even" else ""
            print(f"{label:7}{count:>8}  {cell(d['cost_bps'], 4):>26}  {cell(d['expected_cost_bps'], 4):>26}  "
                  f"{cell(d['detector_alert_pp'], 1):>24}  {cell(d['observer_alert_pp'], 1):>24}")
    print(f"{'level':7}{'':>8}  " + "  ".join(
        f"{p} {result['pooled']['policies'][p]['detector_alert_pct'][0]:.1f}%/"
        f"{result['pooled']['policies'][p]['observer_alert_pct'][0]:.1f}%" for p in ("no_parent",) + POLICIES)
          + "  (pooled detector/observer alert)")
    print(f"runtime {time.perf_counter() - start:.1f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
