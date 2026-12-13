"""Fit the simulated trade-sign background to real Nasdaq tapes and test its threshold on held-out days.

Everything called "simulated" here is drawn from a background-only sign model; no parent orders are
injected. Three model families, each with the day's buy share matched exactly (0.5 + bias):

  markov_regime    detector/experiment.py simulate(): a sign repeats the previous sign with
                   probability `repeat`, otherwise it is a fresh draw whose buy probability is
                   0.5 + bias + drift * regime, regime = +/-1 per 64-trade block. The existing
                   simulator is repeat 0.18, drift 0.09, bias 0 (draw for draw).
  split_geometric  order splitting: every trade belongs to one of `parents` concurrent parent
  split_pareto     streams, picked uniformly. Each stream is a sequence of runs (one parent's
                   children) with a random side; a run lasts L of that stream's trades. With
                   probability `noise` the trade's sign is instead an independent draw. Run
                   lengths are geometric with mean `mean_run`, or Pareto with P(L >= l) = l^-tail,
                   which gives autocorrelation decaying as a power of the lag (Lillo-Mike-Farmer).

Parameters are fitted per symbol by simulated minimum distance: the mean sample autocorrelation at
lags 1, 2, 4, 8, 16, 32, 64 over simulated replicas of the fitting days (same lengths, same buy
shares, common random numbers) against the mean over the real fitting days, equal weights per lag.
Each day is held out in turn and the rest are fitted. On the held-out day this reports

  * the autocorrelation error of the calibrated simulator (RMSE over the seven lags),
  * the alert rate of the frozen detector (results/model.json) under four thresholds: the frozen
    one, the 95th percentile of post-warm-up scores on calibrated simulated background (fresh
    replicas of the fitting days), the same for the existing simulator, and the 95th percentile of
    the pooled other real days.

An in-sample diagnostic refits each family on the held-out day itself. The held-out day's buy share
is never used out of sample. Real tapes have no parent labels, so alert rates are rates of flags on
real flow, not false-alarm rates against known truth.

Write each day's tapes with itchsigns -trades into tapes/MMDDYYYY (itch/README.md), build replay
(go build -buildvcs=false -o replay .), then from the repository root (about 4 minutes on 4 cores;
--jobs does not change the output, which is byte-identical across runs):
    OPENBLAS_NUM_THREADS=1 python itch/calibrate.py --jobs 4 \\
      --day 2019-07-30=tapes/07302019 --day 2019-08-30=tapes/08302019 \\
      --day 2019-10-30=tapes/10302019 --day 2019-12-30=tapes/12302019 AAPL MSFT INTC SPY
More days are added with more --day DATE=DIR entries; each is held out in turn.
"""
import argparse
import json
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from itch.study import WARMUP, score  # noqa: E402

LAGS = (1, 2, 4, 8, 16, 32, 64)
QUANTILE = 0.95
BLOCK = 64
EXISTING = {"repeat": 0.18, "drift": 0.09}


def markov_regime(rng, n, buy_share, repeat, drift):
    """simulate()'s background with a buy-share bias; same draws in the same order."""
    regime = rng.choice([-1, 1], -(-n // BLOCK))
    probability = np.clip(buy_share + drift * np.repeat(regime, BLOCK)[:n], 0, 1)
    innovations = np.where(rng.random(n) < probability, 1, -1)
    repeats = rng.random(n) < repeat
    repeats[0] = False
    # Each sign is the innovation at the last position that did not repeat.
    return innovations[np.maximum.accumulate(np.where(repeats, 0, np.arange(n)))]


def run_lengths(u, kind, value):
    """Run lengths >= 1 from uniforms in (0, 1]: geometric with mean value, or Pareto with tail value."""
    if kind == "geometric":
        if value <= 1:
            return np.ones(len(u), dtype=np.int64)
        return 1 + np.floor(np.log(u) / np.log1p(-1 / value)).astype(np.int64)
    return np.floor(np.minimum(u ** (-1 / value), 1e12)).astype(np.int64)


def split_runs(rng, n, buy_share, parents, value, noise, kind):
    """Concurrent parent streams of same-side runs, masked by independent noise trades."""
    is_noise = rng.random(n) < noise
    noise_sign = np.where(rng.random(n) < buy_share, 1, -1)
    slot = rng.integers(parents, size=n)
    signs = np.empty(n, dtype=np.int64)
    for j in range(parents):
        where = np.flatnonzero(slot == j)
        c = len(where)
        lengths = np.minimum(run_lengths(1 - rng.random(c), kind, value), c)  # c runs always cover c trades
        sides = np.where(rng.random(c) < buy_share, 1, -1)
        signs[where] = np.repeat(sides, lengths)[:c]
    return np.where(is_noise, noise_sign, signs)


# name -> (generator, {parameter: (lower, upper, starting grid)}, discrete parameter grid)
FAMILIES = {
    "markov_regime": (lambda rng, n, b, p: markov_regime(rng, n, b, p["repeat"], p["drift"]),
                      {"repeat": (0.0, 0.95, (0.1, 0.3, 0.5, 0.7)), "drift": (0.0, 0.45, (0.02, 0.1, 0.2))}, {}),
    "split_geometric": (lambda rng, n, b, p: split_runs(rng, n, b, p["parents"], p["mean_run"], p["noise"], "geometric"),
                        {"mean_run": (1.0, 400.0, (1.5, 3, 6, 12, 30)), "noise": (0.0, 0.95, (0.01, 0.1, 0.25, 0.5))},
                        {"parents": (1, 2, 3, 4, 5, 6)}),
    "split_pareto": (lambda rng, n, b, p: split_runs(rng, n, b, p["parents"], p["tail"], p["noise"], "pareto"),
                     {"tail": (1.02, 4.0, (1.2, 1.5, 2, 2.5, 3.2)), "noise": (0.0, 0.95, (0.01, 0.1, 0.25, 0.5))},
                     {"parents": (1, 2, 3, 4, 5, 6)}),
}


def autocorrelation(signs, lags=LAGS):
    x = np.asarray(signs, dtype=float)
    x = x - x.mean()
    return np.array([x[lag:] @ x[:-lag] / (x @ x) for lag in lags])


def day_seeds(seed, symbol, purpose, date, replicates):
    """Keyed by symbol, purpose and date: every fold and parameter value reuses the same draws."""
    key = [seed, zlib.crc32(symbol.encode()), purpose, zlib.crc32(date.encode())]
    return np.random.SeedSequence(key).spawn(replicates)


def simulate_days(family, params, days, seeds):
    """One simulated replica per (day, seed); days are (n, buy_share), seeds a list per day."""
    generate = FAMILIES[family][0]
    return [generate(np.random.default_rng(s), n, b, params) for (n, b), ss in zip(days, seeds) for s in ss]


def objective(family, params, days, seeds, target):
    sim = np.mean([autocorrelation(s) for s in simulate_days(family, params, days, seeds)], axis=0)
    return float(np.sum((sim - target) ** 2))


def fit(family, days, seeds, target, maxfev=150, starts=3, parents=None):
    """Minimum distance: best point of a starting grid per discrete setting, then Nelder-Mead in logit space.

    Common random numbers make the objective a deterministic function of the parameters."""
    _, bounds, discrete = FAMILIES[family]
    names = list(bounds)
    lo, hi = (np.array([bounds[k][i] for k in names]) for i in (0, 1))
    to_params = lambda z, extra: {**extra, **dict(zip(names, map(float, lo + (hi - lo) / (1 + np.exp(-np.clip(z, -30, 30))))))}
    to_z = lambda x: np.log((np.asarray(x) - lo) / (hi - np.asarray(x)))
    grid = [to_z(x) for x in np.array(np.meshgrid(*[bounds[k][2] for k in names], indexing="ij")).reshape(len(names), -1).T]
    settings = [{}] if not discrete else [{"parents": k} for k in (parents or discrete["parents"])]
    best = (np.inf, None)
    for extra in settings:
        f = lambda z: objective(family, to_params(z, extra), days, seeds, target)
        values = [f(z) for z in grid]
        for i in np.argsort(values, kind="stable")[:starts]:
            res = minimize(f, grid[i], method="Nelder-Mead", options={"maxfev": maxfev, "xatol": 1e-3, "fatol": 1e-9})
            if res.fun < best[0]:
                best = (float(res.fun), to_params(res.x, extra))
    return best[1], best[0]


def post(scores):
    return np.concatenate([s[WARMUP:] for s in scores])


def calibrate(family, params, days, seeds):
    """95th percentile of post-warm-up frozen-model scores on simulated background, its profile, its frozen rate."""
    sim = simulate_days(family, params, days, seeds)
    scores = post(score(sim))
    return float(np.quantile(scores, QUANTILE)), np.mean([autocorrelation(s) for s in sim], axis=0), scores


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def study_symbol(symbol, tapes, frozen, seed, fit_replicates, cal_replicates, families, parents):
    signs = {d: np.loadtxt(Path(p) / f"{symbol}.trades.csv", delimiter=",", skiprows=1,
                           dtype=np.int64, ndmin=2)[:, 1] for d, p in tapes.items()}
    for d, s in signs.items():
        if not np.all(np.abs(s) == 1):
            raise SystemExit(f"{symbol} {d}: signs must be +/-1")
    dates = list(signs)
    shape = {d: (len(s), float(np.mean(s > 0))) for d, s in signs.items()}
    ac = {d: autocorrelation(s) for d, s in signs.items()}
    real_scores = dict(zip(dates, (s[WARMUP:] for s in score(list(signs.values())))))
    fit_seeds = {d: day_seeds(seed, symbol, 0, d, fit_replicates) for d in dates}
    cal_seeds = {d: day_seeds(seed, symbol, 1, d, cal_replicates) for d in dates}

    def calibrated(family, params, use, unbiased=False):
        days = [(shape[d][0], 0.5) if unbiased else shape[d] for d in use]
        threshold, profile, sim = calibrate(family, params, days, [cal_seeds[d] for d in use])
        return {"threshold": threshold, "profile": profile,
                "simulated_alert_rate_at_frozen": float(np.mean(sim >= frozen))}

    def fitted(family, use):
        target = np.mean([ac[d] for d in use], axis=0)
        params, value = fit(family, [shape[d] for d in use], [fit_seeds[d] for d in use], target, parents=parents)
        return {"parameters": params, "objective": value, **calibrated(family, params, use)}

    out = {"days": {d: {"trades": shape[d][0], "buy_share": shape[d][1],
                        "autocorrelation": dict(zip(map(str, LAGS), ac[d].tolist())),
                        "frozen_alert_rate": float(np.mean(real_scores[d] >= frozen))} for d in dates},
           "folds": {}}
    for held in dates:
        train = [d for d in dates if d != held]
        real_other = float(np.quantile(np.concatenate([real_scores[d] for d in train]), QUANTILE))
        # The existing simulator as it is: buy share one half, its own 95th percentile on these lengths.
        sources = {"existing_simulator": {"parameters": EXISTING, **calibrated(
            "markov_regime", EXISTING, train, unbiased=True)}}
        for family in families:
            sources[family] = fitted(family, train)
        in_sample = {family: fitted(family, [held]) for family in families}
        rate = lambda t: float(np.mean(real_scores[held] >= t))
        other_mean = np.mean([ac[d] for d in train], axis=0)
        out["folds"][held] = {
            "fit_days": train,
            "heldout_alert_rate": {"frozen_threshold": rate(frozen), "other_real_days_threshold": rate(real_other),
                                   **{k: rate(v["threshold"]) for k, v in sources.items()}},
            "heldout_autocorrelation_rmse": {"other_real_days_mean": rmse(other_mean, ac[held]),
                                             **{k: rmse(v["profile"], ac[held]) for k, v in sources.items()}},
            "thresholds": {"frozen": frozen, "other_real_days": real_other,
                           **{k: v["threshold"] for k, v in sources.items()}},
            "simulated": {k: {"parameters": v["parameters"], "fit_objective": v.get("objective"),
                              "autocorrelation": dict(zip(map(str, LAGS), v["profile"].tolist())),
                              "simulated_alert_rate_at_frozen": v["simulated_alert_rate_at_frozen"]}
                          for k, v in sources.items()},
            "in_sample_diagnostic": {k: {"parameters": v["parameters"],
                                         "autocorrelation_rmse": rmse(v["profile"], ac[held]),
                                         "alert_rate": rate(v["threshold"])} for k, v in in_sample.items()},
        }
    return out


def summarize(result):
    """Per threshold source: held-out rates pooled over symbol-days, and how many land in [3%, 7%]."""
    rates, errors = {}, {}
    for r in result["symbols"].values():
        for fold in r["folds"].values():
            for k, v in fold["heldout_alert_rate"].items():
                rates.setdefault(k, []).append(v)
            for k, v in fold["heldout_autocorrelation_rmse"].items():
                errors.setdefault(k, []).append(v)
    return {"heldout_alert_rate": {k: {"min": min(v), "median": float(np.median(v)), "max": max(v),
                                       "within_3_to_7_percent": sum(0.03 <= x <= 0.07 for x in v), "count": len(v),
                                       "mean_abs_gap_to_5_percent": float(np.mean(np.abs(np.array(v) - 0.05)))}
                                   for k, v in rates.items()},
            "heldout_autocorrelation_rmse": {k: {"median": float(np.median(v)), "max": max(v)}
                                             for k, v in errors.items()}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--day", action="append", required=True, help="DATE=DIR holding SYMBOL.trades.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "itch_calibration.json")
    ap.add_argument("--seed", type=int, default=20191230)
    ap.add_argument("--fit-replicates", type=int, default=2, help="simulated replicas per fitting day per objective call")
    ap.add_argument("--calibration-replicates", type=int, default=4,
                    help="fresh simulated replicas per fitting day for the threshold")
    ap.add_argument("--families", nargs="+", default=list(FAMILIES), choices=list(FAMILIES))
    ap.add_argument("--max-parents", type=int, default=6)
    ap.add_argument("--jobs", type=int, default=1, help="symbols fitted in parallel; output does not depend on it")
    ap.add_argument("symbols", nargs="+")
    args = ap.parse_args(argv)
    tapes = dict(item.split("=", 1) for item in args.day)
    if len(tapes) < 2:
        raise SystemExit("need at least two --day entries to hold one out")
    frozen = json.loads((ROOT / "results" / "model.json").read_text())["Threshold"]
    parents = tuple(range(1, args.max_parents + 1))
    clock = time.perf_counter()
    jobs = [(s, tapes, frozen, args.seed, args.fit_replicates, args.calibration_replicates, args.families, parents)
            for s in args.symbols]
    if args.jobs > 1:
        with ProcessPoolExecutor(args.jobs) as pool:
            outputs = list(pool.map(study_symbol, *zip(*jobs)))
    else:
        outputs = [study_symbol(*job) for job in jobs]
    result = {"note": "All 'simulated' entries are background-only sign models; real tapes carry no parent labels.",
              "dates": list(tapes), "lags": list(LAGS), "quantile": QUANTILE, "warmup": WARMUP,
              "frozen_threshold": frozen, "seed": args.seed, "fit_replicates": args.fit_replicates,
              "calibration_replicates": args.calibration_replicates, "families": args.families,
              "max_parents": args.max_parents, "existing_simulator": EXISTING,
              "symbols": dict(zip(args.symbols, outputs))}
    result["summary"] = summarize(result)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(table(result))
    print(f"{time.perf_counter() - clock:.1f} s")
    return result


def table(result):
    first = next(iter(next(iter(result["symbols"].values()))["folds"].values()))
    sources, errors = list(first["heldout_alert_rate"]), list(first["heldout_autocorrelation_rmse"])
    short = {"frozen_threshold": "frozen", "other_real_days_threshold": "real-other", "other_real_days_mean": "real-other", "existing_simulator": "sim-as-is",
             "markov_regime": "markov", "split_geometric": "split-geo", "split_pareto": "split-par"}
    head = " ".join(f"{short.get(k, k):>10}" for k in sources)
    lines = ["Held-out alert rate (real tape, frozen model) by threshold source; then autocorrelation RMSE",
             f"{'symbol day':<16} {head}   " + " ".join(f"{short.get(k, k):>10}" for k in errors)]
    for symbol, r in result["symbols"].items():
        for day, fold in r["folds"].items():
            a, e = fold["heldout_alert_rate"], fold["heldout_autocorrelation_rmse"]
            lines.append(f"{symbol + ' ' + day:<16} " + " ".join(f"{a[k]:10.1%}" for k in sources) + "   "
                         + " ".join(f"{e[k]:10.4f}" for k in errors))
    lines.append("Symbol-days with held-out rate in [3%, 7%]: " + ", ".join(
        f"{short.get(k, k)} {v['within_3_to_7_percent']}/{v['count']}"
        for k, v in result["summary"]["heldout_alert_rate"].items()))
    return "\n".join(lines)


if __name__ == "__main__":
    main()
