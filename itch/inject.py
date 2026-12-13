"""Inject synthetic parent orders into real Nasdaq trade tapes and score them with the frozen detector.

The detector was trained, and its threshold set, on simulated background. Here the background is
a real regular-hours tape. Parents are drawn exactly as detector/experiment.py simulate() draws
them, and each injected tape is paired with the same tape untouched, so every difference in
scores comes from the injected children. Real parent orders already in the tape are unlabelled:
'inactive' means only that no synthetic parent is running.

Write each symbol's tape with itchsigns -trades and build replay first, then from the repository root:
    OPENBLAS_NUM_THREADS=1 python itch/inject.py --tapes DIR --date 2019-12-30 AAPL MSFT INTC SPY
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
from detector import experiment as lab  # noqa: E402
from itch.study import score  # noqa: E402  the replay call behind results/itch_tapes.json

SCHEDULES = ("uniform", "frontloaded", "bursty")
BLOCK = 256
WARMUP = 64


def inject(rng, background, schedule):
    """One parent per 256-event block with probability 0.75, children overwrite real signs.

    Draws follow simulate() call for call, so replaying its background draws on the same generator
    recovers its day exactly. Children replace trades that happened; they add no volume and the
    rest of the tape does not react. Trades after the last whole block stay untouched."""
    signs = background.copy()
    active = np.zeros(len(signs), dtype=bool)
    injected = np.zeros(len(signs), dtype=bool)
    for block in range(len(signs) // BLOCK):
        if rng.random() < 0.25:
            continue
        start = block * BLOCK + rng.integers(24, 112)
        duration = rng.integers(56, 121)
        participation = rng.uniform(0.22, 0.42)
        side = rng.choice([-1, 1])
        if schedule == "uniform":
            weights = np.ones(duration)
        elif schedule == "frontloaded":
            weights = np.linspace(1.8, 0.2, duration)
        elif schedule == "bursty":
            phase = rng.uniform(0, 2 * np.pi)
            weights = 1 + 0.95 * np.sin(np.arange(duration) / 3 + phase)
        else:
            raise ValueError(f"unknown schedule: {schedule}")
        child = rng.random(duration) < participation * weights
        injected[start:start + duration] = child
        signs[start + np.flatnonzero(child)] = side
        active[start:start + duration] = True
    return lab.Day(signs, active, background, injected)


def streams(seed, symbol, replicates):
    """Seeds keyed by symbol name, so adding or reordering symbols leaves each one's draws fixed."""
    root = np.random.SeedSequence([seed, zlib.crc32(symbol.encode())])
    return {name: s.spawn(replicates) for name, s in zip(SCHEDULES, root.spawn(len(SCHEDULES)))}


def imbalance(signs):
    """Absolute 24-trade imbalance, the baseline in detector/experiment.py."""
    return lab.features(signs)[:, 1]


def alerts(days, signal, control, threshold):
    """Recall, untouched flag rate and early hits at one threshold, pooled over replicate injections.

    The control is the untouched tape, repeated once per replicate so each parent's window and
    half-volume deadline are matched on the same real trades."""
    y = np.concatenate([day.active for day in days])
    tiled = np.tile(control, len(days))
    return {"threshold": float(threshold),
            "recall": float(np.mean(signal[y] >= threshold)),
            "untouched_flag_rate": float(np.mean(control >= threshold)),
            "early": lab.early_summary(days, signal, tiled, threshold)}


def evaluate(days, signal, control, thresholds):
    """Event-level ranking against injected labels, then alert metrics for each named threshold.

    Ranking the untouched scores against the same labels should give ROC AUC near 0.5: windows are
    placed without looking at the tape, so any departure is chance alignment with real flow."""
    y = np.concatenate([day.active for day in days])
    signal = np.concatenate(signal)
    return {**lab.scores(y, signal),
            "untouched_vs_labels_roc_auc": lab.scores(y, np.tile(control, len(days)))["roc_auc"],
            **{name: alerts(days, signal, control, t) for name, t in thresholds.items()}}


def inject_and_score(signs, frozen, rng_streams, score):
    """All schedules for one tape. score maps a list of sign paths to post-trade probabilities."""
    batches = {name: [inject(np.random.default_rng(s), signs, name) for s in seeds]
               for name, seeds in rng_streams.items()}
    probs = score([signs] + [day.signs for days in batches.values() for day in days])
    control, probs = probs[0], iter(probs[1:])
    rule_control = imbalance(signs)
    # In-sample: both 95th percentiles are read off the very tape being evaluated.
    logistic_thresholds = {"frozen": frozen, "untouched_95th": float(np.quantile(control, .95))}
    rule_thresholds = {"untouched_95th": float(np.quantile(rule_control, .95))}
    out = {"trades": len(signs), "blocks": len(signs) // BLOCK,
           "untouched_alert_rate_after_warmup": float(np.mean(control[WARMUP:] >= frozen)),
           "schedules": {}}
    for name, days in batches.items():
        signal = [next(probs) for _ in days]
        out["schedules"][name] = {
            "parents": int(sum(np.sum(np.diff(np.r_[0, day.active.astype(int)]) == 1) for day in days)),
            "logistic": evaluate(days, signal, control, logistic_thresholds),
            "imbalance_24": evaluate(days, [imbalance(day.signs) for day in days], rule_control, rule_thresholds),
        }
    return out


def table(result):
    """Recall, flag rate on the untouched tape, early hit rate and matched untouched rate per threshold."""
    cells = lambda a: (f"{a['recall']:6.1%} {a['untouched_flag_rate']:6.1%} "
                       f"{a['early']['early_rate']:6.1%} {a['early']['matched_null_rate']:6.1%}")
    lines = [f"{'':18} {'logistic':>11} {'24-trade':>11}   {'frozen logistic':<27}   "
             f"{'logistic, tape 95th':<27}   {'24-trade, tape 95th':<27}",
             f"{'symbol schedule':<15} {'n':>4} {'AP':>5} {'AUC':>5} {'AP':>5} {'AUC':>5}"
             + 3 * f"   {'recall':>6} {'flag':>6} {'early':>6} {'null':>6}"]
    for symbol, r in result["symbols"].items():
        for name, s in r["schedules"].items():
            g, b = s["logistic"], s["imbalance_24"]
            lines.append(f"{symbol + ' ' + name:<15} {s['parents']:>4} {g['average_precision']:5.3f} "
                         f"{g['roc_auc']:5.3f} {b['average_precision']:5.3f} {b['roc_auc']:5.3f}   "
                         f"{cells(g['frozen'])}   {cells(g['untouched_95th'])}   {cells(b['untouched_95th'])}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tapes", type=Path, required=True)
    ap.add_argument("--date", required=True)
    ap.add_argument("--seed", type=int, default=20191230)
    ap.add_argument("--replicates", type=int, default=8,
                    help="independent injections per tape and schedule; all share one real background")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "itch_injection.json")
    ap.add_argument("symbols", nargs="+")
    args = ap.parse_args()
    frozen = json.loads((ROOT / "results" / "model.json").read_text())["Threshold"]
    clock = time.perf_counter()
    result = {"date": args.date, "seed": args.seed, "replicates": args.replicates, "block": BLOCK,
              "frozen_threshold": frozen, "symbols": {}}
    for symbol in args.symbols:
        tape = np.loadtxt(args.tapes / f"{symbol}.trades.csv", delimiter=",", skiprows=1, dtype=np.int64)
        signs = tape[:, 1]
        assert np.all(np.abs(signs) == 1), symbol
        result["symbols"][symbol] = inject_and_score(signs, frozen, streams(args.seed, symbol, args.replicates), score)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(table(result))
    print(f"{time.perf_counter() - clock:.1f} s")


if __name__ == "__main__":
    main()
