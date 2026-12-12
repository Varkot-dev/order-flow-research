"""Train in Python, replay in Go, and estimate paired effects in Python."""
import json
import subprocess
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from detector import experiment as lab
from execution import study

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"


def export_model():
    train, calibration, _, test = np.random.SeedSequence(42).spawn(4)

    def mixed(stream, count):
        return [lab.simulate(seed, ("uniform", "frontloaded")[i % 2])
                for i, seed in enumerate(stream.spawn(count))]

    days = mixed(train, 32)
    pipeline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    pipeline.fit(lab.pool(days), lab.labels(days))
    scaler, classifier = pipeline.steps[0][1], pipeline.steps[1][1]
    weights = classifier.coef_[0] / scaler.scale_
    background = lab.pool(mixed(calibration, 12), "background")
    threshold = np.quantile(pipeline.predict_proba(background)[:, 1], .95)
    model = dict(Weights=weights.tolist(), Bias=float(classifier.intercept_[0] - weights @ scaler.mean_),
                 Threshold=float(threshold))
    (OUT / "model.json").write_text(json.dumps(model, indent=2) + "\n")
    return pipeline, [lab.simulate(seed, "bursty") for seed in test.spawn(24)]


def replay(signs, policy="score", sides=None):
    if sides is None:
        sides = np.zeros(len(signs), dtype=int)
    requests = (json.dumps(dict(Signs=row.tolist(), Side=int(side), Policy=policy))
                for row, side in zip(signs, sides, strict=True))
    response = subprocess.run([ROOT / "replay", OUT / "model.json"],
                              input="\n".join(requests), text=True, check=True, stdout=subprocess.PIPE)
    rows = [json.loads(line) for line in response.stdout.splitlines()]
    assert len(rows) == len(signs)
    return np.array([r["Scores"] for r in rows]), np.array([r["Fills"] for r in rows])


def measure(ticks, background, sides, mid, cutoff):
    rows = np.arange(len(ticks))[:, None]
    assert ticks.shape == (len(background), 24)
    assert np.all(ticks // 4 == np.arange(24))
    observed = background.copy()
    observed[rows, 64 + ticks] = sides[:, None]
    alerts = study.score(observed, 24)[:, :32].max(axis=1) > cutoff
    residual = np.zeros(len(ticks))
    total = np.zeros(len(ticks))
    for gap in np.diff(ticks, axis=1).T:
        residual = (residual + 1) * np.exp(-gap / 12)
        total += residual
    cost = .5 + sides * mid[rows, ticks].mean(axis=1) + .2 * total / 24
    return alerts.astype(float), cost


def report():
    model, days = export_model()
    scores, _ = replay([day.signs for day in days])
    reference = model.predict_proba(lab.pool(days))[:, 1]
    error = float(np.max(np.abs(reference - scores.ravel())))
    assert error < 1e-12
    rng = np.random.default_rng(20261212)
    n = 5120
    cutoff = study.cutoff(study.score(study.tape(rng, 4096), 24))
    background = study.tape(rng, n)
    sides = rng.choice([-1, 1], n)
    mid = np.pad(rng.normal(0, .45, (n, 95)).cumsum(axis=1), ((0, 0), (1, 0)))
    _, even = replay(background, "even", sides)
    _, adaptive = replay(background, "adaptive", sides)
    # Reassign whole schedules to independent tapes to break state dependence.
    shuffled = np.roll(adaptive.reshape(160, 32, 24), 1, axis=1).reshape(n, 24)
    boot = rng.integers(160, size=(2000, 160))
    result = dict(parity_events=reference.size, max_abs_error=error, parents=n,
                  observer_cutoff=cutoff, policies={}, paired={})
    samples = {}
    for name, ticks in [("even", even), ("adaptive", adaptive), ("reassigned", shuffled)]:
        alerts, cost = measure(ticks, background, sides, mid, cutoff)
        samples[name] = alerts, cost
        result["policies"][name] = dict(alert_pct=100 * alerts.mean(), mean_bps=cost.mean(),
            worst_5pct_mean_bps=np.sort(cost)[-n//20:].mean(), mean_tick=ticks.mean())
    for name in ("even", "reassigned"):
        delta = [a-b for a, b in zip(samples["adaptive"], samples[name])]
        result["paired"]["adaptive_minus_" + name] = dict(
            alert_pp=study.summarize(100 * delta[0], boot),
            cost_bps=study.summarize(delta[1], boot))
    return result


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    output = json.dumps(report(), indent=2)
    (OUT / "comparison.json").write_text(output + "\n")
    print(output)
