"""Integrate out price noise conditional on each schedule and audit the formulas."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

from execution import study
from research import replay

ROOT = Path(__file__).resolve().parent


def moments(ticks):
    """Conditional mean and variance in basis points and squared basis points."""
    n, quantity = ticks.shape
    gaps = np.diff(ticks, axis=1, prepend=0)
    if np.any(gaps[:, 0] < 0) or np.any(gaps[:, 1:] <= 0):
        raise ValueError("fill times must be nonnegative and strictly increasing")
    remaining = np.arange(quantity, 0, -1) / quantity
    variance = .45**2 * (gaps @ (remaining ** 2))
    residual = np.zeros(n)
    total = np.zeros(n)
    for gap in gaps[:, 1:].T:
        residual = (residual + 1) * np.exp(-gap / 12)
        total += residual
    return .5 + .2 * total / quantity, variance


def tail(mean, variance):
    """Upper 5% expected shortfall of the equally weighted Gaussian mixture."""
    sigma = np.sqrt(variance)
    def excess_probability(x):
        return ndtr((mean - x) / sigma).mean() - .05
    q95 = brentq(excess_probability, min(mean - 10*sigma), max(mean + 10*sigma))
    z = (q95 - mean) / sigma
    density = np.exp(-.5 * z**2) / np.sqrt(2 * np.pi)
    return float(np.mean(mean * ndtr(-z) + sigma * density) / .05)


def audit():
    rng = np.random.default_rng(771)
    max_mean_error = max_variance_error = 0.
    for _ in range(100):
        ticks = np.arange(24) * 4 + rng.integers(4, size=(1000, 24))
        mean, variance = moments(ticks)
        # Independent quadratic reference. Brownian covariance equals min(t_i,t_j).
        left, right = ticks[:, :, None], ticks[:, None, :]
        direct_variance = .45**2 * np.minimum(left, right).mean(axis=(1, 2))
        direct_mean = .5 + .2 * np.tril(np.exp(-(left-right)/12), -1).sum(axis=(1, 2)) / 24
        max_mean_error = max(max_mean_error, float(np.max(abs(mean - direct_mean))))
        max_variance_error = max(max_variance_error, float(np.max(abs(variance - direct_variance))))
        shifted_mean, shifted_variance = moments(ticks + 1)
        np.testing.assert_allclose(shifted_mean, mean, atol=1e-13, rtol=0)
        np.testing.assert_allclose(shifted_variance - variance, .45**2, atol=1e-13, rtol=0)
    assert max_mean_error < 1e-12 and max_variance_error < 1e-12
    return dict(schedules=100000, max_mean_error_bps=max_mean_error,
                max_variance_error_bps_squared=max_variance_error)


def run():
    rng = np.random.default_rng(20261212)
    study.tape(rng, 4096)  # Match the calibration draws in research.py.
    background = study.tape(rng, 5120)
    sides = rng.choice([-1, 1], 5120)
    _, adaptive = replay(background, "adaptive", sides)
    schedules = dict(even=study.schedule("even", rng, 5120), adaptive=adaptive,
                     reassigned=np.roll(adaptive.reshape(160, 32, 24), 1, axis=1).reshape(-1, 24))
    output = {"audit": audit(), "policies": {}}
    for name, ticks in schedules.items():
        mean, variance = moments(ticks)
        output["policies"][name] = dict(mean_bps=float(mean.mean()),
            sd_bps=float(np.sqrt(variance.mean()+mean.var())), worst_5pct_mean_bps=tail(mean, variance))
    for metric, value in output["policies"]["adaptive"].items():
        assert abs(value - output["policies"]["reassigned"][metric]) < 1e-12
    return output


if __name__ == "__main__":
    result = json.dumps(run(), indent=2)
    (ROOT / "risk.json").write_text(result + "\n")
    print(result)
