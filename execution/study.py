"""Paired synthetic execution study. Run with Python 3.10+ and NumPy."""
import json
from pathlib import Path
import numpy as np

WARM = 64
HORIZON = 96
Q = 24
PER_DAY = 32
POLICIES = ('even', 'jittered', 'front_loaded')

def schedule(name, rng, n):
    starts = np.arange(Q) * 4
    if name == 'even':
        return np.tile(starts + 1, (n, 1))
    if name == 'jittered':
        return starts + rng.integers(4, size=(n, Q))
    if name == 'front_loaded':
        # 16 children in first half, eight in second half.
        ticks = np.r_[np.arange(16) * 3 + 1, 48 + np.arange(8) * 6 + 2]
        return np.tile(ticks, (n, 1))
    raise ValueError(name)

def tape(rng, n):
    length = WARM + HORIZON
    regimes = rng.choice([-1, 1], size=(n, 5)).repeat(32, axis=1)
    signs = np.where(rng.random((n, length)) < 0.5 + 0.09 * regimes, 1, -1)
    repeat = rng.random((n, length)) < 0.18
    for t in range(1, length):
        signs[:, t] = np.where(repeat[:, t], signs[:, t-1], signs[:, t])
    return signs

def score(signs, window):
    # Absolute imbalance after each event. Warm-up makes every window full.
    prefix = np.pad(signs.cumsum(axis=1), ((0, 0), (1, 0)))
    t = WARM + 1 + np.arange(HORIZON)
    return np.abs(prefix[:, t] - prefix[:, t-window]) / window

def cutoff(negative_scores, target=0.10):
    # Strict comparison handles ties conservatively.
    return float(np.quantile(negative_scores[:, :32].max(axis=1), 1-target, method='higher'))

def summarize(x, boot):
    days = x.reshape(-1, PER_DAY).mean(axis=1)
    lo, hi = np.quantile(days[boot].mean(axis=1), [0.025, 0.975])
    return [round(float(v), 5) for v in (x.mean(), lo, hi)]

def run(seed=20261209):
    cal, sim, draws = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    placebo = tape(cal, 4096)
    days = 160
    n = days * PER_DAY
    background = tape(sim, n)
    side = sim.choice([-1, 1], size=(n, 1))
    # Exogenous arrival mid = 0; innovations are independent of the background tape.
    noise = sim.normal(0, 0.45, size=(n, HORIZON-1))
    mid = np.pad(noise.cumsum(axis=1), ((0, 0), (1, 0)))
    boot = draws.integers(days, size=(2000, days))
    rows = np.arange(n)[:, None]
    results = {'seed': seed, 'test_parents': n, 'calibration_placebos': len(placebo), 'policies': {}}
    raw = {}
    for policy in POLICIES:
        ticks = schedule(policy, sim, n)
        assert ticks.shape == (n,Q) and np.all(np.diff(ticks) > 0)
        signed = background.copy()
        signed[rows, WARM+ticks] = side
        # One-lot child impact decays exponentially in event time, same for either side.
        residual = np.zeros(n)
        impact = np.zeros(n)
        for j in range(1,Q):
            residual = (residual + 1) * np.exp(-(ticks[:,j]-ticks[:,j-1])/12)
            impact += residual
        drift = (side * mid[rows,ticks]).mean(axis=1)
        cost = 0.5 + drift + 0.20 * impact / Q
        raw[policy] = {'cost_bps': cost, 'impact_units': impact / Q}
        metrics = {'cost_bps':summarize(cost,boot), 'cost_sd_bps':round(float(cost.std(ddof=1)),5)}
        for window in (24,64):
            threshold = cutoff(score(placebo,window))
            test = score(signed,window)
            null = score(background,window)
            metrics[f'threshold_{window}'] = threshold
            for label, mask in [('fixed32',np.arange(HORIZON)[None,:] < 32),
                                ('before_half',np.arange(HORIZON)[None,:] < ticks[:,Q//2-1,None])]:
                hit = ((test > threshold) & mask).any(axis=1)
                false = ((null > threshold) & mask).any(axis=1)
                key = f'{label}_{window}'
                added = hit.astype(float)-false
                raw[policy][key] = added
                metrics[key] = {'hit':round(float(hit.mean()),5),'placebo':round(float(false.mean()),5),'excess':summarize(added,boot)}
        results['policies'][policy] = metrics
    results['paired_differences_vs_even'] = {}
    for pol in POLICIES[1:]:
        diffs = {key:summarize(raw[pol][key]-raw['even'][key],boot) for key in raw[pol] if key != 'impact_units'}
        diffs['cost_sensitivity_bps'] = {str(k):summarize(raw[pol]['cost_bps']-raw['even']['cost_bps']+
            (k-.20)*(raw[pol]['impact_units']-raw['even']['impact_units']),boot) for k in (0,.1,.4)}
        results['paired_differences_vs_even'][pol]=diffs
    return results

if __name__ == '__main__':
    print(json.dumps(run(),indent=2))
