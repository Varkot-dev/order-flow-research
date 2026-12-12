"""Evaluate a frozen Go policy by propagating probability mass and true impact."""
import itertools
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def solve(binary, resolution, drift=.02, stay=.75, blocks=24):
    raw = subprocess.check_output([binary, "-resolution", str(resolution),
                                   "-drift", str(drift), "-stay", str(stay), "-blocks", str(blocks)])
    return json.loads(raw)


def evaluate(policy):
    # Track mass and probability-weighted *unrounded* residual for each grid state.
    res = policy["Resolution"]
    size = 4 * res + 1
    prob = np.zeros((2, size))
    prob[:, 0] = .5
    residual = np.zeros_like(prob)
    stay = policy["Stay"]
    transition = np.array([[stay, 1-stay], [1-stay, stay]])
    impact = exposure = 0.
    for row in policy["Actions"]:
        choice = np.array(row).reshape(2, size)
        before_fill = residual * np.exp(-choice / 12)
        impact += .2 * before_fill.sum()
        exposure += ((prob[1] * choice[1]).sum() - (prob[0] * choice[0]).sum())
        # Match the Go policy's internal ceiling grid without rounding physical costs.
        dest = np.ceil(np.arange(size) * np.exp(-4/12) +
                       res * np.exp(-(4-choice)/12)).astype(int)
        after = (before_fill + prob) * np.exp(-(4-choice)/12)
        def advance(values):
            by_sign = np.stack([np.bincount(d, weights=v, minlength=size)
                                for d, v in zip(dest, values, strict=True)])
            return transition @ by_sign
        prob, residual = advance(prob), advance(after)
        assert abs(prob.sum() - 1) < 1e-12
    return .5 + impact / policy["Blocks"], exposure / policy["Blocks"]


def check_forward_pass(binary):
    """Compare state aggregation with explicit probability-weighted sign histories."""
    policy = solve(binary, 64, blocks=10)
    total = 0.
    for signs in itertools.product((-1, 1), repeat=10):
        probability = .5
        state = 0
        ticks = []
        for t, sign in enumerate(signs):
            if t:
                probability *= .75 if signs[t-1] == sign else .25
            offset = policy["Actions"][t][state + (257 if sign > 0 else 0)]
            ticks.append(4*t + offset)
            state = int(np.ceil(state*np.exp(-4/12) + 64*np.exp(-(4-offset)/12)))
        impact = sum(np.exp(-(b-a)/12) for a, b in itertools.combinations(ticks, 2))
        drift = sum(s * (t % 4) for s, t in zip(signs, ticks, strict=True))
        total += probability * (.5 + (.2*impact + .02*drift)/10)
    intercept, slope = evaluate(policy)
    error = abs(total - (intercept + .02*slope))
    assert error < 1e-12
    return error


def experiment(binary):
    static = json.loads((ROOT / "frontier.json").read_text())["frontier"][0]
    assert static["penalty"] == 0
    baseline = static["mean_bps"]
    convergence = []
    for resolution in (64, 256, 1024, 4096):
        policy = solve(binary, resolution)
        intercept, slope = evaluate(policy)
        value = intercept + slope * policy["Drift"]
        assert policy["Lower"] - 1e-12 <= value <= policy["Upper"] + 1e-12
        convergence.append(dict(grid_per_lot=resolution, lower=policy["Lower"],
                                policy_cost=value, upper=policy["Upper"],
                                max_regret_bps=value-policy["Lower"]))
    blind = solve(binary, 4096, drift=0.)
    assert blind["Lower"] <= baseline <= blind["Upper"]
    assert slope < 0
    breakeven = (intercept - baseline) / -slope
    scenarios = {}
    # A delayed Markov sign retains (2p-1)^lag of the conditional drift.
    for name, beta in [("fresh", .02), ("one_block_late", .01), ("two_blocks_late", .005),
                       ("three_blocks_late", .0025), ("no_signal", 0.), ("reversed", -.02)]:
        cost = intercept + slope * beta
        refit = solve(binary, 4096, drift=beta)
        base, sensitivity = evaluate(refit)
        refit_cost = base + sensitivity * beta
        assert refit["Lower"] - 1e-12 <= refit_cost <= refit["Upper"] + 1e-12
        scenarios[name] = dict(effective_drift_bps=beta, mean_cost_bps=cost,
                               refit_cost_bps=refit_cost, refit_lower_bound=refit["Lower"],
                               savings_vs_static_bps=baseline-cost)
    return dict(enumeration_error_bps=check_forward_pass(binary), static_bps=baseline, frozen_policy_intercept_bps=intercept,
                exposure=slope, breakeven_drift_bps_per_event=breakeven,
                convergence=convergence, scenarios=scenarios)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        executable = Path(directory) / "control"
        subprocess.run(["go", "build", "-buildvcs=false", "-o", executable, "./control"],
                       cwd=ROOT, check=True)
        result = experiment(executable)
    output = json.dumps(result, indent=2)
    Path(__file__).with_name("results.json").write_text(output + "\n")
    print(output)
