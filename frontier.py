"""Check Go min-cuts by exhaustive enumeration and evaluate the full frontier."""
import itertools
import json
import subprocess

import numpy as np

from risk import ROOT, moments


def solve(n, penalty):
    raw = subprocess.check_output([ROOT / "optimize", "-n", str(n), "-lambda", str(penalty)])
    solution = json.loads(raw)
    ticks = np.array(solution["Ticks"])
    assert np.array_equal(ticks // 4, np.arange(n))
    mean, variance = moments(ticks[None, :])
    value = float(mean[0] + penalty * variance[0])
    gap = value - solution["LowerBound"]
    assert 0 <= gap < 3e-9, gap
    return dict(ticks=ticks.tolist(), penalty=penalty, mean_bps=float(mean[0]),
                sd_bps=float(np.sqrt(variance[0])), objective=value, bound_gap=gap)


def run():
    penalties = [0, .001, .005, .01, .025, .05, .1, .25, 1]
    checks = 0
    for n in range(1, 9):
        offsets = np.array(list(itertools.product(range(4), repeat=n)))
        mean, variance = moments(4 * np.arange(n) + offsets)
        for penalty in penalties:
            expected = np.min(mean + penalty * variance)
            assert abs(solve(n, penalty)["objective"] - expected) < 3e-9
            checks += 1
    frontier = [solve(24, penalty) for penalty in penalties]
    assert np.all(np.diff([row["sd_bps"] for row in frontier]) <= 1e-10)
    return dict(feasible_schedules=4**24, exhaustive_checks=checks, frontier=frontier)


if __name__ == "__main__":
    results = run()
    (ROOT / "frontier.json").write_text(json.dumps(results, indent=2) + "\n")
    for row in results["frontier"]:
        print(row["penalty"], row["mean_bps"], row["sd_bps"], row["bound_gap"], row["ticks"])
