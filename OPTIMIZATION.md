# Scheduling 24 fills with a 74-vertex graph cut

Can a static schedule beat a policy that sees the order flow? Under this simulator, yes. The detector sees past signs while price innovations are independent of signs. Fixing a schedule therefore fixes the entire distribution of cost. This gives a way to benchmark adaptive execution without sampling price noise.

| Policy | Expected cost (bps) | Standard deviation (bps) |
|---|---:|---:|
| Even, second slot | 0.93126 | 2.50662 |
| Adaptive, averaged over 5,120 schedules | 0.93024 | 2.47369 |
| Reassigned across paths | 0.93024 | 2.47369 |
| Minimum mean | 0.91470 | 2.49776 |
| Static, variance penalty 0.10 per bp | 0.91765 | 2.47138 |

The 0.10 example cuts expected cost by 0.01259 bps versus adaptive and also slightly reduces volatility. It was selected after inspecting the frontier. This is a model comparison, conditional on the impact assumptions. The objective omits detectability. The [sampled results](results/comparison.json) include realized price noise and differ from the [conditional estimates](risk.json).

## Reproduce

Run the [base pipeline](README.md) first. SciPy is installed with scikit-learn. The following commands use the repository root.

```sh
go build -buildvcs=false -o optimize ./solver
OPENBLAS_NUM_THREADS=1 python risk.py
OPENBLAS_NUM_THREADS=1 python frontier.py
./optimize -n 24 -lambda 0.1
```

## Why this works

Number fills from 0 to n−1. Each block permits one fill at time tᵢ = 4i + aᵢ with offset aᵢ in {0,1,2,3}. This gives 4²⁴ = 281,474,976,710,656 feasible schedules. With arrival midprice zero, independent innovations of standard deviation 0.45 bps and unit fills, the cost moments are

- Mean = 0.5 + (0.2/n) Σᵢ<ⱼ exp(−(tⱼ−tᵢ)/12).
- Variance = (0.45/n)² Σᵢ (2(n−i)−1) tᵢ. Each pair of fill prices has covariance 0.45² min(tᵢ,tⱼ). Counting how often each ordered time is the minimum gives the coefficient.

[Python](risk.py) instead accumulates squared remaining inventory times elapsed events and updates decaying impact recursively. It checks both formulas against explicit pairwise matrices on 100,000 random schedules. Shifting every fill one tick later preserves expected impact and adds 0.2025 bps² to variance. The tail calculation integrates a Gaussian mixture over the empirical schedules. Reassignment preserves that mixture exactly because the assumed price shocks are independent.

## The graph reduction

[Go](solver/main.go) minimizes mean + λ × variance. Encode each offset with three binary indicators xᵢₖ = 1[aᵢ ≥ k]. A high-capacity arc from level k to k−1 enforces a valid prefix. There are 72 indicators plus source and sink. Variance is linear in the indicators. Each impact pair has the form f(a,b) = C exp((a−b)/12), whose mixed finite differences are negative. Expand by telescoping first and mixed differences. For each negative product −cxy, a directed edge of capacity c charges cx(1−y), then a unary adjustment subtracts cx. Source and sink edges encode the remaining signed linear terms.

Edmonds–Karp finds the minimum cut on integer capacities scaled by 10¹². Each finite capacity rounds by at most half a unit. The reported lower estimate subtracts that worst-case aggregate rounding error plus a small floating-point allowance. This is a numerical check, not a formal interval-arithmetic proof. Across nine penalties the recomputed objective was within 1.3 × 10⁻⁹ bps of the estimate. [Python](frontier.py) separately enumerates every schedule for n = 1 through 8 at each penalty, checks all 72 minima, and checks that optimal risk decreases as the penalty increases. [Inspect the full schedules](frontier.json).
