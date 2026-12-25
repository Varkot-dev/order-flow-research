# Order Flow and Execution Lab

**Can you spot a split parent order in the trade tape, and does reacting to what you see lower execution cost?**

![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![Go 1.22+](https://img.shields.io/badge/go-1.22%2B-00ADD8?logo=go&logoColor=white)
[![CI](https://github.com/Varkot-dev/order-flow-research/actions/workflows/ci.yml/badge.svg)](https://github.com/Varkot-dev/order-flow-research/actions/workflows/ci.yml)
![Data: simulation only](https://img.shields.io/badge/data-simulation%20only-orange)
![Reproducible](https://img.shields.io/badge/results-reproducible%20from%20seed-2a6fbb)

A research codebase that connects two questions about large orders executed in many small pieces.

1. **Detection.** When a parent order is split into child trades, what evidence of persistent buying or selling survives in the sequence of trade signs?
2. **Execution.** Given that a detector exists, how should a schedule be chosen, and how stale can a signal get before acting on it costs money?

Everything here runs on a simulator with stated assumptions. **All numbers are simulation results, not market evidence**, and nothing identifies who a trader is. Order-splitting patterns alone do not identify retail or institutional traders.

## Why this exists

Large traders slice orders to limit price impact, and other participants try to infer the hidden order from the tape. Both sides of that game reduce to measurable quantities: how detectable is a schedule, and what does the schedule cost? This project builds the full loop (detector, replay engine, cost model, exact schedule optimizer, stale-signal control problem) so each claim can be checked against an exact or brute-force answer.

## Key results (all simulated)

| Question | Answer | Where |
|---|---|---|
| Can a detector rank active parent-order event times? | Moderately. Held-out ROC AUC 0.670 for the logistic model against 0.635 for a single 24-trade imbalance rule. At the 95th-percentile background threshold it recalls 22.9% of active event times. | [detector](detector/README.md) |
| Does a policy that reacts to the detector lower cost? | **No clear effect.** Adaptive minus even spacing: -0.0012 bps (95% interval -0.0035 to +0.0012); early alerts +0.14 percentage points (-0.63 to +0.94). | [Study 1](#study-1-in-detail-an-adaptive-policy-under-independent-price-shocks) |
| Does front-loading a schedule reveal the order? | Yes, in this model. Front-loading raised excess alarms by 2.70 percentage points (1.93 to 3.42) and mean cost by 0.043 bps (0.032 to 0.054). Jitter versus even: no change. | [execution](execution/README.md) |
| What is the best fixed schedule? | Solved exactly. A 74-vertex minimum cut finds the optimum among 2.8 x 10^14 feasible schedules, checked against 72 exhaustive searches. | [OPTIMIZATION.md](OPTIMIZATION.md) |
| How stale can a signal get? | A frozen signal-following policy beats the best fixed schedule with one block of delay and loses with two. Break-even drift is 0.0083 bps per event. | [control](control/METHODS.md) |

![Adaptive minus even spacing](docs/figures/adaptive_vs_even.png)

*Study 1 is a null result and is reported as one: the confidence intervals straddle zero on both measures.*

![Stale signal](docs/figures/stale_signal.png)

*Frozen means the policy is optimized for a fresh signal and not updated. Re-optimized means the policy knows the decayed drift. Expected shortfall in basis points, from `control/results.json`.*

## Architecture

```
 synthetic tapes ──► detector/ (Python, logistic on rolling imbalance)
                         │  exports weights + threshold (results/model.json)
                         ▼
                   main.go  (Go replay engine, 64-sign ring buffer, 29 ns per update)
                         │  fill ticks
                         ▼
 execution/  paired cost comparison (even, jittered, front-loaded, adaptive)
 solver/     exact min-cut for fixed schedules      ──► OPTIMIZATION.md
 control/    Bellman solver for stale signals       ──► control/METHODS.md
```

## Repository map

| Path | What it holds |
|---|---|
| `detector/` | Split-order detector, features, evaluation, tests |
| `execution/` | Disclosure versus shortfall study across schedules |
| `research.py`, `main.go` | End-to-end pipeline: fit in Python, replay in Go, compare policies |
| `solver/`, `risk.py`, `frontier.py` | Graph-cut scheduling and the cost-variance frontier |
| `control/` | Dynamic programming for a decaying directional signal |
| `results/`, `*.json` | Saved outputs that the READMEs quote |
| `scripts/make_figures.py` | Rebuilds the figures above from saved JSON |
| `docs/figures/` | README figures |
| `notes/` | Learning notes: methods, choices, rejected alternatives |

## Limitations

* Simulation only. Price innovations are independent of trade signs and other traders do not react, so measured detectability says nothing about real markets until the generator is replaced by replayed tape.
* Single primary seed for the detector; the execution study adds five sensitivity seeds.
* No reinforcement learning is trained here. The control study is dynamic programming on a known model, which is a different thing.
* Cost parameters (0.5 bps half-spread, 0.2 bps impact per lot, 12-event decay) are illustrative.

## Reproduce

```sh
python -m pip install -r requirements.txt
go test ./...
python -m unittest discover -s detector
python -m unittest discover -s execution
go build -buildvcs=false -o replay .
OPENBLAS_NUM_THREADS=1 python research.py
python scripts/make_figures.py            # needs matplotlib
```

The pinned environment is Python 3.13 with numpy 2.3.5 and scikit-learn 1.8.0, and Go 1.24; every saved JSON was reproduced exactly there. CI runs the test suites on each push.

## Follow-up studies

- [Optimal fixed schedules](OPTIMIZATION.md) — A 74-vertex minimum cut solves the 24-fill scheduling problem. Python checks the reduction against 72 exhaustive searches.
- [How stale is too stale?](control/METHODS.md) — Adding a predictive Markov signal changes the answer. The frozen policy beats the best fixed schedule with one block of delay and loses with two. A Go Bellman solver and independent Python evaluator quantify the switch.

---

## Study 1 in detail: an adaptive policy under independent price shocks

A Python research pipeline trains a split-order detector. A Go replay engine uses its last score to decide when to place the next child order. Python then compares transaction costs and early detection on paired synthetic tapes.

**Finding.** Across 5,120 simulated parent orders, the adaptive policy changed mean shortfall by −0.0012 basis points relative to even spacing (95% interval −0.0035 to +0.0012). Early alerts moved by +0.14 percentage points (−0.63 to +0.94). Neither measure shows a clear improvement.

| Policy | Early alert | Mean cost, bps | Mean of worst 5%, bps |
|---|---:|---:|---:|
| Even | 8.48% | 0.909 | 6.099 |
| Adaptive | 8.61% | 0.908 | 6.024 |
| Reassigned adaptive schedules | 8.52% | 0.907 | 6.030 |

The last row preserves the entire distribution of adaptive fill times while breaking their link to the tape that generated them. It reproduces most of the apparent reduction in tail cost. Tail estimates are descriptive. [Full output](results/comparison.json)

## Reproduce locally

Use Go 1.22+ and Python 3.12 on Linux or macOS. No market credentials or external data required.

```sh
python -m pip install -r requirements.txt
go test ./...
python -m unittest discover -s detector
python -m unittest discover -s execution
go build -buildvcs=false -o replay .
OPENBLAS_NUM_THREADS=1 python research.py
go test -bench Observe -benchmem -count=3
```

## From a fitted model to a decision

1. [Python](research.py) fits standardized logistic regression on 32 synthetic days. It folds the scale and centering parameters into three weights and an intercept, then exports [JSON](results/model.json). The 95th percentile of scores on 12 background days sets the decision threshold.
2. [Go](main.go) maintains a 64-sign circular buffer and three running sums. Each update uses constant memory and work. A new request resets the state. On 24 unseen bursty days, all 98,304 probabilities matched scikit-learn within 3.34 × 10⁻¹⁶ absolute error. The [microbenchmark](results/benchmark.txt) measured 29.35–29.42 ns/update with zero heap allocations per update on one Xeon host. This excludes JSON, transport and execution logic.
3. Following 64 warm-up signs, each policy fills one lot per four events for 24 blocks. Even spacing uses the second slot. Adaptive execution takes the first slot where the previous score is below threshold or forces the last slot. The current sign enters the buffer only after the decision. The [tests](main_test.go) cover wraparound, input validation, deadlines and future perturbations.
4. An independent rule checks absolute 24-trade imbalance over the first 32 events, using a strict cutoff calibrated on 4,096 background paths. Cost is signed movement from arrival plus 0.5 bps half-spread and 0.2 bps per residual lot of exponentially decaying impact (12-event time constant). Prices follow independent Gaussian increments with 0.45 bps standard deviation. Prices and other participants do not react to alerts.
5. For the placebo, rotate schedules by one parent within each batch of 32. Resample the 160 complete batches 2,000 times to retain paired dependence. Intervals condition on the fitted model and calibration draws. Every row is simulated. Trader identity and live profitability are outside the experiment.

## Replay your own signs

The CLI reads one JSON object per line and returns post-event probabilities and zero-based fill ticks relative to the end of warm-up. Use +1 for buyer-initiated trades and −1 for seller-initiated trades. Each line is an independent path, limited to 16 MiB.

```sh
echo '{"Policy":"score","Signs":[1,1,-1,1]}' | ./replay results/model.json
```

For `even` or `adaptive`, include `Side` (+1 or −1) and exactly 160 signs. For the underlying experiments see [parent detection](detector/README.md) and [schedule disclosure](execution/README.md).
