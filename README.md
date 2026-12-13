# Does reacting to order flow improve execution?

**Follow-up studies**

- [Optimal fixed schedules](OPTIMIZATION.md) — A 74-vertex minimum cut solves the 24-fill scheduling problem. Python checks the reduction against 72 exhaustive searches.
- [From Nasdaq messages to a signed trade tape](itch/README.md) — A Go ITCH 5.0 decoder rebuilds the displayed book with FIFO queues and signs each execution. On seven real sessions, the detector's simulated 5% threshold flagged 5.3–23.9% of trades in four large symbols; refitting the simulator's persistence to real days brought a held-out day to 3–7% in 19 of 28 cases. The same decoder measures order-flow imbalance and queue-position fill rates.
- [How stale is too stale?](control/METHODS.md) — Adding a predictive Markov signal changes the answer. The frozen policy beats the best fixed schedule with one block of delay and loses with two. A Go Bellman solver and independent Python evaluator quantify the switch.

## Initial experiment with independent price shocks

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
