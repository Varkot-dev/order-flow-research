# When does acting on a stale signal cost money?

In the [original model](../OPTIMIZATION.md), prices moved independently of trade signs. This experiment gives the trader a directional signal with known decay and asks how much delay a fixed policy tolerates. All values are synthetic expected implementation shortfalls in basis points. The signal is an assumed Markov process, separate from the logistic order detector.

| Signal | Effective drift per event | Frozen policy | Reoptimized for known drift |
|---|---:|---:|---:|
| Fresh | 0.0200 | 0.90175 | 0.90175 |
| One block late | 0.0100 | 0.91286 | 0.91105 |
| Two blocks late | 0.0050 | 0.91842 | 0.91373 |
| Three blocks late | 0.0025 | 0.92120 | 0.91445 |
| No predictive content | 0 | 0.92398 | 0.91470 |
| Reversed | −0.0200 | 0.94622 | 0.90175 |

The minimum-mean static schedule costs **0.91470 bps**. After two blocks the frozen policy loses 0.00373 bps relative to static. Reoptimizing for the diminished signal saves 0.00096 bps relative to static. Knowing the drift in advance makes the last column an idealized comparison. The gap is small and depends on the model.

## Derivation

Each of 24 blocks has four slots. At block start a trader sees a sign s aligned with the order side, chooses offset a in {0,1,2,3} and executes one unit. The stationary sign starts equally likely positive or negative and persists with probability p = 0.75. Each event in the block has conditional expected signed price change βs. Independent zero-mean noise drops out of expected cost. The trader observes only the sign stream and own fills. The expected block-start price relative to arrival vanishes because every block always receives one fill and signs are symmetric.

Let x be residual impact in lots at block start. A fill sees x exp(−a/12) lots and adds one. The next state is x′ = x exp(−4/12) + exp(−(4−a)/12). The [Go solver](main.go) works backward from zero terminal value using

    V(t,x,s) = min over a of
        0.2 x exp(−a/12) + β s a
        + p V(t+1,x′,s) + (1−p) V(t+1,x′,−s).

Average over initial signs, divide by 24 and add 0.5 bps half-spread. The value is increasing in x by induction. Rounding each transition down and up therefore brackets the continuous optimum. Four lots is an invariant upper bound even with upward rounding at the coarsest supported grid. The executable policy tracks its own upward-rounded state. [Python](evaluate.py) propagates probability and the probability-weighted physical residual separately. Linear state transitions and costs make these sufficient for evaluating that policy without simulating prices.

## Delay and the break-even point

With a stationary sign history extending before release, a delay of d blocks preserves the observed transition law and shrinks effective drift by (2p−1)ᵈ. The frozen policy's cost is affine in effective drift, 0.92398388 − 1.11189082 β. Equating this with the static benchmark gives **0.0083503 bps per event**. A delay of one block retains enough signal. Two blocks fall below break-even. Block counts represent event time and have no assumed wall-clock equivalent.

## Checks and reproduction

From the repository root with Go 1.22+, Python 3.12 and NumPy installed, run

    go test ./...
    python control/evaluate.py

The [Go tests](main_test.go) compare both bounds at three resolutions against 80 exact small Bellman trees. Python checks the forward calculation against all 1,024 sign sequences at a ten-block horizon. The mismatch was 3.33 × 10⁻¹⁶ bps. At 4,096 grid points per lot the fresh policy's expected cost was within 0.000065 bps of the lower bound. This measures numerical optimization error conditional on the model. [Full results](results.json) include the zero-drift cross-check against the [static graph cut](../frontier.json).
