# Does a less predictable schedule hide a split order?

A paired synthetic experiment connecting hidden-order detection to execution cost. For every path, buy or sell 24 one-lot children over a 96-event horizon. Compare an evenly spaced schedule, one random placement per four-event block, and a front-loaded schedule placing 16 lots in the first half. All arms use the same parent side, background signs, price innovations and total size. The detector sees anonymous trade signs. It receives no schedule or order identifiers.

## Reproduce

Install Python 3.10+ and NumPy 1.22+. Run `python -m unittest -v` and `python study.py > results.json`. The primary seed is 20261209. To reproduce the five sensitivity runs, call study.run(seed) for seeds 41 through 45.

## Measuring early disclosure

Each simulated episode starts after 64 warm-up events. Persistent background signs include shifts in directional pressure. Child executions replace signs at selected slots with the known parent side. The observer monitors absolute signed imbalance over 24 events, with a separate 64-event sensitivity check. Calibrate a cutoff on 4,096 independent no-parent tapes using the maximum score in the first 32 events. Tied scores and strict thresholding make the achieved alarm rate conservative.

Compare the alarm probability in the first 32 events against the very same tape without injected children. The primary outcome is their difference. This fixes observation time even when schedules reach half completion at different times. A secondary outcome uses the schedule-specific window strictly before half the parent fills. The observer is evaluated in aligned windows relative to the true start. Deployment with an unknown start would require scanning and recalibration.

## Measuring implementation shortfall

Midprices have independent zero-mean Gaussian innovations (0.45 bps per event). A fill pays its signed price move from arrival, a fixed 0.5 bps half-spread and 0.20 bps per unit of residual prior same-parent impact. Each prior child contributes an exponentially decaying unit with a 12-event decay constant. These are illustrative parameters. Price paths and other traders do not respond to the observer's alerts. The model measures cost and detectability together, without claiming a monetary cost caused by detection.

## Findings

For the main run, 5,120 independent parent episodes are grouped into 160 equally sized batches. All intervals in results.json use the same 2,000 paired batch bootstrap draws. They capture Monte Carlo variability conditional on the calibration sample and model. Probability fields are fractions. Summary triples are estimate, lower and upper 95% bounds.

| Schedule | Raw alert by event 32 | Same-window placebo | Excess alert rate | Mean shortfall | Shortfall SD |
|---|---:|---:|---:|---:|---:|
| Even | 7.64% | 4.80% | 2.83 pp | 0.955 bps | 2.515 bps |
| Jittered | 7.60% | 4.80% | 2.79 pp | 0.960 bps | 2.535 bps |
| Front-loaded | 10.33% | 4.80% | 5.53 pp | 0.999 bps | 2.228 bps |

Front-loading raised excess alarms by 2.70 percentage points (95% interval 1.93 to 3.42) and mean cost by 0.043 bps (0.032 to 0.054). Jitter versus even changed excess alarms by -0.04 percentage points (-0.66 to +0.59). The five additional seeds retained front-loading's higher fixed-window alert rate under both detector windows. At zero impact the mean cost difference between front-loaded and even was -0.001 bps with an interval spanning zero. The cost premium depends on the assumed impact model.

## Historical extension

Select and freeze the observer on earlier Binance sessions. Inject matched parent schedules into complete unseen sessions, score alerts continuously, and report excess alerts per symbol-hour as well as paired detection before half-volume. Fit impact on disjoint dates. Retain a timing-sensitive detector alongside signed imbalance: jitter could defeat a periodicity detector even if it does little against a sign-only observer.
