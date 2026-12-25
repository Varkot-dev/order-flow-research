# Portfolio pass: what changed and why

Written 2026-12-25 for Varshith to study and defend in interviews.

## What I did
New README front page (question, why, results table, two figures, architecture sketch, limitations, repo map) above the existing technical sections, a figure script reading only saved JSON, and CI running the Go and Python tests.

## Choices
* **Every figure and number is labeled simulation.** The repo's own rules say order-splitting patterns do not identify retail or institutional traders; the README says so in the second paragraph.
* **Study 1 is shown as a null.** The adaptive policy's interval on cost (-0.0035 to +0.0012 bps) straddles zero, and the placebo that breaks the link between schedule and tape reproduces most of the tail-cost reduction. That honesty is more credible than a headline.
* **The stale-signal figure plots frozen against re-optimized policy and the fixed-schedule line**, so the break-even between one and two blocks of delay is visible. My first title overstated it ("only while fresh"); the data show the frozen policy still wins at one block, so the title was corrected.
* **No reinforcement learning is claimed.** `control/` is dynamic programming on a known model.

## Interview Q&A
* *What does the minimum cut give you?* The exact best fixed schedule among 2.8 x 10^14 candidates, verified against 72 brute-force searches, so adaptive policies have a true benchmark.
* *When does reacting to a signal stop paying?* When delay shrinks the effective drift below 0.0083 bps per event: one block of delay is fine, two is not.
