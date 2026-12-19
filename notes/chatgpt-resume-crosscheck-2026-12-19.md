# ChatGPT resume cross-check (2026-12-19)

## What was done
Asked ChatGPT (6.2 Sol, medium) in the chat "Resume Project Enhancement" to read the Varkot-dev repos and propose honest resume bullets plus a cut list. I supplied only the verified figures (announcement-day drop, port-exposure null, Red Sea event study) and told it to label simulation results and flag what it could not verify. One question, to save ChatGPT usage.

## Why
A second reader catches overclaiming and shows how an outsider interprets the repos. It is a check on wording, not a source of facts.

## What came back
- ChatGPT could not open port-congestion-research or retail-informed-flow (private, 404). Its bullets for the drop, the port null and the Red Sea figure therefore only repeat the numbers I gave it. They are not verified by it.
- It read order-flow-research, binance-microstructure, statarb-backtester and fourth-and-rl. I confirmed that the files it names in this repo exist (main.go, OPTIMIZATION.md, control/METHODS.md, control/evaluate.py). I did not run its commands.
- Important limitation: the README reports a simulation null. Across 5,120 simulated parent orders the adaptive schedule changed mean shortfall by -0.0012 bps against even spacing (95% interval -0.0035 to +0.0012). A bullet must say simulation and must not imply cost savings.
- Cuts it suggested: retail vs institutional identification (order-splitting does not identify traders), Wake forecasting claims, profitability claims from simulation, unverified latency or size figures, fourth-and-rl if space is short.

## Alternatives rejected
Pasting private repo contents to ChatGPT (would expose licensed-data-derived material); asking many questions (usage cost).

## Interview angle
Be ready to say: the detector and schedule work is a simulation with a null result, and that is the honest finding. Do not claim trader identification.
