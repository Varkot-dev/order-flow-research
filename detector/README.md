# Detecting split orders in anonymous trade flow

When a trader executes a parent order in small same-side trades, can a detector tell when the order is active? This baseline makes a prediction after each observed trade using only the last 8, 24 and 64 signs. The target is whether an injected schedule is active at that event, including the ordinary trades interspersed between its children. Trader identities are unobserved.

## Reproduce

With Python 3.11 or later in an environment compatible with the pinned packages, run:

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python experiment.py --seed 42 --out results.json
```

## Experiment

Each artificial day contains 4,096 events. Background flow has both persistent signs and slowly varying buy pressure. Each active schedule replaces some background signs with the parent side. Episodes differ in participation, duration, start time and side. Training uses uniform and front-loaded schedules over 32 days. Twelve separate days set a score threshold at the 95th percentile of scores on background-only flow. Model inputs are absolute rolling sign imbalances. The baseline ranks by the 24-event imbalance alone.

Two test sets each contain 24 fresh days (98,304 events). The second uses a bursty periodic schedule absent from training. Each day has a paired counterfactual in which injections are removed but all underlying background events and latent episode windows remain fixed.

| Test population | Active share | Single-window AP | Logistic AP | Logistic ROC AUC | Recall at threshold | Background-only flag rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar schedules, new days | 25.0% | 0.387 | 0.449 | 0.670 | 22.9% | 4.30% |
| Unseen bursty schedule | 25.6% | 0.350 | 0.404 | 0.639 | 21.1% | 4.92% |

AP denotes average precision. Ranking background-only scores against the original active-window labels gives ROC AUC of 0.488 and 0.493 respectively. At the chosen alert threshold the detector misses almost four in five active event times on the unseen schedule. An event-time false flag fraction does not give the number of distinct alerts per hour.

## How often did the detector catch an order early?

For each parent, count one hit if the score crossed the frozen threshold after release and before half its unit-sized child fills had executed. A score at exactly half volume is too late. The counterfactual uses the very same event windows and deadlines; a chance alert anywhere in a long window can score a hit. The injected child mask is used only to evaluate this deadline.

| Test set | Early hits, logistic | Matched no-parent alerts | Early hits, 24-trade rule | Matched no-parent alerts |
| --- | ---: | ---: | ---: | ---: |
| Familiar schedules | 104/279 (37.3%) | 54/279 (19.4%) | 152/279 (54.5%) | 77/279 (27.6%) |
| Unseen bursty schedule | 106/284 (37.3%) | 71/284 (25.0%) | 145/284 (51.1%) | 84/284 (29.6%) |

The logistic model ranks individual events better, yet the simple rule caught more episodes early and raised more matched background alerts. Each threshold targets the validation background's 95th percentile independently. Score ties and distribution shifts yield different realized false-flag rates: 4.92% for logistic versus 5.74% for the rule on the bursty test's background tape. In the mixed bursty tape, 6.42% of truly inactive event times triggered logistic alerts, including residual imbalance after the parent finished. These metrics answer different operational questions.

## Boundaries and next experiment

The signal is a directional imbalance created by the intervention. News-driven trading, herding, or many independent traders sharing a signal could produce similar observations. The generator uses fixed-length day blocks, one parent at a time, unit-event observations, and no price response. Results measure discrimination within this simulator and one random seed. They supply no evidence about particular real traders or profitability. Historical replay with synthetic injections would preserve real background dependence; a paired evaluation by day could then measure the generalization gap.
