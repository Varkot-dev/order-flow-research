# From Nasdaq messages to a signed trade tape

The detector and execution studies use simulated trade signs. This package builds the same input from a real Nasdaq TotalView-ITCH 5.0 session: decode the binary feed, rebuild the displayed order book with a FIFO queue at every price, sign each execution by the side of the resting order, and pass the tape to the existing [replay](../main.go) binary.

**Finding.** On seven Nasdaq sessions from January 2019 to January 2020, a threshold set to flag 5% of simulated background flagged 5.3–23.9% of real trades in four large symbols. Real trade signs are more persistent than the simulator assumes, mostly at short lags, and shuffling each day's signs removes almost every alert. Refitting the existing simulator's two persistence parameters to real days fixes most of the gap: a threshold set on the refitted simulation lands between 3% and 7% on 19 of 28 held-out symbol-days, as often as a threshold set directly on the other real days (18 of 28) and far more often than the frozen one (4 of 28).

## Seven real sessions

Regular hours only, Nasdaq executions only. A trade is one or more displayed fills with the same timestamp and sign. Full output per day: [2019-01-30](../results/itch_tapes_2019-01-30.json), [03-27](../results/itch_tapes_2019-03-27.json), [07-30](../results/itch_tapes_2019-07-30.json), [08-30](../results/itch_tapes_2019-08-30.json), [10-30](../results/itch_tapes_2019-10-30.json), [12-30](../results/itch_tapes.json), [2020-01-30](../results/itch_tapes_2020-01-30.json).

| Alert rate after 64-trade warm-up | 19-01-30 | 03-27 | 07-30 | 08-30 | 10-30 | 12-30 | 20-01-30 |
|---|---:|---:|---:|---:|---:|---:|---:|
| AAPL | 19.9% | 12.3% | 21.3% | 23.8% | 23.9% | 20.9% | 23.5% |
| MSFT | 14.1% | 5.7% | 14.8% | 14.9% | 8.3% | 11.6% | 19.4% |
| INTC | 13.3% | 6.6% | 13.4% | 23.7% | 13.0% | 10.7% | 6.0% |
| SPY | 7.3% | 5.3% | 14.0% | 11.2% | 9.8% | 12.3% | 11.8% |
| Same signs shuffled, range over symbols | 0.2–0.3% | 0.1–0.7% | 0.0–2.6% | 0.3–4.3% | 0.2–0.8% | 0.1–0.3% | 0.1–0.7% |

On 12 fresh days of simulated background the alert rate is 4.4%, with sign autocorrelation 0.207 at lag 1 and 0.029 at lag 8. Real tapes have 0.24–0.55 at lag 1 and 0.010–0.106 at lag 8; 7 of the 28 symbol-days fall below the simulator at lag 8, so the gap is a short-lag one. The shuffled rate is highest where the day's buy share is furthest from one half (58.2% of AAPL trades were buyer-initiated on 07-30 and 40.4% on 08-30).

The simulated rate sits below the nominal 5% for two reasons of similar size: the threshold was set over every position, including the warm-up (calibration draws give 4.91% over all positions and 4.70% after the warm-up), and fresh days give 4.41% after the warm-up. Without labels for real parent orders, the alerts on real tapes cannot be scored as hits or false alarms. They measure how far the simulated background is from real flow.

December 30 in more detail ([full output](../results/itch_tapes.json)):

| | AAPL | MSFT | INTC | SPY |
|---|---:|---:|---:|---:|
| Trades | 40,120 | 19,086 | 8,343 | 23,851 |
| Trades with more than one fill | 28.2% | 36.9% | 44.4% | 34.4% |
| Hidden share of executed volume | 11.5% | 15.5% | 16.2% | 14.9% |
| Sign autocorrelation, lag 1 | 0.552 | 0.342 | 0.456 | 0.342 |
| Sign autocorrelation, lag 8 | 0.068 | 0.057 | 0.025 | 0.047 |

## Setting the threshold on real flow

Each source below sets a symbol's threshold at the 95th percentile of post-warm-up scores, then applies it to a held-out real day of the same symbol. 28 held-out symbol-days.

| Threshold source | Held-out alert rate, median (range) | Days in 3–7% | Mean distance from 5% |
|---|---:|---:|---:|
| Frozen model (simulated background) | 13.2% (5.3–23.9%) | 4 | 9.0 pp |
| Existing simulator, unchanged | 13.9% (5.9–25.0%) | 3 | 9.7 pp |
| **Existing simulator refitted to the other six days (simulated)** | **5.1% (1.2–16.1%)** | **19** | **2.0 pp** |
| Order-splitting simulator, Pareto runs, refitted (simulated) | 3.8% (0.4–10.7%) | 15 | 2.3 pp |
| Order-splitting simulator, geometric runs, refitted (simulated) | 10.0% (3.2–20.9%) | 7 | 5.0 pp |
| The other six real days, pooled | 5.2% (1.1–14.5%) | 18 | 2.1 pp |

* [calibrate.py](calibrate.py) refits by simulated minimum distance on the sign autocorrelation at lags 1–64 and matches each day's buy share ([output](../results/itch_calibration.json)). The existing simulator is a repeat probability plus a drift regime over 64-trade blocks; refitted per symbol the repeat probability rises from 0.18 to 0.28–0.31 for SPY and 0.44–0.47 for AAPL, and the drift from 0.09 to 0.09–0.15. The order-splitting families fit the autocorrelation as closely but set worse thresholds: matching autocorrelation does not pin down the upper tail of the detector's score.
* [transfer.py](transfer.py) gives the real-day rows ([one day to another](../results/itch_transfer.json), [leave one day out](../results/itch_lodo.json)). A single calibration day lands in 3–7% for 29 of 42 day pairs in AAPL, 21 in SPY, 13 in MSFT and 9 in INTC. Mean distance from 5% falls from 3.0 pp with one calibration day to 2.1 pp with six. One threshold shared across symbols does not improve with more days, because AAPL needs about 0.68 and SPY about 0.54.
* No source holds every day. INTC on August 30, 2019 flags 14.5% under the real-day threshold and 16.1% under the refitted simulator.

## When during the day

[intraday.py](intraday.py) scores each full tape once and cuts it into 30-minute bins ([output](../results/itch_intraday.json)). Every bin of every symbol alerts above the simulated 4.4%. Averaged over the seven days, AAPL alerts most in the first half hour (28.8%), MSFT at both ends (16.9% and 17.0%), and INTC (19.4%) and SPY (12.1%) in the last half hour. Shuffling signs within each bin removes nearly all of it, so the excess comes from ordering inside the bin rather than from a bin's buy imbalance. Busier bins alert somewhat more (Spearman 0.24 on average within a symbol-day), partly because both activity and alerts are U-shaped over the day.

## Synthetic parents in real tapes (simulation)

[inject.py](inject.py) draws parent orders exactly as the simulator does, one per 256-trade block with probability 0.75, and overwrites the real signs where their children trade. Each injected tape is scored against the same tape untouched. Eight replicates per schedule, December 30 only ([output](../results/itch_injection.json)).

* Telling active from inactive trades: average precision 0.28–0.42 against a prevalence of 0.25–0.27, ROC AUC 0.54–0.67. Front-loaded parents are the easiest to separate in every symbol.
* The frozen threshold flags 23–33% of parent trades but also 21% of untouched AAPL trades. For AAPL, an alert within a parent's first 32 trades (52–54% of parents) is about as common as an alert at the same positions in the untouched tape (45–56%). For the other three symbols the parent adds a modest margin (40–53% against 25–50%).

Injected children replace trades that happened; they add no volume and the rest of the tape does not react. These are simulated parents on a real background, not detected real parents.

## Even against adaptive schedules (simulated prices)

[schedules.py](schedules.py) cuts each December 30 tape into non-overlapping 160-trade windows and runs both policies in the [replay](../main.go) binary for a buy and a sell parent of 24 children over 96 trades. Even trades on the second trade of every four-trade block. Adaptive trades at the first position in a block where the previous detector score is below the threshold, and on the block's last trade if there is none. Signs are real; prices are simulated, and every policy in a window sees the same price path ([output](../results/itch_schedules.json)).

| 570 windows, 95% window bootstrap | Even | Adaptive | Adaptive minus even |
|---|---:|---:|---:|
| Simulated cost, bps | 0.933 | 0.935 | +0.002 [−0.004, +0.008] |
| Expected cost, bps | 0.931 | 0.931 | −0.0001 [−0.0006, +0.0004] |
| Detector alert within first 32 trades | 37.0% | 37.5% | +0.5 pp [−1.0, +2.0] |

With no parent the same windows alert 38.4% of the time. Waiting on the detector changes neither cost nor detection on these tapes: the real background already sits above the threshold so often that a child's own footprint barely moves it.

## Order-flow imbalance at the touch

[itchquotes](../cmd/itchquotes/main.go) writes every change in the displayed best bid and ask, and [ofi.py](ofi.py) computes order-flow imbalance as in Cont, Kukanov and Stoikov (2014), scaled by depth ([output](../results/itch_ofi.json)). Every regression is fitted on six days and scored on the seventh. Nasdaq's book only, not the national best bid and offer.

* Over the same interval, imbalance accounts for most of the mid-price move: out-of-sample R² of 0.67–0.85 over 1- and 10-second intervals and 100-update intervals, except SPY at 10 seconds (0.52).
* It barely forecasts the next interval. Over clock intervals, R² is at most 0.002 and the sign of the next non-zero move is right 50–60% of the time, close to the baselines. Over the next 10 quote updates it does better than a lagged mid change: R² 0.024–0.029 and a sign hit rate of 58–70%, against 50% for the training-days mean.

## Queue position and fills

[itchqueue](../cmd/itchqueue/main.go) follows every displayed order that joins the book during regular hours to its end: filled, partly filled then cancelled, cancelled, or still open at the close. It records the shares queued ahead when it joined. [queue_study.py](queue_study.py) measures fill rates and fits a logistic model on six days for orders joining at the best price, scored on the seventh ([output](../results/itch_queue.json)). 390,000–2.5 million joins per symbol-day.

* Only 3–10% of displayed orders execute at all; most are cancelled. Orders that improve the best price fill most (7–35% across symbol-days), then orders at the best (4–20%), one tick behind (1–11%), and deeper (0.5–4%).
* For orders joining at the best, the queue ahead matters in INTC and SPY, where queues are long relative to trade size: INTC fills 12–24% of the time with 1–100 shares ahead and 1–4% with 2,001–10,000. In AAPL the fill rate barely changes with queue ahead (4–21% in every bucket).
* Held-out ROC AUC is 0.55–0.69 by symbol (median over days). Adding the order's own size to queue ahead helps only in SPY (0.69 against 0.61).
* Fill rates mix queue priority with traders' own cancel decisions, so they are not the fill probability of an order left resting. Hidden orders and other venues are invisible, and orders still open at the close are excluded.

## Checking the reconstruction

On all seven days and four symbols, every order that rested during the day was gone when Nasdaq's end-of-messages event arrived, no message referenced an unknown order, and no add or replace left the book crossed. Of 'E' executions at the order's displayed price, 96.9–100% filled the order at the head of its price queue, as price-time priority predicts. 'C' executions at another price, which include the opening and closing crosses, filled the head order 0–85% of the time; nothing requires them to. Both shares count every execution in the symbol, inside and outside regular hours. In a probe of December 30 through 9:44 a.m., 90% of the head orders skipped by a fill away from the head were themselves filled in the same nanosecond: one sweep reported out of strict queue order. That probe is not saved in this repository. Re-streaming four of the days with the optimised decoder reproduced every trade tape byte for byte.

Decoding and updating the book took 104–109 ns per message, with 140 allocations per 100,000 messages, for one goroutine with GOMAXPROCS 4 in a [synthetic benchmark](../results/itch_benchmark.txt). A deep book of 1,000 levels per side, where every execution empties the best level's head, takes 134–141 ns per message. The decoder reads frames in place from its buffer and interns symbols; the book reuses removed orders and emptied levels and keeps each side's prices in a sorted slice, so finding the next best price after a level empties is a binary search rather than a scan.

## Reproduce

Nasdaq publishes sample sessions at `https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/`, named `MMDDYYYY.NASDAQ_ITCH50.gz` and 3.5–5.6 GB each. The seven used here are 01302019, 03272019, 07302019, 08302019, 10302019, 12302019 and 01302020. A session streams through the decoders without being written to disk. Each tool refuses a file that ends before Nasdaq's end-of-messages event (pass `-partial` to accept one), and the Python studies refuse an incomplete summary, so a download cut off midway fails rather than producing a short tape.

```sh
go build -buildvcs=false -o replay .
for c in itchsigns itchquotes itchqueue; do go build -buildvcs=false -o $c ./cmd/$c; done
```

For each session, one download feeds all three tools for the four symbols ([stream.sh](stream.sh)):

```sh
itch/stream.sh 12302019 tapes/12302019
```

`pipefail` catches the AAPL reader and the download but not the readers in process substitutions, so the script also requires all twelve summaries; every study stops on a missing or incomplete one as well. Then, from the repository root, with `DAYS` holding one `--day DATE=tapes/MMDDYYYY` per session:

```sh
export OPENBLAS_NUM_THREADS=1
python itch/study.py --tapes tapes/12302019 --date 2019-12-30 AAPL MSFT INTC SPY        # results/itch_tapes.json
python itch/study.py --tapes tapes/07302019 --date 2019-07-30 --out results/itch_tapes_2019-07-30.json AAPL MSFT INTC SPY
python itch/transfer.py $DAYS AAPL MSFT INTC SPY
python itch/transfer.py --lodo $DAYS AAPL MSFT INTC SPY
python itch/calibrate.py --jobs 4 $DAYS AAPL MSFT INTC SPY
python itch/intraday.py $DAYS AAPL MSFT INTC SPY
python itch/ofi.py $DAYS AAPL MSFT INTC SPY
python itch/queue_study.py $DAYS AAPL MSFT INTC SPY
python itch/inject.py --tapes tapes/12302019 --date 2019-12-30 AAPL MSFT INTC SPY
python itch/schedules.py --tapes tapes/12302019 --date 2019-12-30 AAPL MSFT INTC SPY
go test ./...
python -m unittest discover -s itch
go test -bench 'DecodeApply|DeepBook' -benchmem -run '^$' ./itch
```

Repeat the second line for each other day. To score one symbol directly: `./itchsigns -symbol AAPL file.gz | ./replay results/model.json`.

## How the tape is built

1. [decode.go](decode.go) reads 2-byte length-prefixed frames. It parses ten message types: system events and the stock directory (S, R), the messages that change the displayed book (A, F, E, C, X, D, U) and hidden executions (P). It rejects a parsed type with the wrong length and counts every other type as skipped, including cross trades (Q) and broken trades (B).
2. [book.go](book.go) keeps a doubly linked FIFO queue per price level. Partial cancels and executions keep an order's place; a replace sends the new order to the back. Every execution reports the displayed shares and orders queued ahead of the filled order, measured before the fill.
3. A fill against a resting sell is buyer-initiated (+1); a fill against a resting buy is seller-initiated (−1). [itchsigns](../cmd/itchsigns/main.go) keeps printable executions between the start ('Q') and end ('M') of regular hours and merges consecutive fills that share a nanosecond timestamp and sign, the footprint of one marketable order sweeping several resting orders.
4. [study.py](study.py) scores each tape with the frozen model in [results/model.json](../results/model.json), whose threshold was set at the 95th percentile of simulated background scores. It compares the alert rate and sign autocorrelation with fresh simulated background days and with the same real signs in shuffled order.

The [tests](itch_test.go) check the book against a naive reference that stores live orders in priority order, over 5,000 random operations on two instruments, including executions away from the head of the queue. They also check the byte layouts of R, A, C, U and P against offsets written out by hand from the specification, round-trip every parsed type, and fuzz the reader.

## Boundaries

* Hidden ('P') executions are excluded because Nasdaq does not reliably populate their side. Opening and closing cross volume arrives as non-printable executions plus cross messages and is also excluded.
* Two different aggressive orders with the same sign in the same nanosecond merge into one trade. Merging by timestamp is a heuristic, not an order identifier.
* Nasdaq is one venue. Trades on other exchanges and off-exchange are absent, so the tape is a partial view of each stock's order flow.
* A file that starts mid-session leaves earlier orders unknown. Messages that reference them are counted as orphans; a replace of an unknown order also orphans its replacement.
* `Crossed` counts book updates made while best bid ≥ best ask, not distinct episodes.
* Broken trades ('B') are skipped, so a trade Nasdaq later broke stays on the tape.
* Sign alone does not identify who traded. Nothing here labels retail, institutional or algorithmic flow.
