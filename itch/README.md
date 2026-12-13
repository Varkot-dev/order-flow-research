# From Nasdaq messages to a signed trade tape

The detector and execution studies use simulated trade signs. This package builds the same input from a real Nasdaq TotalView-ITCH 5.0 session: decode the binary feed, rebuild the displayed order book with a FIFO queue at every price, sign each execution by the side of the resting order, and pass the tape to the existing [replay](../main.go) binary.

**Finding.** On four Nasdaq sessions in 2019, a threshold set to flag 5% of simulated background flagged 8.3–23.9% of real trades in four large symbols. Real trade signs are more persistent than the simulator assumes, mostly at short lags. Shuffling each day's signs removes almost every alert, so the excess comes from ordering rather than from the day's buy share. Refitting the threshold on one real day of the same symbol gives anywhere from 0.8% to 14.7% on another day, so a false-alarm rate does not carry over from simulation or, for three of the four symbols, from one real day to the next.

## Four real sessions

Regular hours only, Nasdaq executions only. A trade is one or more displayed fills with the same timestamp and sign. Days are July 30, August 30, October 30 and December 30, 2019. Full output: [07-30](../results/itch_tapes_2019-07-30.json), [08-30](../results/itch_tapes_2019-08-30.json), [10-30](../results/itch_tapes_2019-10-30.json), [12-30](../results/itch_tapes.json).

| Alert rate after 64-trade warm-up | 07-30 | 08-30 | 10-30 | 12-30 |
|---|---:|---:|---:|---:|
| AAPL | 21.3% | 23.8% | 23.9% | 20.9% |
| MSFT | 14.8% | 14.9% | 8.3% | 11.6% |
| INTC | 13.4% | 23.7% | 13.0% | 10.7% |
| SPY | 14.0% | 11.2% | 9.8% | 12.3% |
| Same signs shuffled, range over symbols | 0.0–2.6% | 0.3–4.3% | 0.2–0.8% | 0.1–0.3% |

On 12 fresh days of simulated background the alert rate is 4.4%, with sign autocorrelation 0.207 at lag 1 and 0.029 at lag 8. Real tapes have 0.31–0.55 at lag 1 and 0.025–0.106 at lag 8; at lag 8, INTC on 12-30 falls below the simulator and SPY on 10-30 matches it. The shuffled rate is highest where the day's buy share is furthest from one half (58.2% of AAPL trades were buyer-initiated on 07-30 and 40.4% on 08-30).

The simulated rate sits below the nominal 5% for two reasons of similar size: the threshold was set over every position, including the warm-up (calibration draws give 4.91% over all positions and 4.70% after the warm-up), and fresh days give 4.41% after the warm-up. Without labels for real parent orders, the alerts on real tapes cannot be scored as hits or false alarms. They measure how far the simulated background is from real flow.

December 30 in more detail ([full output](../results/itch_tapes.json)):

| | AAPL | MSFT | INTC | SPY |
|---|---:|---:|---:|---:|
| Trades | 40,120 | 19,086 | 8,343 | 23,851 |
| Trades with more than one fill | 28.2% | 36.9% | 44.4% | 34.4% |
| Hidden share of executed volume | 11.5% | 15.5% | 16.2% | 14.9% |
| Sign autocorrelation, lag 1 | 0.552 | 0.342 | 0.456 | 0.342 |
| Sign autocorrelation, lag 8 | 0.068 | 0.057 | 0.025 | 0.047 |

## Thresholds do not travel between days

[transfer.py](transfer.py) sets each symbol's threshold at the 95th percentile of one real day's scores after the warm-up and applies it to the other three days ([output](../results/itch_transfer.json)). Of the 12 day pairs per symbol, the flag rate lands between 3% and 7% for 12 in AAPL, 9 in SPY, 5 in MSFT and 2 in INTC. INTC's August 30 session alone moves its rate on other days from 5% to 0.8–2.4%. A threshold refitted on real flow is better than the frozen one, but one day is not enough to calibrate it.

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

## Checking the reconstruction

On all four days and symbols, every order that rested during the day was gone when Nasdaq's end-of-messages event arrived, no message referenced an unknown order, and no add or replace left the book crossed. Of 'E' executions at the order's displayed price, 96.9–100% filled the order at the head of its price queue, as price-time priority predicts. 'C' executions at another price, which include the opening and closing crosses, filled the head order 1–75% of the time; nothing requires them to. Both shares count every execution in the symbol, inside and outside regular hours. In a probe of December 30 through 9:44 a.m., 90% of the head orders skipped by a fill away from the head were themselves filled in the same nanosecond: one sweep reported out of strict queue order. That probe is not saved in this repository.

Decoding and updating the book took 104–109 ns per message, with 140 allocations per 100,000 messages, for one goroutine with GOMAXPROCS 4 in a [synthetic benchmark](../results/itch_benchmark.txt). A deep book of 1,000 levels per side, where every execution empties the best level's head, takes 134–141 ns per message. The decoder reads frames in place from its buffer and interns symbols; the book reuses removed orders and emptied levels and keeps each side's prices in a sorted slice, so finding the next best price after a level empties is a binary search rather than a scan.

## Reproduce

Nasdaq publishes sample sessions at `https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/`, named `MMDDYYYY.NASDAQ_ITCH50.gz` and 3.5–4.1 GB each. A session streams through the decoder without being written to disk. `itchsigns` refuses a file that ends before Nasdaq's end-of-messages event (pass `-partial` to accept one), and `study.py` refuses a summary with open orders, so a download cut off midway fails rather than producing a short tape.

```sh
go build -buildvcs=false -o replay .
go build -buildvcs=false -o itchsigns ./cmd/itchsigns
```

For each session, with `D` set to the file date and `DIR` to an empty directory:

```sh
set -o pipefail
curl -sf "https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/$D.NASDAQ_ITCH50.gz" | gzip -dc |
  tee >(./itchsigns -symbol MSFT -summary $DIR/MSFT.summary.json -trades $DIR/MSFT.trades.csv - > /dev/null) \
      >(./itchsigns -symbol INTC -summary $DIR/INTC.summary.json -trades $DIR/INTC.trades.csv - > /dev/null) \
      >(./itchsigns -symbol SPY -summary $DIR/SPY.summary.json -trades $DIR/SPY.trades.csv - > /dev/null) |
  ./itchsigns -symbol AAPL -summary $DIR/AAPL.summary.json -trades $DIR/AAPL.trades.csv - > /dev/null
```

`pipefail` catches the AAPL reader and the download, but not the three readers in process substitutions. Check that each of the four summaries exists before going on; `study.py` stops on a missing or incomplete one. Then, from the repository root:

```sh
OPENBLAS_NUM_THREADS=1 python itch/study.py --tapes tapes/12302019 --date 2019-12-30 AAPL MSFT INTC SPY
OPENBLAS_NUM_THREADS=1 python itch/study.py --tapes tapes/07302019 --date 2019-07-30 --out results/itch_tapes_2019-07-30.json AAPL MSFT INTC SPY
OPENBLAS_NUM_THREADS=1 python itch/transfer.py --day 2019-07-30=tapes/07302019 --day 2019-08-30=tapes/08302019 \
  --day 2019-10-30=tapes/10302019 --day 2019-12-30=tapes/12302019 AAPL MSFT INTC SPY
OPENBLAS_NUM_THREADS=1 python itch/inject.py --tapes tapes/12302019 --date 2019-12-30 AAPL MSFT INTC SPY
OPENBLAS_NUM_THREADS=1 python itch/schedules.py --tapes tapes/12302019 --date 2019-12-30 AAPL MSFT INTC SPY
go test ./itch ./cmd/itchsigns
python -m unittest discover -s itch
go test -bench DecodeApply -benchmem -run '^$' ./itch
```

Repeat the second line for 08-30 and 10-30. To score one symbol directly: `./itchsigns -symbol AAPL file.gz | ./replay results/model.json`.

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
