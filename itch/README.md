# From Nasdaq messages to a signed trade tape

The detector and execution studies use simulated trade signs. This package builds the same input from a real Nasdaq TotalView-ITCH 5.0 session: decode the binary feed, rebuild the displayed order book with a FIFO queue at every price, sign each execution by the side of the resting order, and pass the tape to the existing [replay](../main.go) binary.

**Finding.** On Nasdaq's December 30, 2019 session, a threshold set to flag 5% of simulated background flagged 10.7–20.9% of real trades in four large symbols. Real trade signs are more persistent than the simulator assumes at short lags (lag 1: 0.34–0.55 against 0.21); by lag 8 the gap is small and INTC sits below the simulator. Shuffling each day's signs removes almost every alert, so the excess comes from ordering rather than from the day's buy share. The detector's false-alarm rate therefore cannot be carried over from simulation.

## One real session

Regular hours only, Nasdaq executions only. A trade is one or more displayed fills with the same timestamp and sign. [Full output](../results/itch_tapes.json)

| | AAPL | MSFT | INTC | SPY | Simulated background |
|---|---:|---:|---:|---:|---:|
| Trades | 40,120 | 19,086 | 8,343 | 23,851 | 49,152 |
| Trades with more than one fill | 28.2% | 36.9% | 44.4% | 34.4% | |
| Hidden share of executed volume | 11.5% | 15.5% | 16.2% | 14.9% | |
| Sign autocorrelation, lag 1 | 0.552 | 0.342 | 0.456 | 0.342 | 0.207 |
| Sign autocorrelation, lag 8 | 0.068 | 0.057 | 0.025 | 0.047 | 0.029 |
| Alert rate after 64-trade warm-up | 20.9% | 11.6% | 10.7% | 12.3% | 4.4% |
| Alert rate, same signs shuffled | 0.35% | 0.23% | 0.16% | 0.13% | |

The simulated column uses 12 fresh background days rather than the calibration draws. It sits below the nominal 5% for two reasons of similar size: the threshold was set over every position, including the warm-up (calibration draws give 4.91% over all positions and 4.70% after the warm-up), and fresh days give 4.41% after the warm-up. Without labels for real parent orders, these alerts cannot be scored as hits or false alarms. They measure how far the simulated background is from real flow.

**Checking the reconstruction.** For all four symbols, every order that rested during the day was gone by the end of the file, no message referenced an unknown order, and no add or replace left the book crossed. Between 95.5% (MSFT) and 98.7% (AAPL) of displayed executions filled the order at the head of its price queue, as price-time priority predicts. The cause of the remainder has not been identified. Decoding and updating the book took 175–180 ns per message on one Xeon core in a [synthetic benchmark](../results/itch_benchmark.txt); the 3.5 GB session itself was limited by download speed.

## Reproduce

Nasdaq publishes sample sessions at `https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/`. The December 30, 2019 file is 3.5 GB compressed. It streams through the decoder without being written to disk.

```sh
go build -buildvcs=false -o replay .
go build -buildvcs=false -o itchsigns ./cmd/itchsigns
mkdir -p tapes
curl -s "https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/12302019.NASDAQ_ITCH50.gz" | gzip -dc |
  tee >(./itchsigns -symbol MSFT -summary tapes/MSFT.summary.json -trades tapes/MSFT.trades.csv - > /dev/null) \
      >(./itchsigns -symbol INTC -summary tapes/INTC.summary.json -trades tapes/INTC.trades.csv - > /dev/null) \
      >(./itchsigns -symbol SPY -summary tapes/SPY.summary.json -trades tapes/SPY.trades.csv - > /dev/null) |
  ./itchsigns -symbol AAPL -summary tapes/AAPL.summary.json -trades tapes/AAPL.trades.csv - > /dev/null
OPENBLAS_NUM_THREADS=1 python itch/study.py --tapes tapes --date 2019-12-30 AAPL MSFT INTC SPY
go test ./itch ./cmd/itchsigns
go test -bench DecodeApply -benchmem -run '^$' ./itch
```

To score one symbol directly: `./itchsigns -symbol AAPL file.gz | ./replay results/model.json`.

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
