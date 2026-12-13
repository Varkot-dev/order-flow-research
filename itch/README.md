# From Nasdaq messages to a signed trade tape

The detector and execution studies use simulated trade signs. This package builds the same input from a real Nasdaq TotalView-ITCH 5.0 session: decode the binary feed, rebuild the displayed order book with a FIFO queue at every price, sign each execution by the side of the resting order, and pass the tape to the existing [replay](../main.go) binary.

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

1. [decode.go](decode.go) reads 2-byte length-prefixed frames. It parses the ten message types that move the displayed book or report trades (S, R, A, F, E, C, X, D, U, P), rejects a parsed type with the wrong length, and counts every other type as skipped.
2. [book.go](book.go) keeps a doubly linked FIFO queue per price level. Partial cancels and executions keep an order's place; a replace sends the new order to the back. Every execution reports the displayed shares and orders queued ahead of the filled order, measured before the fill.
3. A fill against a resting sell is buyer-initiated (+1); a fill against a resting buy is seller-initiated (−1). [itchsigns](../cmd/itchsigns/main.go) keeps printable executions between the start ('Q') and end ('M') of regular hours and merges consecutive fills that share a nanosecond timestamp and sign, the footprint of one marketable order sweeping several resting orders.
4. [study.py](study.py) scores each tape with the frozen model in [results/model.json](../results/model.json), whose threshold was set at the 95th percentile of simulated background scores. It compares the alert rate and sign autocorrelation with fresh simulated background days and with the same real signs in shuffled order.

The [tests](itch_test.go) check the book against a naive reference that stores live orders in priority order, over 5,000 random operations on two instruments, including executions away from the head of the queue. They also check byte layouts against offsets written out by hand from the specification, round-trip every parsed type, and fuzz the reader.

## Boundaries

* Hidden ('P') executions are excluded because Nasdaq does not reliably populate their side. Opening and closing cross volume arrives as non-printable executions plus cross messages and is also excluded.
* Two different aggressive orders with the same sign in the same nanosecond merge into one trade. Merging by timestamp is a heuristic, not an order identifier.
* Nasdaq is one venue. Trades on other exchanges and off-exchange are absent, so the tape is a partial view of each stock's order flow.
* A file that starts mid-session leaves earlier orders unknown. Messages that reference them are counted as orphans; a replace of an unknown order also orphans its replacement.
* `Crossed` counts book updates made while best bid ≥ best ask, not distinct episodes.
* Sign alone does not identify who traded. Nothing here labels retail, institutional or algorithmic flow.
