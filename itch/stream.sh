#!/bin/bash
# Stream one Nasdaq ITCH session once and write signs, quotes and queue rows for four symbols.
# usage, from the repository root after building itchsigns, itchquotes and itchqueue there:
#   itch/stream.sh MMDDYYYY DIR
# Writes DIR/SYM.{summary.json,trades.csv,quotes.csv,trades_px.csv,quotes.json,queue.csv,queue.json}
# and exits non-zero unless all twelve summaries exist.
set -o pipefail
d=$1; dir=$2; bin=$(pwd)
[ -n "$d" ] && [ -n "$dir" ] || { echo "usage: itch/stream.sh MMDDYYYY DIR" >&2; exit 2; }
mkdir -p "$dir" && cd "$dir" || exit 1
rm -f ./*.json ./*.csv ./*.err ./*.tmp*
S=$bin/itchsigns; Q=$bin/itchquotes; K=$bin/itchqueue
curl -sf "https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/$d.NASDAQ_ITCH50.gz" | gzip -dc | tee \
 >($S -symbol MSFT -summary MSFT.summary.json -trades MSFT.trades.csv - > /dev/null 2>MSFT.err) \
 >($S -symbol INTC -summary INTC.summary.json -trades INTC.trades.csv - > /dev/null 2>INTC.err) \
 >($S -symbol SPY -summary SPY.summary.json -trades SPY.trades.csv - > /dev/null 2>SPY.err) \
 >($Q -symbol AAPL -quotes AAPL.quotes.csv -trades AAPL.trades_px.csv -summary AAPL.quotes.json - 2>AAPL.q.err) \
 >($Q -symbol MSFT -quotes MSFT.quotes.csv -trades MSFT.trades_px.csv -summary MSFT.quotes.json - 2>MSFT.q.err) \
 >($Q -symbol INTC -quotes INTC.quotes.csv -trades INTC.trades_px.csv -summary INTC.quotes.json - 2>INTC.q.err) \
 >($Q -symbol SPY -quotes SPY.quotes.csv -trades SPY.trades_px.csv -summary SPY.quotes.json - 2>SPY.q.err) \
 >($K -symbol AAPL -out AAPL.queue.csv -summary AAPL.queue.json - 2>AAPL.k.err) \
 >($K -symbol MSFT -out MSFT.queue.csv -summary MSFT.queue.json - 2>MSFT.k.err) \
 >($K -symbol INTC -out INTC.queue.csv -summary INTC.queue.json - 2>INTC.k.err) \
 >($K -symbol SPY -out SPY.queue.csv -summary SPY.queue.json - 2>SPY.k.err) \
 | $S -symbol AAPL -summary AAPL.summary.json -trades AAPL.trades.csv - > /dev/null 2>AAPL.err
st=$?
wait  # bash waits for process substitutions here only on recent versions; poll as well
for _ in $(seq 60); do [ "$(ls ./*.summary.json ./*.quotes.json ./*.queue.json 2>/dev/null | wc -l)" = 12 ] && break; sleep 1; done
n=$(ls ./*.summary.json ./*.quotes.json ./*.queue.json 2>/dev/null | wc -l)
echo "$d exit $st summaries $n/12"
[ "$st" = 0 ] && [ "$n" = 12 ]
