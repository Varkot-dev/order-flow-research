// Extract one symbol's top-of-book quotes during regular hours from a Nasdaq
// TotalView-ITCH 5.0 file, for the order-flow imbalance study in itch/ofi.py:
//
//	itchquotes -symbol AAPL -quotes AAPL.quotes.csv [-trades AAPL.trades_px.csv] [-summary AAPL.quotes.json] FILE|-
//
// The quotes CSV has one row each time the best bid price or size or the best
// ask price or size changes between the start ('Q') and end ('M') of regular
// hours, plus one row with the book as it stands at 'Q'. An empty side is
// written as price 0 and size 0. Prices are in 1/10000 dollars, as on the wire.
// Consecutive messages with one timestamp can each produce a row; nothing is
// collapsed here.
//
// The trades CSV uses the itchsigns tape: printable displayed executions in
// regular hours, consecutive fills with one timestamp and sign merged into one
// trade (itch.Merge). price is the first fill's price and last_price the last
// fill's, so a sweep through several levels shows how far it went.
package main

import (
	"bufio"
	"compress/gzip"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strconv"

	"github.com/Varkot-dev/order-flow-research/itch"
)

type Summary struct {
	Symbol           string
	Locate           uint16
	Messages         map[string]int // parsed, this symbol only
	Skipped          map[string]int // unparsed, whole file
	EndOfMessages    bool           // the feed's final system event; false means a partial file
	Truncated        bool           // -partial input that ended inside a frame
	OpenNs           uint64         // timestamp of 'Q', 0 if never seen
	CloseNs          uint64         // timestamp of 'M', 0 if never seen
	Orphans          int
	CrossedUpdates   int // book.Stats.Crossed: adds or replaces leaving bid >= ask, any hours
	OpenOrders       int
	QuoteRows        int
	OneSidedRows     int // rows with an empty side
	LockedRows       int // bid == ask
	CrossedRows      int // bid > ask
	Trades           int
	MultiFillTrades  int
	PrintableInHours int
}

// quote is one top-of-book state.
type quote struct {
	bid, ask         uint32
	bidSize, askSize uint64
}

// pricedTrade is an itch.Trade with the prices of its first and last fill.
type pricedTrade struct {
	itch.Trade
	First, Last uint32
}

// mergePriced groups executions exactly as itch.Merge does and keeps prices.
func mergePriced(execs []itch.Execution) []pricedTrade {
	trades := itch.Merge(execs)
	out := make([]pricedTrade, len(trades))
	i := 0
	for k, t := range trades {
		out[k] = pricedTrade{t, execs[i].Price, execs[i+t.Fills-1].Price}
		i += t.Fills
	}
	return out
}

// decompress peeks for the gzip magic, so .gz files and raw feeds both work from a pipe.
func decompress(r io.Reader) (io.Reader, error) {
	br := bufio.NewReader(r)
	if magic, _ := br.Peek(2); len(magic) == 2 && magic[0] == 0x1f && magic[1] == 0x8b {
		return gzip.NewReader(br)
	}
	return br, nil
}

func create(path string, write func(io.Writer) error) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	w := bufio.NewWriter(f)
	if err = write(w); err == nil {
		err = w.Flush()
	}
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	return err
}

func appendQuote(b []byte, ts uint64, q quote) []byte {
	b = strconv.AppendUint(b, ts, 10)
	b = append(b, ',')
	b = strconv.AppendUint(b, uint64(q.bid), 10)
	b = append(b, ',')
	b = strconv.AppendUint(b, q.bidSize, 10)
	b = append(b, ',')
	b = strconv.AppendUint(b, uint64(q.ask), 10)
	b = append(b, ',')
	b = strconv.AppendUint(b, q.askSize, 10)
	return append(b, '\n')
}

func run(args []string, stdin io.Reader, stdout, stderr io.Writer) (err error) {
	fs := flag.NewFlagSet("itchquotes", flag.ContinueOnError)
	fs.SetOutput(stderr)
	symbol := fs.String("symbol", "", "ticker in the stock directory")
	quotesPath := fs.String("quotes", "", "top-of-book CSV path (required)")
	summaryPath := fs.String("summary", "", "summary JSON path (default stderr)")
	tradesPath := fs.String("trades", "", "per-trade CSV path with prices")
	partial := fs.Bool("partial", false, "accept input without the end-of-messages event, or cut inside a frame")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *symbol == "" || *quotesPath == "" || fs.NArg() != 1 {
		return fmt.Errorf("usage: itchquotes -symbol AAPL -quotes path [-trades path] [-summary path] [-partial] FILE|-")
	}
	src := stdin
	if name := fs.Arg(0); name != "-" {
		f, err := os.Open(name)
		if err != nil {
			return err
		}
		defer f.Close()
		src = f
	}
	in, err := decompress(src)
	if err != nil {
		return err
	}

	// Quotes stream to a temporary file that becomes the output only once every
	// check has passed, so a failed run leaves no quotes file behind.
	tmp := *quotesPath + ".tmp"
	qf, err := os.Create(tmp)
	if err != nil {
		return err
	}
	defer func() {
		if qf != nil {
			qf.Close()
		}
		if err != nil {
			os.Remove(tmp)
		}
	}()
	qw := bufio.NewWriterSize(qf, 1<<20)
	if _, err = qw.WriteString("timestamp_ns,bid,bid_size,ask,ask_size\n"); err != nil {
		return err
	}

	dec := itch.NewReader(in)
	book := itch.NewBook()
	s := Summary{Symbol: *symbol, Messages: map[string]int{}, Skipped: map[string]int{}}
	var found, open bool
	var tape []itch.Execution
	var last quote
	var line []byte
	emit := func(ts uint64, force bool) {
		var q quote // Best returns zeros for an empty side
		q.bid, q.bidSize, _ = book.Best(s.Locate, 'B')
		q.ask, q.askSize, _ = book.Best(s.Locate, 'S')
		if q == last && !force {
			return
		}
		last = q
		s.QuoteRows++
		switch {
		case q.bidSize == 0 || q.askSize == 0:
			s.OneSidedRows++
		case q.bid == q.ask:
			s.LockedRows++
		case q.bid > q.ask:
			s.CrossedRows++
		}
		line = appendQuote(line[:0], ts, q)
		qw.Write(line) // bufio errors are sticky; Flush reports them
	}
	for {
		m, err := dec.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			// A byte-range prefix ends inside a frame, or inside a gzip block.
			if *partial && (errors.Is(err, itch.ErrTruncated) || errors.Is(err, io.ErrUnexpectedEOF)) {
				s.Truncated = true
				break
			}
			return err
		}
		switch {
		case m.Type == 'S': // market-wide, locate 0
			switch m.Event {
			case 'Q':
				open, s.OpenNs = true, m.Timestamp
				if found {
					emit(m.Timestamp, true) // the book that rested into the open
				}
			case 'M':
				open = false
				s.CloseNs = m.Timestamp
			}
			s.EndOfMessages = s.EndOfMessages || m.Event == 'C'
		case m.Type == 'R' && !found && m.Stock == *symbol:
			s.Locate, found = m.Locate, true
		}
		// Other symbols never reach the book, so it only holds this one's orders.
		if !found || m.Locate != s.Locate || m.Type == 'S' {
			continue
		}
		s.Messages[string(m.Type)]++
		if m.Type == 'P' {
			continue // hidden: no change to the displayed book
		}
		// Pre-market orders rest into the open, so the book sees every message.
		e, ok, err := book.Apply(m)
		if err != nil {
			return err
		}
		if !open {
			continue
		}
		if ok && e.Printable {
			s.PrintableInHours++
			tape = append(tape, e)
		}
		emit(m.Timestamp, false)
	}
	if !found {
		return fmt.Errorf("symbol %q not in stock directory", *symbol)
	}

	trades := mergePriced(tape)
	s.Orphans, s.CrossedUpdates, s.OpenOrders = book.Stats.Orphans, book.Stats.Crossed, book.Len()
	for k, n := range dec.Skipped {
		s.Skipped[string(k)] = n
	}
	s.Trades = len(trades)
	for _, t := range trades {
		if t.Fills > 1 {
			s.MultiFillTrades++
		}
	}

	// Written before the checks below: it is what explains a failure.
	summary, err := json.MarshalIndent(s, "", "  ")
	if err != nil {
		return err
	}
	summary = append(summary, '\n')
	if *summaryPath == "" {
		_, err = stderr.Write(summary)
	} else {
		err = os.WriteFile(*summaryPath, summary, 0o644)
	}
	if err != nil {
		return err
	}
	if !s.EndOfMessages && !*partial {
		// A dropped download can end on a frame boundary and look like a clean EOF.
		return fmt.Errorf("input ended before the end-of-messages event; use -partial to accept it")
	}
	if s.OpenNs == 0 {
		return fmt.Errorf("no start of regular hours ('Q') in input")
	}
	if s.QuoteRows == 0 {
		return fmt.Errorf("no quotes for %s", *symbol)
	}
	if err = qw.Flush(); err != nil {
		return err
	}
	err = qf.Close()
	qf = nil
	if err != nil {
		return err
	}
	if *tradesPath != "" {
		err = create(*tradesPath, func(w io.Writer) error {
			fmt.Fprintln(w, "timestamp_ns,sign,shares,fills,price,last_price")
			for _, t := range trades {
				fmt.Fprintf(w, "%d,%d,%d,%d,%d,%d\n", t.Timestamp, t.Sign, t.Shares, t.Fills, t.First, t.Last)
			}
			return nil
		})
		if err != nil {
			return err
		}
	}
	return os.Rename(tmp, *quotesPath)
}

func main() {
	if err := run(os.Args[1:], os.Stdin, os.Stdout, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
