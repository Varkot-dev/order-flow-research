// Extract one symbol's signed trade tape from a Nasdaq TotalView-ITCH 5.0 file
// as a replay request: itchsigns -symbol AAPL file.gz | replay results/model.json
package main

import (
	"bufio"
	"compress/gzip"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"

	"github.com/Varkot-dev/order-flow-research/itch"
)

type Summary struct {
	Symbol           string
	Locate           uint16
	Messages         map[string]int // parsed, this symbol only
	Skipped          map[string]int // unparsed, whole file
	Executions       int            // displayed executions, any hours or printability
	PrintableInHours int
	AtHeadShare      float64 // over Executions, not only the tape
	AtHeadShareE     float64 // 'E' fills at the displayed price follow queue priority
	AtHeadShareC     float64 // 'C' fills at another price, such as crosses, need not
	EndOfMessages    bool    // the feed's final system event; false means a partial file
	Orphans          int
	Crossed          int
	HiddenExecutions int // same hours window as the tape
	HiddenShares     uint64
	DisplayedShares  uint64 // tape shares
	Trades           int
	MultiFillTrades  int
	BuyShare         float64
	OpenOrders       int
}

type request struct {
	Policy string
	Signs  []int8
}

// decompress peeks for the gzip magic, so .gz files and raw feeds both work from a pipe.
func decompress(r io.Reader) (io.Reader, error) {
	br := bufio.NewReader(r)
	if magic, _ := br.Peek(2); len(magic) == 2 && magic[0] == 0x1f && magic[1] == 0x8b {
		z, err := gzip.NewReader(br)
		if err != nil {
			return nil, err
		}
		return z, nil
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

func run(args []string, stdin io.Reader, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("itchsigns", flag.ContinueOnError)
	fs.SetOutput(stderr)
	symbol := fs.String("symbol", "", "ticker in the stock directory")
	allHours := fs.Bool("all-hours", false, "keep executions outside regular market hours")
	summaryPath := fs.String("summary", "", "summary JSON path (default stderr)")
	tradesPath := fs.String("trades", "", "per-trade CSV path")
	partial := fs.Bool("partial", false, "accept input without the end-of-messages event")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *symbol == "" || fs.NArg() != 1 {
		return fmt.Errorf("usage: itchsigns -symbol AAPL [-all-hours] [-summary path] [-trades path] FILE|-")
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

	dec := itch.NewReader(in)
	book := itch.NewBook()
	s := Summary{Symbol: *symbol, Messages: map[string]int{}, Skipped: map[string]int{}}
	var found, open bool
	var tape []itch.Execution
	var fills, atHead [2]int // 'E', 'C'
	for {
		m, err := dec.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			return err
		}
		switch {
		case m.Type == 'S': // market-wide, locate 0
			if m.Event == 'Q' || m.Event == 'M' {
				open = m.Event == 'Q'
			}
			s.EndOfMessages = s.EndOfMessages || m.Event == 'C'
		case m.Type == 'R' && !found && m.Stock == *symbol:
			s.Locate, found = m.Locate, true
		}
		// Other symbols never reach the book, so it only holds this one's orders.
		if !found || m.Locate != s.Locate {
			continue
		}
		s.Messages[string(m.Type)]++
		keep := open || *allHours
		if m.Type == 'P' {
			// Nasdaq does not reliably populate the side of hidden trades.
			if keep {
				s.HiddenExecutions++
				s.HiddenShares += uint64(m.Shares)
			}
			continue
		}
		// Pre-market orders rest into the open, so the book sees every message.
		e, ok, err := book.Apply(m)
		if err != nil {
			return err
		}
		if !ok {
			continue
		}
		k := 0
		if m.Type == 'C' {
			k = 1
		}
		fills[k]++
		if e.AheadOrders == 0 {
			atHead[k]++
		}
		if !e.Printable {
			continue
		}
		if open {
			s.PrintableInHours++
		}
		if keep {
			tape = append(tape, e)
		}
	}
	if !found {
		return fmt.Errorf("symbol %q not in stock directory", *symbol)
	}

	trades := itch.Merge(tape)
	st := book.Stats
	s.Executions, s.Orphans, s.Crossed, s.OpenOrders = st.Executions, st.Orphans, st.Crossed, book.Len()
	if st.Executions > 0 {
		s.AtHeadShare = float64(st.AtHead) / float64(st.Executions)
	}
	if fills[0] > 0 {
		s.AtHeadShareE = float64(atHead[0]) / float64(fills[0])
	}
	if fills[1] > 0 {
		s.AtHeadShareC = float64(atHead[1]) / float64(fills[1])
	}
	for k, n := range dec.Skipped {
		s.Skipped[string(k)] = n
	}
	signs := make([]int8, len(trades))
	buys := 0
	for i, t := range trades {
		signs[i] = t.Sign
		s.DisplayedShares += t.Shares
		if t.Fills > 1 {
			s.MultiFillTrades++
		}
		if t.Sign > 0 {
			buys++
		}
	}
	s.Trades = len(trades)
	if s.Trades > 0 {
		s.BuyShare = float64(buys) / float64(s.Trades)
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
	if s.Trades == 0 {
		return fmt.Errorf("no trades for %s", *symbol)
	}
	if *tradesPath != "" {
		err = create(*tradesPath, func(w io.Writer) error {
			// bufio errors are sticky, so Flush in create reports any failed write.
			fmt.Fprintln(w, "timestamp_ns,sign,shares,fills")
			for _, t := range trades {
				fmt.Fprintf(w, "%d,%d,%d,%d\n", t.Timestamp, t.Sign, t.Shares, t.Fills)
			}
			return nil
		})
		if err != nil {
			return err
		}
	}
	return json.NewEncoder(stdout).Encode(request{"score", signs})
}

func main() {
	if err := run(os.Args[1:], os.Stdin, os.Stdout, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
