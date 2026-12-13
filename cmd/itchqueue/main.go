// Follow every displayed order one symbol adds during regular hours in a Nasdaq
// TotalView-ITCH 5.0 file, from its place in the FIFO queue at join to its
// outcome, as one CSV row per order:
//
//	itchqueue -symbol AAPL -out AAPL.queue.csv -summary AAPL.queue.json file.gz
//
// Adds ('A', 'F') and the new order of a replace ('U') join between the start
// ('Q') and end ('M') of regular hours. An order still resting at 'M' is
// written as open (censored) with its life ending at 'M'.
package main

import (
	"bufio"
	"compress/gzip"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"

	"github.com/Varkot-dev/order-flow-research/itch"
)

type Summary struct {
	Symbol           string
	Locate           uint16
	Messages         map[string]int // parsed, this symbol only
	Skipped          map[string]int // unparsed, whole file
	EndOfMessages    bool           // the feed's final system event; false means a partial file
	OpenNs, CloseNs  uint64         // regular hours ('Q', 'M'); CloseNs is the last timestamp if 'M' is missing
	ClosedAtEOF      bool           // input ended during regular hours: open rows end at the last message
	TruncatedTail    bool           // -partial input ended inside a frame, which was dropped
	Joins            int            // tracked orders, one CSV row each
	ReplaceJoins     int
	Outcomes         map[string]int
	JoinClasses      map[string]int
	AnyFillRate      float64 // filled or partly cancelled, over rows that are not open
	FullFillRate     float64 // filled, over rows that are not open
	Jumped           int     // rows with an own-side fill at a worse price while alive
	JumpedUnfilled   int     // of which never filled
	PeakLive         int     // most tracked orders resting at once
	HiddenExecutions int     // regular hours, invisible to the queue
	HiddenShares     uint64
	Orphans          int
	Crossed          int
	OpenOrders       int // whole book at the end of the input
}

// decompress peeks for the gzip magic, so .gz files and raw feeds both work from a pipe.
func decompress(r io.Reader) (io.Reader, error) {
	br := bufio.NewReader(r)
	if magic, _ := br.Peek(2); len(magic) == 2 && magic[0] == 0x1f && magic[1] == 0x8b {
		return gzip.NewReader(br)
	}
	return br, nil
}

const header = "join_ns,side,price,rel_ticks,join_class,ahead_shares,ahead_orders,best_shares,opp_shares," +
	"spread_ticks,shares,replace,outcome,end_msg,filled_shares,fills,first_fill_ns,life_ns,through_ns\n"

// appendRow writes r as CSV. Missing values (no spread, no end message, no
// fill, never jumped) are empty fields.
func appendRow(b []byte, r itch.QueueRow) []byte {
	u := func(v uint64) { b = strconv.AppendUint(b, v, 10); b = append(b, ',') }
	i := func(v int64) { b = strconv.AppendInt(b, v, 10); b = append(b, ',') }
	opt := func(v int64, ok bool) {
		if ok {
			b = strconv.AppendInt(b, v, 10)
		}
	}
	u(r.JoinNs)
	b = append(b, r.Side, ',')
	u(uint64(r.Price))
	i(r.RelTicks)
	b = append(b, r.JoinClass...)
	b = append(b, ',')
	u(r.AheadShares)
	i(int64(r.AheadOrders))
	u(r.BestShares)
	u(r.OppShares)
	opt(r.SpreadTicks, r.SpreadOK)
	b = append(b, ',')
	u(uint64(r.Shares))
	if r.Replace {
		b = append(b, '1', ',')
	} else {
		b = append(b, '0', ',')
	}
	b = append(b, r.Outcome...)
	b = append(b, ',')
	if r.EndMsg != 0 {
		b = append(b, r.EndMsg)
	}
	b = append(b, ',')
	u(uint64(r.FilledShares))
	i(int64(r.Fills))
	opt(r.FirstFillNs, r.FirstFillNs >= 0)
	b = append(b, ',')
	u(r.LifeNs)
	opt(r.ThroughNs, r.ThroughNs >= 0)
	return append(b, '\n')
}

func run(args []string, stdin io.Reader, stderr io.Writer) (err error) {
	fs := flag.NewFlagSet("itchqueue", flag.ContinueOnError)
	fs.SetOutput(stderr)
	symbol := fs.String("symbol", "", "ticker in the stock directory")
	out := fs.String("out", "", "per-order CSV path")
	summaryPath := fs.String("summary", "", "summary JSON path (default stderr)")
	partial := fs.Bool("partial", false, "accept input without the end-of-messages event or ending inside a frame")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *symbol == "" || *out == "" || fs.NArg() != 1 {
		return fmt.Errorf("usage: itchqueue -symbol AAPL -out file.csv [-summary path] [-partial] FILE|-")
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

	// Rows stream to a temporary file that replaces -out only on success.
	tmp, err := os.CreateTemp(filepath.Dir(*out), filepath.Base(*out)+".tmp*")
	if err != nil {
		return err
	}
	defer func() {
		if err != nil {
			tmp.Close()
			os.Remove(tmp.Name())
		}
	}()
	w := bufio.NewWriterSize(tmp, 1<<20)
	w.WriteString(header)

	s := Summary{Symbol: *symbol, Messages: map[string]int{}, Skipped: map[string]int{},
		Outcomes: map[string]int{}, JoinClasses: map[string]int{}}
	var line []byte
	q := itch.NewQueueTracker(itch.NewBook(), func(r itch.QueueRow) {
		s.Outcomes[r.Outcome]++
		s.JoinClasses[r.JoinClass]++
		if r.Replace {
			s.ReplaceJoins++
		}
		if r.ThroughNs >= 0 {
			s.Jumped++
			if r.Fills == 0 {
				s.JumpedUnfilled++
			}
		}
		line = appendRow(line[:0], r)
		w.Write(line) // bufio errors are sticky; Flush reports them
	})
	dec := itch.NewReader(in)
	var found, open, closed bool
	var last uint64
	for {
		m, err := dec.Next()
		if err == io.EOF {
			break
		}
		if err == itch.ErrTruncated && *partial {
			// A byte-range prefix of a file usually ends inside a frame.
			s.TruncatedTail = true
			break
		}
		if err != nil {
			return err
		}
		last = m.Timestamp
		switch {
		case m.Type == 'S': // market-wide, locate 0
			switch {
			case m.Event == 'Q' && !closed:
				open, s.OpenNs = true, m.Timestamp
			case m.Event == 'M' && open:
				open, closed, s.CloseNs = false, true, m.Timestamp
				q.Close(m.Timestamp)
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
		if m.Type == 'P' {
			if open {
				s.HiddenExecutions++
				s.HiddenShares += uint64(m.Shares)
			}
			continue
		}
		// Pre-market orders rest into the open, so the book sees every message.
		if _, _, err := q.Apply(m, open); err != nil {
			return err
		}
	}
	if !found {
		return fmt.Errorf("symbol %q not in stock directory", *symbol)
	}
	if open {
		s.CloseNs, s.ClosedAtEOF = last, true
		q.Close(last)
	}
	s.Joins, s.PeakLive = q.Joins, q.Peak
	st := q.Book.Stats
	s.Orphans, s.Crossed, s.OpenOrders = st.Orphans, st.Crossed, q.Book.Len()
	if n := s.Joins - s.Outcomes[itch.Open]; n > 0 {
		s.FullFillRate = float64(s.Outcomes[itch.Filled]) / float64(n)
		s.AnyFillRate = float64(s.Outcomes[itch.Filled]+s.Outcomes[itch.PartlyCancelled]) / float64(n)
	}
	for k, n := range dec.Skipped {
		s.Skipped[string(k)] = n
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
	if s.Joins == 0 {
		return fmt.Errorf("no regular-hours orders for %s", *symbol)
	}
	if err = w.Flush(); err != nil {
		return err
	}
	if err = tmp.Chmod(0o644); err != nil {
		return err
	}
	if err = tmp.Close(); err != nil {
		return err
	}
	return os.Rename(tmp.Name(), *out)
}

func main() {
	if err := run(os.Args[1:], os.Stdin, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
