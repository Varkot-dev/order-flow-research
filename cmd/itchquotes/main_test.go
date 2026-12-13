package main

import (
	"bytes"
	"compress/gzip"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/Varkot-dev/order-flow-research/itch"
)

const aapl, msft = 1, 2

// session is one synthetic day for AAPL with a second symbol interleaved.
// The final message is the end-of-messages event unless end is false.
func session(t *testing.T, end bool) []byte {
	t.Helper()
	add := func(ts, ref uint64, loc uint16, side byte, shares, price uint32) itch.Message {
		return itch.Message{Type: 'A', Timestamp: ts, Locate: loc, Ref: ref, Side: side, Shares: shares, Price: price}
	}
	exec := func(ts, ref uint64, shares uint32) itch.Message {
		return itch.Message{Type: 'E', Timestamp: ts, Locate: aapl, Ref: ref, Shares: shares, Match: ts*100 + ref}
	}
	msgs := []itch.Message{
		{Type: 'S', Timestamp: 1, Event: 'O'},
		{Type: 'R', Timestamp: 2, Locate: aapl, Stock: "AAPL"},
		{Type: 'R', Timestamp: 2, Locate: msft, Stock: "MSFT"},
		add(10, 1, aapl, 'S', 100, 1001),
		add(11, 2, aapl, 'B', 200, 999),
		add(12, 3, aapl, 'S', 50, 1002),
		add(13, 4, msft, 'S', 100, 5000),
		{Type: 'S', Timestamp: 20, Event: 'Q'}, // row: the book resting into the open
		add(30, 5, aapl, 'B', 100, 1000),       // new best bid
		add(31, 6, aapl, 'B', 300, 998),        // behind the best: no row
		add(32, 7, msft, 'B', 10, 4999),        // other symbol: no row
		exec(40, 1, 100),                       // a sweep: two rows, one trade
		exec(40, 3, 50),                        // ask side empty
		{Type: 'X', Timestamp: 45, Locate: aapl, Ref: 5, Shares: 40},
		{Type: 'P', Timestamp: 46, Locate: aapl, Side: 'B', Shares: 500, Stock: "AAPL", Price: 1000},
		add(47, 8, aapl, 'S', 100, 1000), // locks the book
		{Type: 'U', Timestamp: 48, Locate: aapl, Ref: 8, NewRef: 9, Shares: 100, Price: 1003},
		{Type: 'D', Timestamp: 49, Locate: aapl, Ref: 99}, // orphan
		exec(49, 5, 60),
		{Type: 'D', Timestamp: 50, Locate: aapl, Ref: 2},
		{Type: 'C', Timestamp: 51, Locate: aapl, Ref: 6, Shares: 10, Printable: 'N', Price: 998},
		{Type: 'S', Timestamp: 60, Event: 'M'},
		add(70, 10, aapl, 'B', 100, 1002), // after hours: no row
	}
	if end {
		msgs = append(msgs, itch.Message{Type: 'S', Timestamp: 80, Event: 'C'})
	}
	var b []byte
	for _, m := range msgs {
		b = itch.Append(b, m)
	}
	return b
}

const wantQuotes = `timestamp_ns,bid,bid_size,ask,ask_size
20,999,200,1001,100
30,1000,100,1001,100
40,1000,100,1002,50
40,1000,100,0,0
45,1000,60,0,0
47,1000,60,1000,100
48,1000,60,1003,100
49,999,200,1003,100
50,998,300,1003,100
51,998,290,1003,100
`

const wantTrades = `timestamp_ns,sign,shares,fills,price,last_price
40,1,150,2,1001,1002
49,-1,60,1,1000,1000
`

func write(t *testing.T, name string, data []byte) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func read(t *testing.T, path string) string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func TestSession(t *testing.T) {
	file := write(t, "day.itch", session(t, true))
	dir := t.TempDir()
	q, tr, sum := filepath.Join(dir, "q.csv"), filepath.Join(dir, "t.csv"), filepath.Join(dir, "s.json")
	var stdout, stderr bytes.Buffer
	if err := run([]string{"-symbol", "AAPL", "-quotes", q, "-trades", tr, "-summary", sum, file}, nil, &stdout, &stderr); err != nil {
		t.Fatal(err)
	}
	if stdout.Len() != 0 || stderr.Len() != 0 {
		t.Fatalf("stdout %q stderr %q", stdout.String(), stderr.String())
	}
	if got := read(t, q); got != wantQuotes {
		t.Fatalf("quotes\n%s", got)
	}
	if got := read(t, tr); got != wantTrades {
		t.Fatalf("trades\n%s", got)
	}
	if _, err := os.Stat(q + ".tmp"); !os.IsNotExist(err) {
		t.Fatal("temporary quotes file left behind")
	}
	var got Summary
	if err := json.Unmarshal([]byte(read(t, sum)), &got); err != nil {
		t.Fatal(err)
	}
	want := Summary{
		Symbol: "AAPL", Locate: aapl,
		Messages:      map[string]int{"R": 1, "A": 7, "E": 3, "C": 1, "X": 1, "P": 1, "U": 1, "D": 2},
		Skipped:       map[string]int{},
		EndOfMessages: true,
		OpenNs:        20, CloseNs: 60,
		Orphans: 1, CrossedUpdates: 1, OpenOrders: 3,
		QuoteRows: 10, OneSidedRows: 2, LockedRows: 1, CrossedRows: 0,
		Trades: 2, MultiFillTrades: 1, PrintableInHours: 3,
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got  %+v\nwant %+v", got, want)
	}
}

func TestOtherSymbol(t *testing.T) {
	file := write(t, "day.itch", session(t, true))
	q := filepath.Join(t.TempDir(), "q.csv")
	var stderr bytes.Buffer
	if err := run([]string{"-symbol", "MSFT", "-quotes", q, file}, nil, &bytes.Buffer{}, &stderr); err != nil {
		t.Fatal(err)
	}
	if got := read(t, q); got != "timestamp_ns,bid,bid_size,ask,ask_size\n20,0,0,5000,100\n32,4999,10,5000,100\n" {
		t.Fatalf("quotes\n%s", got)
	}
	var s Summary
	if err := json.Unmarshal(stderr.Bytes(), &s); err != nil || s.Locate != msft || s.Trades != 0 || s.OneSidedRows != 1 {
		t.Fatalf("%v %+v", err, s)
	}
}

func TestGzipAndStdin(t *testing.T) {
	raw := session(t, true)
	var gz bytes.Buffer
	z := gzip.NewWriter(&gz)
	z.Write(raw)
	if err := z.Close(); err != nil {
		t.Fatal(err)
	}
	for name, c := range map[string]struct {
		args  []string
		stdin []byte
	}{
		"gzip file":  {[]string{write(t, "day.itch.gz", gz.Bytes())}, nil},
		"raw stdin":  {[]string{"-"}, raw},
		"gzip stdin": {[]string{"-"}, gz.Bytes()},
	} {
		q := filepath.Join(t.TempDir(), "q.csv")
		args := append([]string{"-symbol", "AAPL", "-quotes", q}, c.args...)
		if err := run(args, bytes.NewReader(c.stdin), &bytes.Buffer{}, &bytes.Buffer{}); err != nil {
			t.Fatal(name, err)
		}
		if got := read(t, q); got != wantQuotes {
			t.Fatal(name, got)
		}
	}
}

// mergePriced must group exactly as itch.Merge, the itchsigns tape.
func TestMergePriced(t *testing.T) {
	e := func(ts uint64, sign int8, shares, price uint32) itch.Execution {
		return itch.Execution{Timestamp: ts, Sign: sign, Shares: shares, Price: price}
	}
	execs := []itch.Execution{e(1, 1, 100, 10), e(1, 1, 50, 11), e(1, -1, 10, 9), e(2, -1, 7, 8), e(2, -1, 3, 7), e(2, 1, 4, 12)}
	got := mergePriced(execs)
	want := itch.Merge(execs)
	if len(got) != len(want) {
		t.Fatal(got)
	}
	prices := [][2]uint32{{10, 11}, {9, 9}, {8, 7}, {12, 12}}
	for i := range got {
		if got[i].Trade != want[i] || [2]uint32{got[i].First, got[i].Last} != prices[i] {
			t.Fatalf("%d: %+v", i, got[i])
		}
	}
	if len(mergePriced(nil)) != 0 {
		t.Fatal("nil")
	}
}

func TestErrors(t *testing.T) {
	file := write(t, "day.itch", session(t, true))
	noEnd := write(t, "noend.itch", session(t, false))

	// -partial accepts the same session cut on a frame boundary before end-of-messages.
	q := filepath.Join(t.TempDir(), "q.csv")
	if err := run([]string{"-partial", "-symbol", "AAPL", "-quotes", q, noEnd}, nil, &bytes.Buffer{}, &bytes.Buffer{}); err != nil {
		t.Fatal("-partial rejected a file without end-of-messages:", err)
	}
	if got := read(t, q); got != wantQuotes {
		t.Fatal(got)
	}
	// It also accepts a stream cut inside a frame, as a byte-range download is,
	// raw or gzipped, and says so in the summary.
	full := session(t, true)
	cut := full[:len(full)-5]
	var gz bytes.Buffer
	z := gzip.NewWriter(&gz)
	z.Write(cut)
	z.Close()
	for name, data := range map[string][]byte{"raw": cut, "gzip": gz.Bytes()[:gz.Len()-30]} {
		var stderr bytes.Buffer
		if err := run([]string{"-partial", "-symbol", "AAPL", "-quotes", q, write(t, "cut", data)}, nil, &bytes.Buffer{}, &stderr); err != nil {
			t.Fatal(name, err)
		}
		var s Summary
		if err := json.Unmarshal(stderr.Bytes(), &s); err != nil || !s.Truncated || s.EndOfMessages {
			t.Fatalf("%s: %v %+v", name, err, s)
		}
	}

	var noOpen []byte
	for _, m := range []itch.Message{
		{Type: 'R', Timestamp: 1, Locate: aapl, Stock: "AAPL"},
		{Type: 'A', Timestamp: 2, Locate: aapl, Ref: 1, Side: 'S', Shares: 100, Price: 1000},
		{Type: 'S', Timestamp: 5, Event: 'C'},
	} {
		noOpen = itch.Append(noOpen, m)
	}
	for _, c := range []struct {
		args []string
		want string
	}{
		{[]string{"-symbol", "AAPL", noEnd}, "end-of-messages"},
		{[]string{"-symbol", "TSLA", file}, "not in stock directory"},
		{[]string{"-symbol", "AAPL", write(t, "noopen.itch", noOpen)}, "no start of regular hours"},
		{[]string{"-symbol", "AAPL", write(t, "cut.itch", session(t, true)[:50])}, "truncated"},
		{[]string{"-symbol", "AAPL", filepath.Join(t.TempDir(), "missing")}, "no such file"},
	} {
		dir := t.TempDir()
		q, tr := filepath.Join(dir, "q.csv"), filepath.Join(dir, "t.csv")
		args := append([]string{"-quotes", q, "-trades", tr}, c.args...)
		err := run(args, nil, &bytes.Buffer{}, &bytes.Buffer{})
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Fatalf("%v: %v", c.args, err)
		}
		// A failed run leaves neither output file, nor the temporary one.
		for _, p := range []string{q, q + ".tmp", tr} {
			if _, err := os.Stat(p); !os.IsNotExist(err) {
				t.Fatalf("%v: %s exists", c.args, p)
			}
		}
	}
	for _, args := range [][]string{{"-quotes", "q.csv", file}, {"-symbol", "AAPL", file}, {"-symbol", "AAPL", "-quotes", "q.csv"}} {
		if err := run(args, nil, &bytes.Buffer{}, &bytes.Buffer{}); err == nil || !strings.Contains(err.Error(), "usage") {
			t.Fatalf("%v: %v", args, err)
		}
	}
}
