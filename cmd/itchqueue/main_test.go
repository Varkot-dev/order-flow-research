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

// messages is one synthetic day. Prices are $100.00 and $99.99 or $99.98
// (four implied decimals, one-cent ticks of 100). The last two messages are
// after the close; the session is cut before 'M' in the partial tests.
func messages() []itch.Message {
	add := func(ts, ref uint64, loc uint16, side byte, shares, price uint32) itch.Message {
		return itch.Message{Type: 'A', Timestamp: ts, Locate: loc, Ref: ref, Side: side, Shares: shares, Price: price}
	}
	exec := func(ts, ref uint64, shares uint32) itch.Message {
		return itch.Message{Type: 'E', Timestamp: ts, Locate: aapl, Ref: ref, Shares: shares, Match: ts}
	}
	return []itch.Message{
		{Type: 'S', Timestamp: 1, Event: 'O'},
		{Type: 'R', Timestamp: 2, Locate: aapl, Stock: "AAPL"},
		{Type: 'R', Timestamp: 2, Locate: msft, Stock: "MSFT"},
		add(10, 1, aapl, 'S', 100, 1000000), // pre-market: rests into the open, untracked
		add(11, 2, aapl, 'B', 100, 999900),
		add(12, 3, msft, 'S', 100, 500000),
		{Type: 'S', Timestamp: 20, Event: 'Q'},
		add(30, 4, aapl, 'S', 50, 1000000), // at the best ask, behind order 1
		add(31, 5, aapl, 'B', 30, 999800),  // one tick behind the best bid
		add(32, 6, msft, 'S', 10, 500000),  // other symbol
		exec(40, 1, 100),
		exec(41, 4, 20),
		{Type: 'X', Timestamp: 42, Locate: aapl, Ref: 4, Shares: 30},
		// The pre-market bid moves to 99.98 and joins behind order 5.
		{Type: 'U', Timestamp: 43, Locate: aapl, Ref: 2, NewRef: 7, Shares: 100, Price: 999800},
		{Type: 'D', Timestamp: 44, Locate: aapl, Ref: 5},
		{Type: 'P', Timestamp: 45, Locate: aapl, Side: 'B', Shares: 500, Stock: "AAPL", Price: 1000000},
		{Type: 'S', Timestamp: 50, Event: 'M'},
		exec(60, 7, 100), // after hours: order 7 was already written as open
		{Type: 'S', Timestamp: 70, Event: 'C'},
	}
}

func encode(ms []itch.Message) []byte {
	var b []byte
	for _, m := range ms {
		b = itch.Append(b, m)
	}
	return b
}

func write(t *testing.T, name string, data []byte) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

const wantCSV = header +
	"30,S,1000000,0,best,100,1,100,100,1,50,0,partly_cancelled,X,20,1,11,12,\n" +
	"31,B,999800,1,behind1,0,0,100,150,1,30,0,cancelled,D,0,0,,13,\n" +
	"43,B,999800,0,best,30,1,30,0,,100,1,open,,0,0,,7,\n"

func runOK(t *testing.T, args []string, stdin []byte) (string, Summary) {
	t.Helper()
	dir := t.TempDir()
	out, sum := filepath.Join(dir, "q.csv"), filepath.Join(dir, "q.json")
	var stderr bytes.Buffer
	if err := run(append([]string{"-out", out, "-summary", sum}, args...), bytes.NewReader(stdin), &stderr); err != nil {
		t.Fatal(err, stderr.String())
	}
	if stderr.Len() != 0 {
		t.Fatal("stderr:", stderr.String())
	}
	csv, err := os.ReadFile(out)
	if err != nil {
		t.Fatal(err)
	}
	if entries, _ := os.ReadDir(dir); len(entries) != 2 {
		t.Fatal("temporary file left behind", entries)
	}
	raw, err := os.ReadFile(sum)
	if err != nil {
		t.Fatal(err)
	}
	var s Summary
	if err := json.Unmarshal(raw, &s); err != nil {
		t.Fatal(err)
	}
	return string(csv), s
}

func TestSession(t *testing.T) {
	csv, got := runOK(t, []string{"-symbol", "AAPL", write(t, "day.itch", encode(messages()))}, nil)
	if csv != wantCSV {
		t.Fatalf("csv\n%s\nwant\n%s", csv, wantCSV)
	}
	want := Summary{
		Symbol: "AAPL", Locate: aapl,
		Messages:      map[string]int{"R": 1, "A": 4, "E": 3, "X": 1, "U": 1, "D": 1, "P": 1},
		Skipped:       map[string]int{},
		EndOfMessages: true, OpenNs: 20, CloseNs: 50,
		Joins: 3, ReplaceJoins: 1,
		Outcomes:     map[string]int{itch.PartlyCancelled: 1, itch.Cancelled: 1, itch.Open: 1},
		JoinClasses:  map[string]int{itch.JoinBest: 2, itch.JoinBehind1: 1},
		AnyFillRate:  .5,
		PeakLive:     2,
		HiddenShares: 500, HiddenExecutions: 1,
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got  %+v\nwant %+v", got, want)
	}
}

func TestOtherSymbolAndGzip(t *testing.T) {
	var gz bytes.Buffer
	z := gzip.NewWriter(&gz)
	z.Write(encode(messages()))
	if err := z.Close(); err != nil {
		t.Fatal(err)
	}
	csv, s := runOK(t, []string{"-symbol", "AAPL", "-"}, gz.Bytes())
	if csv != wantCSV || s.Joins != 3 {
		t.Fatal(csv, s)
	}
	csv, s = runOK(t, []string{"-symbol", "MSFT", write(t, "day.gz", gz.Bytes())}, nil)
	if csv != header+"32,S,500000,0,best,100,1,100,0,,10,0,open,,0,0,,18,\n" || s.Locate != msft || s.OpenOrders != 2 {
		t.Fatal(csv, s)
	}
}

func TestPartial(t *testing.T) {
	ms := messages()
	cut := write(t, "cut.itch", encode(ms[:len(ms)-3])) // ends at the hidden trade, before 'M'
	csv, s := runOK(t, []string{"-partial", "-symbol", "AAPL", cut}, nil)
	if !strings.HasSuffix(csv, "43,B,999800,0,best,30,1,30,0,,100,1,open,,0,0,,2,\n") {
		t.Fatal(csv)
	}
	if !s.ClosedAtEOF || s.CloseNs != 45 || s.EndOfMessages || s.OpenOrders != 1 || s.TruncatedTail {
		t.Fatalf("%+v", s)
	}
	// A byte-range prefix ends inside a frame: -partial drops the incomplete frame.
	raw := encode(ms[:len(ms)-2])
	csv2, s2 := runOK(t, []string{"-partial", "-symbol", "AAPL", write(t, "mid.itch", raw[:len(raw)-5])}, nil)
	if csv2 != csv || !s2.TruncatedTail || s2.CloseNs != 45 {
		t.Fatalf("%s\n%+v", csv2, s2)
	}
}

func TestErrors(t *testing.T) {
	ms := messages()
	file := write(t, "day.itch", encode(ms))
	noEnd := write(t, "noend.itch", encode(ms[:len(ms)-1]))
	noOpen := write(t, "noopen.itch", encode(append(append([]itch.Message{}, ms[:6]...), ms[len(ms)-1])))
	for _, c := range []struct {
		args []string
		want string
	}{
		{[]string{"-symbol", "TSLA", file}, "not in stock directory"},
		{[]string{"-symbol", "AAPL", noEnd}, "end-of-messages"},
		{[]string{"-symbol", "AAPL", noOpen}, "no regular-hours orders"},
		{[]string{"-symbol", "AAPL", write(t, "cut.itch", encode(ms)[:50])}, "truncated"},
		{[]string{"-symbol", "AAPL", filepath.Join(t.TempDir(), "missing")}, "no such file"},
		{[]string{file}, "usage"},
	} {
		dir := t.TempDir()
		out := filepath.Join(dir, "q.csv")
		err := run(append([]string{"-out", out}, c.args...), nil, &bytes.Buffer{})
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Fatalf("%v: %v", c.args, err)
		}
		if entries, _ := os.ReadDir(dir); len(entries) != 0 {
			t.Fatalf("%v left %v", c.args, entries)
		}
	}
	if err := run([]string{"-symbol", "AAPL", file}, nil, &bytes.Buffer{}); err == nil || !strings.Contains(err.Error(), "usage") {
		t.Fatal("missing -out accepted:", err)
	}
}
