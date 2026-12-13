package main

import (
	"bytes"
	"compress/gzip"
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/Varkot-dev/order-flow-research/itch"
)

const aapl, msft = 1, 2

// session is one synthetic day: AAPL and MSFT in the directory, pre-market
// orders resting into the open, and every case the tape must include or drop.
func session(t *testing.T) []byte {
	t.Helper()
	add := func(ts, ref uint64, loc uint16, side byte, shares, price uint32) itch.Message {
		return itch.Message{Type: 'A', Timestamp: ts, Locate: loc, Ref: ref, Side: side, Shares: shares, Price: price}
	}
	exec := func(ts, ref uint64, loc uint16, shares uint32) itch.Message {
		return itch.Message{Type: 'E', Timestamp: ts, Locate: loc, Ref: ref, Shares: shares, Match: ts*100 + ref}
	}
	msgs := []itch.Message{
		{Type: 'S', Timestamp: 1, Event: 'O'},
		{Type: 'R', Timestamp: 2, Locate: aapl, Stock: "AAPL"},
		{Type: 'R', Timestamp: 2, Locate: msft, Stock: "MSFT"},
		add(10, 1, aapl, 'S', 100, 1000),
		add(11, 2, aapl, 'S', 200, 1000),
		add(12, 3, aapl, 'S', 50, 1001),
		add(13, 4, aapl, 'B', 300, 999),
		add(13, 5, msft, 'S', 100, 5000),
		{Type: 'F', Timestamp: 14, Locate: aapl, Ref: 6, Side: 'B', Shares: 100, Price: 999},
		exec(15, 4, aapl, 10), // pre-market
		{Type: 'S', Timestamp: 20, Event: 'Q'},
		// One marketable buy sweeping three resting sells.
		exec(30, 1, aapl, 100),
		exec(30, 2, aapl, 200),
		{Type: 'C', Timestamp: 30, Locate: aapl, Ref: 3, Shares: 50, Printable: 'Y', Price: 1001},
		exec(40, 4, aapl, 90),
		exec(41, 5, msft, 100),
		{Type: 'C', Timestamp: 42, Locate: aapl, Ref: 4, Shares: 50, Printable: 'N', Price: 999},
		{Type: 'P', Timestamp: 43, Locate: aapl, Side: 'B', Shares: 500, Stock: "AAPL", Price: 1000},
		exec(44, 6, aapl, 20), // queued behind order 4
		{Type: 'D', Timestamp: 45, Locate: aapl, Ref: 99},
		{Type: 'S', Timestamp: 50, Event: 'M'},
		exec(60, 6, aapl, 30), // after hours
		{Type: 'S', Timestamp: 70, Event: 'C'},
	}
	var b []byte
	for _, m := range msgs {
		b = itch.Append(b, m)
	}
	// A trading action message, which the decoder skips by length.
	h := make([]byte, 25)
	h[0] = 'H'
	binary.BigEndian.PutUint16(h[1:3], aapl)
	b = binary.BigEndian.AppendUint16(b, uint16(len(h)))
	return append(b, h...)
}

func write(t *testing.T, name string, data []byte) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func signs(t *testing.T, out string) []int8 {
	t.Helper()
	if strings.Count(out, "\n") != 1 {
		t.Fatalf("want one line, got %q", out)
	}
	var r request
	if err := json.Unmarshal([]byte(out), &r); err != nil || r.Policy != "score" {
		t.Fatal(err, out)
	}
	return r.Signs
}

func TestSession(t *testing.T) {
	file := write(t, "day.itch", session(t))
	dir := t.TempDir()
	sum, csv := filepath.Join(dir, "summary.json"), filepath.Join(dir, "trades.csv")
	var stdout, stderr bytes.Buffer
	if err := run([]string{"-symbol", "AAPL", "-summary", sum, "-trades", csv, file}, nil, &stdout, &stderr); err != nil {
		t.Fatal(err)
	}
	if got := signs(t, stdout.String()); !reflect.DeepEqual(got, []int8{1, -1, -1}) {
		t.Fatal(got)
	}
	if stderr.Len() != 0 {
		t.Fatalf("summary went to stderr: %s", stderr.String())
	}
	raw, err := os.ReadFile(sum)
	if err != nil {
		t.Fatal(err)
	}
	var got Summary
	if err := json.Unmarshal(raw, &got); err != nil {
		t.Fatal(err)
	}
	want := Summary{
		Symbol: "AAPL", Locate: aapl,
		Messages:         map[string]int{"R": 1, "A": 4, "F": 1, "E": 6, "C": 2, "P": 1, "D": 1},
		Skipped:          map[string]int{"H": 1},
		Executions:       8, // includes pre-market, non-printable and after hours
		PrintableInHours: 5,
		AtHeadShare:      .75, // both fills of order 6 queue behind order 4
		AtHeadShareE:     4. / 6,
		AtHeadShareC:     1,
		EndOfMessages:    true,
		Orphans:          1,
		HiddenExecutions: 1, HiddenShares: 500,
		DisplayedShares: 460,
		Trades:          3, MultiFillTrades: 1, BuyShare: 1. / 3,
		OpenOrders: 2,
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got  %+v\nwant %+v", got, want)
	}
	tape, err := os.ReadFile(csv)
	if err != nil {
		t.Fatal(err)
	}
	if want := "timestamp_ns,sign,shares,fills\n30,1,350,3\n40,-1,90,1\n44,-1,20,1\n"; string(tape) != want {
		t.Fatalf("csv %q", tape)
	}
}

func TestAllHours(t *testing.T) {
	file := write(t, "day.itch", session(t))
	var stdout, stderr bytes.Buffer
	if err := run([]string{"-all-hours", "-symbol", "AAPL", file}, nil, &stdout, &stderr); err != nil {
		t.Fatal(err)
	}
	if got := signs(t, stdout.String()); !reflect.DeepEqual(got, []int8{-1, 1, -1, -1, -1}) {
		t.Fatal(got)
	}
	var s Summary
	if err := json.Unmarshal(stderr.Bytes(), &s); err != nil {
		t.Fatal(err)
	}
	if s.DisplayedShares != 500 || s.PrintableInHours != 5 || s.Trades != 5 {
		t.Fatalf("%+v", s)
	}
}

func TestOtherSymbol(t *testing.T) {
	file := write(t, "day.itch", session(t))
	var stdout, stderr bytes.Buffer
	if err := run([]string{"-symbol", "MSFT", file}, nil, &stdout, &stderr); err != nil {
		t.Fatal(err)
	}
	var s Summary
	if err := json.Unmarshal(stderr.Bytes(), &s); err != nil {
		t.Fatal(err)
	}
	if got := signs(t, stdout.String()); !reflect.DeepEqual(got, []int8{1}) || s.Locate != msft || s.Executions != 1 {
		t.Fatalf("%v %+v", got, s)
	}
}

func TestGzipAndStdin(t *testing.T) {
	raw := session(t)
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
		var stdout bytes.Buffer
		args := append([]string{"-symbol", "AAPL"}, c.args...)
		if err := run(args, bytes.NewReader(c.stdin), &stdout, &bytes.Buffer{}); err != nil {
			t.Fatal(name, err)
		}
		if got := signs(t, stdout.String()); !reflect.DeepEqual(got, []int8{1, -1, -1}) {
			t.Fatal(name, got)
		}
	}
}

func TestErrors(t *testing.T) {
	file := write(t, "day.itch", session(t))
	// The symbol is listed but only trades before the open.
	var quiet []byte
	for _, m := range []itch.Message{
		{Type: 'R', Timestamp: 1, Locate: aapl, Stock: "AAPL"},
		{Type: 'A', Timestamp: 2, Locate: aapl, Ref: 1, Side: 'S', Shares: 100, Price: 1000},
		{Type: 'E', Timestamp: 3, Locate: aapl, Ref: 1, Shares: 100, Match: 1},
		{Type: 'S', Timestamp: 4, Event: 'Q'},
		{Type: 'S', Timestamp: 5, Event: 'C'},
	} {
		quiet = itch.Append(quiet, m)
	}
	// The same session without its final system event: a cut on a frame boundary.
	full := session(t)
	noEnd := append(append([]byte{}, full[:len(full)-41]...), full[len(full)-27:]...)
	var out bytes.Buffer
	if err := run([]string{"-partial", "-symbol", "AAPL", write(t, "noend.itch", noEnd)}, nil, &out, &bytes.Buffer{}); err != nil {
		t.Fatal("-partial rejected a file without end-of-messages:", err)
	}
	for _, c := range []struct {
		args []string
		want string
	}{
		{[]string{"-symbol", "TSLA", file}, "not in stock directory"},
		{[]string{"-symbol", "AAPL", write(t, "quiet.itch", quiet)}, "no trades"},
		{[]string{"-symbol", "AAPL", write(t, "cut.itch", session(t)[:50])}, "truncated"},
		{[]string{"-symbol", "AAPL", write(t, "noend.itch", noEnd)}, "end-of-messages"},
		{[]string{file}, "usage"},
		{[]string{"-symbol", "AAPL"}, "usage"},
		{[]string{"-symbol", "AAPL", filepath.Join(t.TempDir(), "missing")}, "no such file"},
	} {
		var stdout bytes.Buffer
		err := run(c.args, nil, &stdout, &bytes.Buffer{})
		if err == nil || !strings.Contains(err.Error(), c.want) || stdout.Len() != 0 {
			t.Fatalf("%v: %v, stdout %q", c.args, err, stdout.String())
		}
	}
}
