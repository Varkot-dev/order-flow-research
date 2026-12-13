package itch

import (
	"bytes"
	"encoding/hex"
	"errors"
	"io"
	"math/rand"
	"slices"
	"strings"
	"testing"
)

const maxTS = 1<<48 - 1

// One message of every parsed type, with distinctive field values.
var every = []Message{
	{Type: 'S', Locate: 0, Timestamp: maxTS, Event: 'O'},
	{Type: 'R', Locate: 0xFFFF, Timestamp: maxTS - 1, Stock: "ABCDEFGH"},
	{Type: 'A', Locate: 0xBEEF, Timestamp: maxTS - 2, Ref: 0x0102030405060708, Side: 'B', Shares: 0xDEADBEEF, Stock: "AB", Price: 0xFFFFFFFE},
	{Type: 'F', Locate: 2, Timestamp: 1, Ref: 1<<64 - 1, Side: 'S', Shares: 1, Stock: "ZVZZT", Price: 1},
	{Type: 'E', Locate: 3, Timestamp: 1 << 40, Ref: 9, Shares: 7, Match: 0xA1A2A3A4A5A6A7A8},
	{Type: 'C', Locate: 4, Timestamp: 123456789, Ref: 10, Shares: 8, Match: 11, Printable: 'N', Price: 0x7FFFFFFF},
	{Type: 'X', Locate: 5, Timestamp: 2, Ref: 12, Shares: 13},
	{Type: 'D', Locate: 6, Timestamp: 3, Ref: 14},
	{Type: 'U', Locate: 7, Timestamp: 4, Ref: 15, NewRef: 16, Shares: 17, Price: 18},
	{Type: 'P', Locate: 8, Timestamp: maxTS, Ref: 19, Side: 'B', Shares: 20, Stock: "Q", Price: 21, Match: 22},
}

// unparsed builds a frame of a type the decoder skips.
func unparsed(typ byte, n int) []byte {
	f := []byte{byte(n >> 8), byte(n), typ}
	for i := 1; i < n; i++ {
		f = append(f, byte(i*37))
	}
	return f
}

// everyStream interleaves an 'H' frame after the fourth message and ends with an 'L' frame.
func everyStream() []byte {
	var data []byte
	for i, m := range every {
		data = Append(data, m)
		if i == 3 {
			data = append(data, unparsed('H', 25)...)
		}
	}
	return append(data, unparsed('L', 26)...)
}

func TestRoundTrip(t *testing.T) {
	r := NewReader(bytes.NewReader(everyStream()))
	for i, want := range every {
		if got, err := r.Next(); err != nil || got != want {
			t.Fatalf("%d: %v\n%+v\n%+v", i, err, got, want)
		}
	}
	for i := 0; i < 2; i++ {
		if _, err := r.Next(); err != io.EOF {
			t.Fatal(err)
		}
	}
	if len(r.Skipped) != 2 || r.Skipped['H'] != 1 || r.Skipped['L'] != 1 {
		t.Fatal(r.Skipped)
	}
}

// Byte layouts written by hand from the ITCH 5.0 specification (tracking number zero).
func TestWireLayout(t *testing.T) {
	for i, want := range map[int]string{
		2: "0024" + "41" + "beef" + "0000" + "fffffffffffd" + "0102030405060708" + "42" + "deadbeef" + "4142202020202020" + "fffffffe",
		5: "0024" + "43" + "0004" + "0000" + "0000075bcd15" + "000000000000000a" + "00000008" + "000000000000000b" + "4e" + "7fffffff",
		8: "0023" + "55" + "0007" + "0000" + "000000000004" + "000000000000000f" + "0000000000000010" + "00000011" + "00000012",
		9: "002c" + "50" + "0008" + "0000" + "ffffffffffff" + "0000000000000013" + "42" + "00000014" + "5120202020202020" + "00000015" + "0000000000000016",
		1: "0027" + "52" + "ffff" + "0000" + "fffffffffffe" + "4142434445464748" + strings.Repeat("00", 20),
	} {
		if got := hex.EncodeToString(Append(nil, every[i])); got != want {
			t.Fatalf("%c\n%s\n%s", every[i].Type, got, want)
		}
	}
}

func TestErrors(t *testing.T) {
	a := Append(nil, Message{Type: 'A', Ref: 1, Side: 'B', Shares: 1, Price: 1})
	next := func(b []byte) error { _, err := NewReader(bytes.NewReader(b)).Next(); return err }
	for _, b := range [][]byte{a[:1], a[:2], a[:len(a)-1], {0, 5, 'H'}, unparsed('H', 25)[:20]} {
		if err := next(b); !errors.Is(err, ErrTruncated) {
			t.Fatal(b, err)
		}
	}
	r := NewReader(bytes.NewReader(append(bytes.Clone(a), 0)))
	if _, err := r.Next(); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Next(); !errors.Is(err, ErrTruncated) {
		t.Fatal(err)
	}
	short := append([]byte{0, 35}, a[2:37]...)
	long := append(append([]byte{0, 37}, a[2:]...), 0)
	for _, b := range [][]byte{short, long, {0, 1, 'S'}, {0, 0}, append(unparsed('H', 3), 0, 0)} {
		r := NewReader(bytes.NewReader(b))
		var err error
		for err == nil {
			_, err = r.Next()
		}
		if err == io.EOF || errors.Is(err, ErrTruncated) {
			t.Fatal(b, err)
		}
	}
	if err := next(nil); err != io.EOF {
		t.Fatal(err)
	}
}

func TestBookScenario(t *testing.T) {
	b := NewBook()
	do := func(m Message) (Execution, bool) {
		t.Helper()
		if m.Locate == 0 {
			m.Locate = 1
		}
		e, ok, err := b.Apply(m)
		if err != nil {
			t.Fatal(err)
		}
		return e, ok
	}
	fails := func(m Message) {
		t.Helper()
		if m.Locate == 0 {
			m.Locate = 1
		}
		if _, ok, err := b.Apply(m); err == nil || ok {
			t.Fatalf("accepted %+v", m)
		}
	}
	add := func(ref uint64, side byte, price, shares uint32) {
		t.Helper()
		do(Message{Type: 'A', Ref: ref, Side: side, Price: price, Shares: shares})
	}
	best := func(side byte, price uint32, shares uint64) {
		t.Helper()
		if p, s, ok := b.Best(1, side); !ok || p != price || s != shares {
			t.Fatal(string(side), p, s, ok)
		}
	}
	depth := func(side byte, price uint32, shares uint64, n int) {
		t.Helper()
		if s, c := b.Depth(1, side, price); s != shares || c != n {
			t.Fatal(string(side), price, s, c)
		}
	}
	ahead := func(ref, shares uint64, n int) {
		t.Helper()
		if s, c, ok := b.Ahead(ref); !ok || s != shares || c != n {
			t.Fatal(ref, s, c, ok)
		}
	}
	exec := func(m Message, want Execution) {
		t.Helper()
		if e, ok := do(m); !ok || e != want {
			t.Fatalf("\n%+v\n%+v", e, want)
		}
	}

	if _, _, ok := b.Best(1, 'B'); ok {
		t.Fatal("empty book has a bid")
	}
	add(1, 'B', 100, 100)
	add(2, 'B', 100, 200)
	add(3, 'B', 100, 300)
	do(Message{Type: 'F', Ref: 4, Side: 'B', Price: 100, Shares: 400})
	add(5, 'B', 99, 50)
	add(10, 'S', 105, 70)
	add(11, 'S', 105, 30)
	add(12, 'S', 106, 500)
	best('B', 100, 1000)
	best('S', 105, 100)
	depth('B', 100, 1000, 4)
	ahead(4, 600, 3)
	if b.Len() != 8 {
		t.Fatal(b.Len())
	}

	// Execution of a non-head order sees the queue in front of it.
	exec(Message{Type: 'E', Timestamp: 10, Ref: 3, Shares: 50, Match: 77},
		Execution{Timestamp: 10, Locate: 1, Ref: 3, Match: 77, Sign: -1, Shares: 50, Price: 100, Printable: true, AheadShares: 300, AheadOrders: 2})
	depth('B', 100, 950, 4)

	// Partial cancel keeps priority.
	do(Message{Type: 'X', Ref: 1, Shares: 60})
	ahead(1, 0, 0)
	ahead(3, 240, 2)
	ahead(4, 490, 3)
	depth('B', 100, 890, 4)

	// Replace at the same price goes to the back; the old reference is gone.
	do(Message{Type: 'U', Ref: 2, NewRef: 20, Shares: 25, Price: 100})
	if _, _, ok := b.Ahead(2); ok {
		t.Fatal("replaced order still live")
	}
	ahead(20, 690, 3)
	ahead(4, 290, 2)
	depth('B', 100, 715, 4)

	// Replace to a better price creates a new best level.
	do(Message{Type: 'U', Ref: 4, NewRef: 21, Shares: 10, Price: 101})
	best('B', 101, 10)
	depth('B', 100, 315, 3)
	ahead(20, 290, 2)
	do(Message{Type: 'D', Ref: 21})
	best('B', 100, 315)
	depth('B', 101, 0, 0)
	if b.Len() != 7 {
		t.Fatal(b.Len())
	}

	// Sells resting: buyer-initiated, sign +1. 'C' reports the message price.
	exec(Message{Type: 'C', Timestamp: 11, Ref: 10, Shares: 70, Match: 78, Printable: 'N', Price: 104},
		Execution{Timestamp: 11, Locate: 1, Ref: 10, Match: 78, Sign: 1, Shares: 70, Price: 104})
	best('S', 105, 30)
	exec(Message{Type: 'E', Timestamp: 11, Ref: 11, Shares: 30, Match: 79},
		Execution{Timestamp: 11, Locate: 1, Ref: 11, Match: 79, Sign: 1, Shares: 30, Price: 105, Printable: true})
	best('S', 106, 500)
	exec(Message{Type: 'C', Timestamp: 12, Ref: 12, Shares: 100, Match: 80, Printable: 'Y', Price: 106},
		Execution{Timestamp: 12, Locate: 1, Ref: 12, Match: 80, Sign: 1, Shares: 100, Price: 106, Printable: true})
	best('S', 106, 400)

	// Emptying the best bid level falls back to the next one.
	do(Message{Type: 'D', Ref: 1})
	do(Message{Type: 'D', Ref: 3})
	best('B', 100, 25)
	exec(Message{Type: 'E', Timestamp: 13, Ref: 20, Shares: 25, Match: 81},
		Execution{Timestamp: 13, Locate: 1, Ref: 20, Match: 81, Sign: -1, Shares: 25, Price: 100, Printable: true})
	best('B', 99, 50)
	depth('B', 100, 0, 0)
	if b.Len() != 2 || b.Stats != (Stats{Executions: 5, AtHead: 4}) {
		t.Fatal(b.Len(), b.Stats)
	}

	// Orphans are counted, not errors; other types are ignored.
	for _, typ := range []byte("ECXDU") {
		if _, ok := do(Message{Type: typ, Ref: 999, NewRef: 998, Shares: 1, Price: 1}); ok {
			t.Fatal("orphan executed")
		}
	}
	do(Message{Type: 'P', Ref: 5, Side: 'B', Shares: 1, Price: 99})
	do(Message{Type: 'S', Event: 'C'})
	do(Message{Type: 'R', Stock: "X"})
	if b.Len() != 2 || b.Stats.Orphans != 5 {
		t.Fatal(b.Len(), b.Stats)
	}

	fails(Message{Type: 'E', Ref: 5, Shares: 51})
	fails(Message{Type: 'C', Ref: 5, Shares: 51, Price: 99})
	fails(Message{Type: 'X', Ref: 5, Shares: 51})
	fails(Message{Type: 'E', Locate: 2, Ref: 5, Shares: 1})
	fails(Message{Type: 'A', Ref: 5, Side: 'S', Shares: 1, Price: 200})
	fails(Message{Type: 'A', Ref: 6, Side: 'Z', Shares: 1, Price: 99})
	fails(Message{Type: 'A', Ref: 6, Side: 'B', Shares: 0, Price: 99})
	depth('B', 99, 50, 1)
	if b.Len() != 2 || b.Stats != (Stats{Orphans: 5, Executions: 5, AtHead: 4}) {
		t.Fatal(b.Len(), b.Stats)
	}

	// Crossing: an add or replace leaving bid >= ask.
	add(30, 'B', 105, 1)
	if b.Stats.Crossed != 0 {
		t.Fatal(b.Stats)
	}
	add(31, 'B', 106, 1)
	if b.Stats.Crossed != 1 {
		t.Fatal(b.Stats)
	}
	do(Message{Type: 'U', Ref: 30, NewRef: 32, Shares: 1, Price: 107})
	best('B', 107, 1)
	if b.Stats != (Stats{Orphans: 5, Crossed: 2, Executions: 5, AtHead: 4}) {
		t.Fatal(b.Stats)
	}
}

// naive is the reference book: live orders in priority (arrival) order.
type live struct {
	ref           uint64
	locate        uint16
	side          byte
	price, shares uint32
}
type naive []live

func (n naive) find(ref uint64) int {
	for i := range n {
		if n[i].ref == ref {
			return i
		}
	}
	return -1
}

func (n naive) depth(locate uint16, side byte, price uint32) (s uint64, c int) {
	for _, o := range n {
		if o.locate == locate && o.side == side && o.price == price {
			s += uint64(o.shares)
			c++
		}
	}
	return
}

func (n naive) best(locate uint16, side byte) (p uint32, s uint64, ok bool) {
	for _, o := range n {
		if o.locate == locate && o.side == side && (!ok || side == 'B' && o.price > p || side == 'S' && o.price < p) {
			p, ok = o.price, true
		}
	}
	if ok {
		s, _ = n.depth(locate, side, p)
	}
	return
}

// apply handles well-formed messages; unknown references are left alone.
func (n *naive) apply(m Message) (e Execution, ok bool) {
	if m.Type == 'A' || m.Type == 'F' {
		*n = append(*n, live{m.Ref, m.Locate, m.Side, m.Price, m.Shares})
		return
	}
	i := n.find(m.Ref)
	if i < 0 {
		return
	}
	o := (*n)[i]
	switch m.Type {
	case 'X':
		o.shares -= m.Shares
	case 'D':
		o.shares = 0
	case 'U':
		*n = append(*n, live{m.NewRef, o.locate, o.side, m.Price, m.Shares})
		o.shares = 0
	case 'E', 'C':
		e = Execution{Timestamp: m.Timestamp, Locate: o.locate, Ref: o.ref, Match: m.Match, Sign: 1, Shares: m.Shares,
			Price: o.price, Printable: m.Type == 'E' || m.Printable == 'Y'}
		if o.side == 'B' {
			e.Sign = -1
		}
		if m.Type == 'C' {
			e.Price = m.Price
		}
		for _, p := range (*n)[:i] {
			if p.locate == o.locate && p.side == o.side && p.price == o.price {
				e.AheadShares += uint64(p.shares)
				e.AheadOrders++
			}
		}
		o.shares -= m.Shares
		ok = true
	}
	(*n)[i] = o
	if o.shares == 0 {
		*n = slices.Delete(*n, i, i+1)
	}
	return
}

// session generates valid random traffic on locates 1 and 2 with a small,
// overlapping price grid, plus a few orphan references.
func session(rng *rand.Rand, count int) []Message {
	var ref naive
	var ms []Message
	next, ts := uint64(1), uint64(0)
	price := func(side byte) uint32 {
		if side == 'B' {
			return 100 + uint32(rng.Intn(3))
		}
		return 102 + uint32(rng.Intn(3))
	}
	part := func(s uint32) uint32 {
		if rng.Intn(3) == 0 {
			return s
		}
		return 1 + uint32(rng.Intn(int(s)))
	}
	for len(ms) < count {
		ts += uint64(rng.Intn(3))
		m := Message{Timestamp: ts, Locate: uint16(1 + rng.Intn(2))}
		switch {
		case len(ref) < 3 || rng.Intn(100) < 25+20*min(1, 40/len(ref)):
			m.Type, m.Ref, m.Side, m.Shares = "AF"[rng.Intn(2)], next, "BS"[rng.Intn(2)], 1+uint32(rng.Intn(300))
			m.Price, m.Stock = price(m.Side), "SYM"
			next++
		case rng.Intn(40) == 0:
			m.Type, m.Ref = "ECXDU"[rng.Intn(5)], 1<<40+next
			if m.Type != 'D' {
				m.Shares = 1
			}
			if m.Type == 'U' {
				m.NewRef, m.Price = 1<<41+next, 101
			}
		default:
			o := ref[rng.Intn(len(ref))]
			m.Locate, m.Ref = o.locate, o.ref
			switch r := rng.Intn(100); {
			case r < 25:
				m.Type, m.Shares = 'X', part(o.shares)
			case r < 55:
				m.Type, m.Shares, m.Match = "EC"[rng.Intn(2)], part(o.shares), uint64(len(ms))
				if m.Type == 'C' {
					m.Price, m.Printable = o.price+uint32(rng.Intn(3))-1, "YN"[rng.Intn(2)]
				}
			case r < 75:
				m.Type, m.NewRef, m.Shares, m.Price = 'U', next, 1+uint32(rng.Intn(300)), price(o.side)
				next++
			default:
				m.Type = 'D'
			}
		}
		ref.apply(m)
		ms = append(ms, m)
	}
	return ms
}

func TestBookDifferential(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	ms := session(rng, 5000)
	var data []byte
	skipped := 0
	for _, m := range ms {
		if rng.Intn(10) == 0 {
			data = append(data, unparsed('H', 1+rng.Intn(60))...)
			skipped++
		}
		data = Append(data, m)
	}
	r, b := NewReader(bytes.NewReader(data)), NewBook()
	var ref naive
	var want Stats
	type key struct {
		locate uint16
		side   byte
		price  uint32
	}
	for i, w := range ms {
		m, err := r.Next()
		if err != nil || m != w {
			t.Fatal(i, err, m, w)
		}
		var touched []key
		if m.Type == 'A' || m.Type == 'F' {
			touched = append(touched, key{m.Locate, m.Side, m.Price})
		} else if j := ref.find(m.Ref); j < 0 {
			want.Orphans++
		} else if o := ref[j]; m.Type == 'U' {
			touched = append(touched, key{o.locate, o.side, o.price}, key{o.locate, o.side, m.Price})
		} else {
			touched = append(touched, key{o.locate, o.side, o.price})
		}
		we, wok := ref.apply(m)
		e, ok, err := b.Apply(m)
		if err != nil || ok != wok || e != we {
			t.Fatalf("%d %c: %v\n%+v\n%+v", i, m.Type, err, e, we)
		}
		if ok {
			want.Executions++
			if e.AheadOrders == 0 {
				want.AtHead++
			}
		}
		if (m.Type == 'A' || m.Type == 'F' || m.Type == 'U') && len(touched) > 0 {
			bp, _, bok := ref.best(touched[0].locate, 'B')
			ap, _, aok := ref.best(touched[0].locate, 'S')
			if bok && aok && bp >= ap {
				want.Crossed++
			}
		}
		for loc := uint16(1); loc <= 2; loc++ {
			for _, side := range []byte("BS") {
				p, s, ok := b.Best(loc, side)
				wp, ws, wok := ref.best(loc, side)
				if p != wp || s != ws || ok != wok {
					t.Fatal(i, loc, string(side), p, s, ok, wp, ws, wok)
				}
			}
		}
		for _, k := range touched {
			s, c := b.Depth(k.locate, k.side, k.price)
			if ws, wc := ref.depth(k.locate, k.side, k.price); s != ws || c != wc {
				t.Fatal(i, k, s, c, ws, wc)
			}
		}
		if b.Len() != len(ref) || b.Stats != want {
			t.Fatal(i, b.Len(), len(ref), b.Stats, want)
		}
	}
	if _, err := r.Next(); err != io.EOF || r.Skipped['H'] != skipped || len(r.Skipped) != 1 {
		t.Fatal(err, r.Skipped, skipped)
	}
	if want.Executions < 500 || want.AtHead == want.Executions || want.Orphans == 0 || want.Crossed == 0 {
		t.Fatal("weak session", want)
	}
}

func TestMerge(t *testing.T) {
	e := func(ts uint64, sign int8, shares uint32) Execution {
		return Execution{Timestamp: ts, Sign: sign, Shares: shares}
	}
	got := Merge([]Execution{e(1, 1, 100), e(1, 1, 50), e(1, -1, 10), e(1, -1, 5), e(2, -1, 7), e(2, 1, 3), e(2, -1, 4), e(3, -1, 1)})
	want := []Trade{{1, 1, 150, 2}, {1, -1, 15, 2}, {2, -1, 7, 1}, {2, 1, 3, 1}, {2, -1, 4, 1}, {3, -1, 1, 1}}
	if !slices.Equal(got, want) {
		t.Fatal(got)
	}
	if len(Merge(nil)) != 0 {
		t.Fatal("empty")
	}
}

func FuzzReader(f *testing.F) {
	f.Add(everyStream())
	var s []byte
	for _, m := range session(rand.New(rand.NewSource(3)), 300) {
		s = Append(s, m)
	}
	f.Add(s)
	f.Add([]byte{0, 0})
	f.Add([]byte{0, 1, 'S'})
	f.Fuzz(func(t *testing.T, data []byte) {
		r, b := NewReader(bytes.NewReader(data)), NewBook()
		for {
			m, err := r.Next()
			if err != nil {
				return
			}
			if again := parse(Append(nil, m)[2:]); again != m {
				t.Fatalf("%+v\n%+v", again, m)
			}
			b.Apply(m)
			for _, side := range []byte("BS") {
				if _, s, ok := b.Best(m.Locate, side); ok && s == 0 {
					t.Fatal("empty best level")
				}
			}
		}
	})
}

// benchStream is one instrument: adds and deletes near the touch, some
// partial cancels, executions and replaces, about 2000 resting orders.
func benchStream(n int) []byte {
	rng := rand.New(rand.NewSource(1))
	type rest struct {
		ref    uint64
		side   byte
		shares uint32
	}
	var book []rest
	const tick = 100
	mid, next, ts := uint32(1_000_000), uint64(1), uint64(34_200_000_000_000)
	price := func(side byte) uint32 {
		k := 1 + uint32(min(rng.ExpFloat64()*2, 20))
		if side == 'B' {
			return mid - k*tick
		}
		return mid + k*tick
	}
	data := make([]byte, 0, 36*n)
	for i := 0; i < n; i++ {
		ts += uint64(rng.Intn(20_000))
		if rng.Intn(500) == 0 {
			mid += uint32(rng.Intn(3)-1) * tick
		}
		m := Message{Locate: 1, Timestamp: ts}
		addP := 40
		if len(book) < 2000 {
			addP = 50
		}
		if len(book) == 0 || rng.Intn(100) < addP {
			m.Type, m.Ref, m.Side, m.Shares, m.Stock = 'A', next, "BS"[rng.Intn(2)], 100*(1+uint32(rng.Intn(5))), "AAPL"
			m.Price = price(m.Side)
			book = append(book, rest{next, m.Side, m.Shares})
			next++
			data = Append(data, m)
			continue
		}
		j := rng.Intn(len(book))
		o := &book[j]
		m.Ref = o.ref
		gone := false
		switch r := rng.Intn(100); {
		case r < 70:
			m.Type, gone = 'D', true
		case r < 82 && o.shares > 1:
			m.Type, m.Shares = 'X', o.shares/2
			o.shares -= m.Shares
		case r < 92:
			m.Type, m.Shares, m.Match = 'E', o.shares, uint64(i)
			if rng.Intn(2) == 0 && o.shares > 1 {
				m.Shares = o.shares / 2
			}
			o.shares -= m.Shares
			gone = o.shares == 0
		default:
			m.Type, m.NewRef, m.Shares, m.Price = 'U', next, o.shares, price(o.side)
			o.ref = next
			next++
		}
		if gone {
			book[j] = book[len(book)-1]
			book = book[:len(book)-1]
		}
		data = Append(data, m)
	}
	return data
}

func BenchmarkDecodeApply(b *testing.B) {
	const n = 100_000
	data := benchStream(n)
	b.SetBytes(int64(len(data)))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		r, bk := NewReader(bytes.NewReader(data)), NewBook()
		for {
			m, err := r.Next()
			if err == io.EOF {
				break
			}
			if err != nil {
				b.Fatal(err)
			}
			if _, _, err := bk.Apply(m); err != nil {
				b.Fatal(err)
			}
		}
	}
	b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N)/n, "ns/msg")
}

// deepStream is one instrument with about 3,000 resting orders spread over
// 1,000 price levels per side. Every execution takes the head of the best
// level, so the best level empties often while the book stays deep.
func deepStream(n int) []byte {
	rng := rand.New(rand.NewSource(2))
	const tick, span = 100, 1000
	const mid = uint32(10_000_000)
	var queues [2][span + 1][]uint64 // bids then asks, by ticks from mid
	best := [2]int{span + 1, span + 1}
	size, next, ts := 0, uint64(1), uint64(34_200_000_000_000)
	price := func(s, k int) uint32 {
		if s == 0 {
			return mid - uint32(k)*tick
		}
		return mid + uint32(k)*tick
	}
	data := make([]byte, 0, 36*n)
	for i := 0; i < n; i++ {
		ts += 1 + uint64(rng.Intn(1000))
		s := rng.Intn(2)
		if size < 3000 || rng.Intn(2) == 0 || best[s] > span {
			k := 1 + rng.Intn(span)
			queues[s][k] = append(queues[s][k], next)
			best[s] = min(best[s], k)
			data = Append(data, Message{Type: 'A', Locate: 1, Timestamp: ts, Ref: next, Side: "BS"[s], Shares: 100, Stock: "DEEP", Price: price(s, k)})
			next++
			size++
			continue
		}
		q := &queues[s][best[s]]
		data = Append(data, Message{Type: 'E', Locate: 1, Timestamp: ts, Ref: (*q)[0], Shares: 100, Match: uint64(i)})
		*q = (*q)[1:]
		size--
		for best[s] <= span && len(queues[s][best[s]]) == 0 {
			best[s]++
		}
	}
	return data
}

func BenchmarkDeepBook(b *testing.B) {
	const n = 100_000
	data := deepStream(n)
	b.SetBytes(int64(len(data)))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		r, bk := NewReader(bytes.NewReader(data)), NewBook()
		for {
			m, err := r.Next()
			if err == io.EOF {
				break
			}
			if err != nil {
				b.Fatal(err)
			}
			if _, _, err := bk.Apply(m); err != nil {
				b.Fatal(err)
			}
		}
	}
	b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N)/n, "ns/msg")
}

type failingReader struct{ data []byte }

func (f *failingReader) Read(p []byte) (int, error) {
	if len(f.data) == 0 {
		return 0, errors.New("disk failed")
	}
	n := copy(p, f.data)
	f.data = f.data[n:]
	return n, nil
}

func TestEdgeCases(t *testing.T) {
	b := NewBook()
	add := Message{Type: 'A', Locate: 1, Ref: 1, Side: 'B', Shares: 100, Price: 10}
	if _, _, err := b.Apply(add); err != nil {
		t.Fatal(err)
	}
	add.Ref = 2
	b.Apply(add)
	// A rejected replace must not drop the original order.
	if _, _, err := b.Apply(Message{Type: 'U', Locate: 1, Ref: 1, NewRef: 2, Shares: 5, Price: 11}); err == nil {
		t.Fatal("accepted duplicate replacement ref")
	}
	if _, _, err := b.Apply(Message{Type: 'U', Locate: 1, Ref: 1, NewRef: 3, Price: 11}); err == nil {
		t.Fatal("accepted zero-share replace")
	}
	if _, _, ok := b.Ahead(1); !ok || b.Len() != 2 {
		t.Fatal("rejected replace removed the original")
	}
	if _, _, err := b.Apply(Message{Type: 'E', Locate: 1, Ref: 1}); err == nil || b.Stats.Executions != 0 {
		t.Fatal("accepted zero-share execution")
	}
	// Queries for unseen instruments must not create state.
	b.Best(9, 'B')
	b.Depth(9, 'S', 10)
	if len(b.sides) != 1 {
		t.Fatal("read created book state")
	}
	// Real I/O failures must not masquerade as truncation.
	frame := Append(nil, add)
	_, err := NewReader(&failingReader{frame[:10]}).Next()
	if err == nil || err == ErrTruncated || err.Error() != "disk failed" {
		t.Fatal(err)
	}
}
