package itch

import (
	"math/rand"
	"reflect"
	"slices"
	"testing"
)

func qadd(ts, ref uint64, side byte, shares, price uint32) Message {
	return Message{Type: 'A', Timestamp: ts, Locate: 1, Ref: ref, Side: side, Shares: shares, Price: price, Stock: "SYM"}
}

func qexec(ts, ref uint64, shares uint32) Message {
	return Message{Type: 'E', Timestamp: ts, Locate: 1, Ref: ref, Shares: shares, Match: ts}
}

// run applies ms, tracking adds whose timestamp is at least from, and closes at the end.
func runQueue(t *testing.T, from uint64, ms []Message, closeAt uint64) []QueueRow {
	t.Helper()
	var rows []QueueRow
	q := NewQueueTracker(NewBook(), func(r QueueRow) { rows = append(rows, r) })
	for _, m := range ms {
		if _, _, err := q.Apply(m, m.Timestamp >= from); err != nil {
			t.Fatal(err)
		}
	}
	q.Close(closeAt)
	if q.Live() != 0 {
		t.Fatal("live after close", q.Live())
	}
	return rows
}

// Prices of 10.00 and up move in one-cent ticks of 100 units.
func TestQueueBehindTwoFillsAfterThem(t *testing.T) {
	rows := runQueue(t, 10, []Message{
		qadd(1, 1, 'B', 500, 99900), // untracked bid; sets the spread
		qadd(2, 2, 'S', 100, 100000),
		qadd(3, 3, 'S', 200, 100000),
		qadd(10, 4, 'S', 50, 100000), // tracked: behind two orders and 300 shares
		qadd(11, 5, 'S', 70, 100000), // tracked: joins behind order 4
		qexec(20, 2, 100),
		qexec(21, 3, 200),
		qexec(30, 4, 20), // partial fill keeps its place
		qexec(35, 4, 30),
	}, 100)
	want := []QueueRow{
		{JoinNs: 10, Side: 'S', Price: 100000, JoinClass: JoinBest, AheadShares: 300, AheadOrders: 2,
			BestShares: 300, OppShares: 500, SpreadTicks: 1, SpreadOK: true, Shares: 50, Outcome: Filled, EndMsg: 'E',
			FilledShares: 50, Fills: 2, FirstFillNs: 20, LifeNs: 25, ThroughNs: -1},
		{JoinNs: 11, Side: 'S', Price: 100000, JoinClass: JoinBest, AheadShares: 350, AheadOrders: 3,
			BestShares: 350, OppShares: 500, SpreadTicks: 1, SpreadOK: true, Shares: 70, Outcome: Open,
			FirstFillNs: -1, LifeNs: 89, ThroughNs: -1},
	}
	if !reflect.DeepEqual(rows, want) {
		t.Fatalf("got  %+v\nwant %+v", rows, want)
	}
}

func TestQueueCancels(t *testing.T) {
	rows := runQueue(t, 0, []Message{
		qadd(1, 1, 'B', 100, 99900),
		{Type: 'X', Timestamp: 2, Locate: 1, Ref: 1, Shares: 40}, // partial cancel: still alive
		{Type: 'D', Timestamp: 3, Locate: 1, Ref: 1},
		qadd(4, 2, 'B', 100, 99900),
		qexec(5, 2, 30),
		{Type: 'X', Timestamp: 7, Locate: 1, Ref: 2, Shares: 70}, // cancels the rest
		qadd(8, 3, 'B', 100, 99900),
		{Type: 'X', Timestamp: 9, Locate: 1, Ref: 3, Shares: 60},
		qexec(12, 3, 40), // the remainder fills: a full fill of what was left
	}, 100)
	got := [][4]any{}
	for _, r := range rows {
		got = append(got, [4]any{r.Outcome, string(r.EndMsg), r.FilledShares, r.LifeNs})
	}
	want := [][4]any{{Cancelled, "D", uint32(0), uint64(2)}, {PartlyCancelled, "X", uint32(30), uint64(3)},
		{Filled, "E", uint32(40), uint64(4)}}
	if !reflect.DeepEqual(got, want) {
		t.Fatal(got)
	}
	if rows[0].JoinClass != JoinEmpty || rows[0].SpreadOK || rows[1].FirstFillNs != 1 || rows[0].FirstFillNs != -1 {
		t.Fatalf("%+v", rows)
	}
}

// A replace at the same price ends the old life and joins at the back.
func TestQueueReplaceLosesPriority(t *testing.T) {
	rows := runQueue(t, 0, []Message{
		qadd(1, 1, 'B', 100, 99900),
		qadd(2, 2, 'B', 200, 99900),
		{Type: 'U', Timestamp: 3, Locate: 1, Ref: 1, NewRef: 10, Shares: 150, Price: 99900},
		qexec(4, 2, 200), // order 2 is now first
		qexec(5, 10, 150),
	}, 100)
	if len(rows) != 3 {
		t.Fatalf("%+v", rows)
	}
	old, two, repl := rows[0], rows[1], rows[2]
	if old.Outcome != Cancelled || old.EndMsg != 'U' || old.AheadShares != 0 || old.Replace {
		t.Fatalf("old %+v", old)
	}
	if two.Outcome != Filled || two.AheadShares != 100 || two.AheadOrders != 1 {
		t.Fatalf("order 2 %+v", two)
	}
	// Ahead excludes the order being replaced; the best before the join is still 9.99.
	if !repl.Replace || repl.AheadShares != 200 || repl.AheadOrders != 1 || repl.JoinClass != JoinBest ||
		repl.BestShares != 200 || repl.Outcome != Filled || repl.FirstFillNs != 2 || repl.JoinNs != 3 {
		t.Fatalf("replacement %+v", repl)
	}
}

// A sell sweep trades through 9.99 into 9.98. The tracked order at 9.99 sits
// behind one other; it fills before the sweep reaches 9.98. A second tracked
// order at 9.99 sees a fill at 9.98 reported before its own, in the same nanosecond.
func TestQueueLevelTradedThrough(t *testing.T) {
	rows := runQueue(t, 5, []Message{
		qadd(1, 1, 'B', 100, 99900),
		qadd(2, 2, 'B', 300, 99800),
		qadd(3, 9, 'S', 100, 100100),
		qadd(5, 3, 'B', 50, 99900),  // tracked, behind order 1
		qadd(6, 4, 'B', 60, 99900),  // tracked, behind orders 1 and 3
		qadd(7, 5, 'B', 10, 99700),  // tracked, two ticks behind
		qadd(8, 6, 'B', 10, 100000), // tracked, improves the bid
		{Type: 'D', Timestamp: 9, Locate: 1, Ref: 6},
		qexec(20, 1, 100),
		qexec(20, 3, 50),
		qexec(20, 2, 100), // out of order: 9.98 fills while order 4 still rests at 9.99
		qexec(20, 4, 60),
		qexec(20, 2, 200),
	}, 100)
	byJoin := map[uint64]QueueRow{}
	for _, r := range rows {
		byJoin[r.JoinNs] = r
	}
	if r := byJoin[5]; r.Outcome != Filled || r.AheadShares != 100 || r.ThroughNs != -1 || r.FirstFillNs != 15 ||
		r.JoinClass != JoinBest || r.SpreadTicks != 2 {
		t.Fatalf("order 3 %+v", r)
	}
	if r := byJoin[6]; r.Outcome != Filled || r.AheadShares != 150 || r.AheadOrders != 2 || r.ThroughNs != 14 {
		t.Fatalf("order 4 %+v", r)
	}
	if r := byJoin[7]; r.JoinClass != JoinDeeper || r.RelTicks != 2 || r.Outcome != Open || r.ThroughNs != -1 || r.BestShares != 210 {
		t.Fatalf("order 5 %+v", r)
	}
	if r := byJoin[8]; r.JoinClass != JoinImprove || r.RelTicks != -1 || r.AheadShares != 0 || r.BestShares != 210 ||
		r.SpreadTicks != 2 || r.Outcome != Cancelled {
		t.Fatalf("order 6 %+v", r)
	}
}

func TestQueueClassesAndUntracked(t *testing.T) {
	rows := runQueue(t, 10, []Message{
		qadd(1, 1, 'S', 100, 100000),
		qadd(2, 2, 'S', 100, 100100), // untracked
		qadd(10, 3, 'S', 40, 100100), // one tick behind
		qadd(11, 4, 'S', 40, 99900),  // improves an empty-bid book: no spread
		qexec(12, 2, 100),            // untracked order: no row, but order 4 rests at a better ask
		qadd(13, 5, 'B', 1, 50),      // sub-dollar price, tick 1/100 cent
		qadd(14, 6, 'B', 1, 48),
	}, 50)
	want := []QueueRow{
		{JoinNs: 10, Side: 'S', Price: 100100, RelTicks: 1, JoinClass: JoinBehind1, AheadShares: 100, AheadOrders: 1,
			BestShares: 100, Shares: 40, Outcome: Open, FirstFillNs: -1, LifeNs: 40, ThroughNs: -1},
		{JoinNs: 11, Side: 'S', Price: 99900, RelTicks: -1, JoinClass: JoinImprove, BestShares: 100,
			Shares: 40, Outcome: Open, FirstFillNs: -1, LifeNs: 39, ThroughNs: 1},
		{JoinNs: 13, Side: 'B', Price: 50, JoinClass: JoinEmpty, OppShares: 40,
			Shares: 1, Outcome: Open, FirstFillNs: -1, LifeNs: 37, ThroughNs: -1},
		{JoinNs: 14, Side: 'B', Price: 48, RelTicks: 2, JoinClass: JoinDeeper, BestShares: 1, OppShares: 40,
			SpreadTicks: 99850, SpreadOK: true, Shares: 1, Outcome: Open, FirstFillNs: -1, LifeNs: 36, ThroughNs: -1},
	}
	if !reflect.DeepEqual(rows, want) {
		t.Fatalf("got  %+v\nwant %+v", rows, want)
	}
}

// The tracker leaves the book exactly as Book.Apply alone would, and agrees
// with a naive reference on random traffic.
func TestQueueDifferential(t *testing.T) {
	ms := session(rand.New(rand.NewSource(11)), 5000)
	var rows []QueueRow
	q := NewQueueTracker(NewBook(), func(r QueueRow) { rows = append(rows, r) })
	plain := NewBook()
	var ref naive
	type state struct {
		row  QueueRow
		left uint32
	}
	tracked := map[uint64]*state{}
	var want []QueueRow
	end := func(refNo uint64, outcome string, typ byte, ts uint64) {
		s := tracked[refNo]
		s.row.Outcome, s.row.EndMsg, s.row.LifeNs = outcome, typ, ts-s.row.JoinNs
		want = append(want, s.row)
		delete(tracked, refNo)
	}
	for i, m := range ms {
		track := i%7 != 0 // some adds are not tracked
		// Reference: the order being replaced leaves before the new one joins.
		before := slices.Clone(ref)
		if j := before.find(m.Ref); j >= 0 && m.Type == 'U' {
			before = slices.Delete(before, j, j+1)
		}
		if j := ref.find(m.Ref); j >= 0 && m.Type != 'A' && m.Type != 'F' {
			o := ref[j]
			if m.Type == 'E' || m.Type == 'C' {
				for _, p := range ref {
					s := tracked[p.ref]
					better := p.side == 'B' && p.price > o.price || p.side == 'S' && p.price < o.price
					if s != nil && p.locate == o.locate && p.side == o.side && better && s.row.ThroughNs < 0 {
						s.row.ThroughNs = int64(m.Timestamp - s.row.JoinNs)
					}
				}
			}
			if s := tracked[m.Ref]; s != nil {
				switch m.Type {
				case 'E', 'C':
					if s.row.Fills == 0 {
						s.row.FirstFillNs = int64(m.Timestamp - s.row.JoinNs)
					}
					s.row.Fills++
					s.row.FilledShares += m.Shares
					s.left -= m.Shares
					if s.left == 0 {
						end(m.Ref, Filled, m.Type, m.Timestamp)
					}
				case 'X', 'D', 'U':
					if m.Type == 'X' {
						s.left -= m.Shares
					} else {
						s.left = 0
					}
					if s.left == 0 {
						outcome := Cancelled
						if s.row.FilledShares > 0 {
							outcome = PartlyCancelled
						}
						end(m.Ref, outcome, m.Type, m.Timestamp)
					}
				}
			}
		}
		newRef, joins := m.Ref, m.Type == 'A' || m.Type == 'F'
		if m.Type == 'U' {
			newRef, joins = m.NewRef, ref.find(m.Ref) >= 0
		}
		ref.apply(m)
		if joins && track {
			j := ref.find(newRef)
			o := ref[j]
			r := QueueRow{JoinNs: m.Timestamp, Side: o.side, Price: o.price, Shares: o.shares, Replace: m.Type == 'U',
				FirstFillNs: -1, ThroughNs: -1}
			r.AheadShares, r.AheadOrders = before.depth(o.locate, o.side, o.price)
			bp, bs, bok := before.best(o.locate, o.side)
			opp := byte('B')
			if o.side == 'B' {
				opp = 'S'
			}
			op, oppShares, ook := ref.best(o.locate, opp)
			r.OppShares = oppShares
			if !bok {
				r.JoinClass = JoinEmpty
			} else {
				r.BestShares = bs
				d := int64(bp) - int64(o.price)
				if o.side == 'S' {
					d = -d
				}
				r.RelTicks = d
				r.JoinClass = map[bool]string{true: JoinImprove, false: JoinBest}[d < 0]
				if d == 1 {
					r.JoinClass = JoinBehind1
				} else if d > 1 {
					r.JoinClass = JoinDeeper
				}
				if ook {
					sp := int64(op) - int64(bp)
					if o.side == 'S' {
						sp = -sp
					}
					r.SpreadTicks, r.SpreadOK = sp, true
				}
			}
			tracked[newRef] = &state{r, o.shares}
		}
		_, _, err1 := q.Apply(m, track)
		_, _, err2 := plain.Apply(m)
		if err1 != nil || err2 != nil {
			t.Fatal(i, err1, err2)
		}
		if q.Book.Stats != plain.Stats || q.Book.Len() != plain.Len() {
			t.Fatal(i, q.Book.Stats, plain.Stats)
		}
		if q.Live() != len(tracked) {
			t.Fatal(i, q.Live(), len(tracked))
		}
	}
	for loc := uint16(1); loc <= 2; loc++ {
		for _, side := range []byte("BS") {
			p1, s1, ok1 := q.Book.Best(loc, side)
			p2, s2, ok2 := plain.Best(loc, side)
			if p1 != p2 || s1 != s2 || ok1 != ok2 {
				t.Fatal(loc, side)
			}
		}
	}
	if !reflect.DeepEqual(rows, want) {
		for i := range rows {
			if i >= len(want) || rows[i] != want[i] {
				t.Fatalf("row %d of %d/%d\ngot  %+v\nwant %+v", i, len(rows), len(want), rows[i], want[min(i, len(want)-1)])
			}
		}
		t.Fatal(len(rows), len(want))
	}
	count := map[string]int{}
	jumped := 0
	for _, r := range rows {
		count[r.Outcome]++
		count[r.JoinClass]++
		if r.ThroughNs >= 0 {
			jumped++
		}
	}
	if count[Filled] < 100 || count[PartlyCancelled] < 20 || count[Cancelled] < 100 || count[JoinImprove] == 0 ||
		count[JoinBehind1] == 0 || count[JoinDeeper] == 0 || count[JoinEmpty] == 0 || jumped == 0 {
		t.Fatal("weak session", count, jumped)
	}
}
