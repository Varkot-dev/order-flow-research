package itch

import (
	"cmp"
	"slices"
)

// Queue tracking: the life of every displayed order that joins the book while
// tracking is on, from its place in the FIFO queue at join to its outcome.

// Outcome of a tracked order's life.
const (
	Filled          = "filled"           // every remaining share executed
	PartlyCancelled = "partly_cancelled" // some shares executed, the rest cancelled or replaced
	Cancelled       = "cancelled"        // cancelled or replaced with nothing executed
	Open            = "open"             // still resting when tracking closed: censored
)

// Join price relative to the best price on the order's own side just before it joined.
const (
	JoinImprove = "improve" // better than the previous best: a new best level
	JoinBest    = "best"    // at the best
	JoinBehind1 = "behind1" // one tick behind the best
	JoinDeeper  = "deeper"  // two or more ticks behind
	JoinEmpty   = "empty"   // the side had no displayed orders
)

// QueueRow is one tracked order's life. Times are nanoseconds since midnight;
// durations are nanoseconds from the join. Prices carry four implied decimals.
type QueueRow struct {
	JoinNs       uint64
	Side         byte
	Price        uint32
	RelTicks     int64  // ticks behind the previous own-side best; negative improves it
	JoinClass    string // one of the Join constants
	AheadShares  uint64 // displayed shares queued in front at join (the queue at its price)
	AheadOrders  int
	BestShares   uint64 // displayed shares at the own-side best just before the join
	OppShares    uint64 // displayed shares at the opposite best at join
	SpreadTicks  int64  // opposite best minus own best before the join, in ticks, if SpreadOK
	SpreadOK     bool   // both sides had a best price
	Shares       uint32 // own size at join
	Replace      bool   // joined through a 'U' replacement
	Outcome      string // one of the outcome constants
	EndMsg       byte   // 'E', 'C', 'X', 'D' or 'U' that ended the life; 0 if open
	FilledShares uint32
	Fills        int
	FirstFillNs  int64 // delay to the first fill; -1 if none
	LifeNs       uint64
	ThroughNs    int64 // delay to the first own-side fill at a worse price while alive; -1 if none
}

// queueState is the per-order state kept while an order is alive. It stays
// small: a busy symbol has tens of thousands of live orders.
type queueState struct {
	joinNs, firstFill, through uint64 // set once fills > 0 and jumped respectively
	aheadShares                uint64
	bestShares, oppShares      uint64
	relTicks, spreadTicks      int32
	aheadOrders                int32
	fills                      int32
	price, shares, filled      uint32
	side, class                byte
	replace, jumped, spreadOK  bool // jumped: through is set
}

// QueueTracker applies messages to a Book and follows the orders that join
// while tracking is on. Rows are passed to Emit when each life ends.
type QueueTracker struct {
	Book  *Book
	Emit  func(QueueRow)
	live  map[uint64]queueState
	Peak  int // most orders tracked at once
	Joins int
}

func NewQueueTracker(b *Book, emit func(QueueRow)) *QueueTracker {
	return &QueueTracker{Book: b, Emit: emit, live: map[uint64]queueState{}}
}

// Live is the number of tracked orders still resting.
func (q *QueueTracker) Live() int { return len(q.live) }

// Tick is the minimum displayed price increment, in units of 1/10,000 dollar:
// one cent at or above one dollar, otherwise 1/100 cent.
func Tick(price uint32) int64 {
	if price >= 10000 {
		return 100
	}
	return 1
}

var classCode = map[byte]string{'i': JoinImprove, 'b': JoinBest, '1': JoinBehind1, 'd': JoinDeeper, 'e': JoinEmpty}

// Apply applies m to the book. When track is true a displayed add ('A', 'F')
// or the new order of a replace ('U') starts a tracked life. Messages that end
// or fill tracked orders update them whatever track is.
func (q *QueueTracker) Apply(m Message, track bool) (Execution, bool, error) {
	b := q.Book
	switch m.Type {
	case 'E', 'C', 'X', 'D', 'U':
		// Before the book changes: the order may be removed and its storage reused.
		if o := b.orders[m.Ref]; o != nil && o.locate == m.Locate {
			if (m.Type == 'E' || m.Type == 'C') && len(q.live) > 0 {
				q.through(o, m.Timestamp)
			}
			if s, ok := q.live[m.Ref]; ok {
				q.update(m, o, s)
			}
		}
	}
	e, ok, err := b.Apply(m)
	if err != nil || !track {
		return e, ok, err
	}
	switch m.Type {
	case 'A', 'F':
		q.join(m.Ref, m.Timestamp, false)
	case 'U':
		q.join(m.NewRef, m.Timestamp, true)
	}
	return e, ok, nil
}

// update records a fill, cancel or replace of a tracked order before the book applies it.
func (q *QueueTracker) update(m Message, o *order, s queueState) {
	end := false
	switch m.Type {
	case 'E', 'C':
		if s.fills == 0 {
			s.firstFill = m.Timestamp
		}
		s.fills++
		s.filled += m.Shares
		end = m.Shares >= o.shares
	case 'X':
		end = m.Shares >= o.shares
	case 'D', 'U':
		end = true
	}
	if !end {
		q.live[m.Ref] = s
		return
	}
	delete(q.live, m.Ref)
	outcome := Cancelled
	switch {
	case m.Type == 'E' || m.Type == 'C':
		outcome = Filled
	case s.filled > 0:
		outcome = PartlyCancelled
	}
	q.emit(s, outcome, m.Type, m.Timestamp)
}

// through marks tracked orders on the filled order's side resting at a better
// price than the fill: the queue was jumped or the level traded through. With
// strict price priority no such level exists, so this usually costs nothing.
func (q *QueueTracker) through(o *order, ts uint64) {
	h := o.lvl.half
	r := h.rank(o.price)
	for i := len(h.ranks) - 1; i >= 0 && h.ranks[i] > r; i-- {
		for p := h.levels[h.rank(h.ranks[i])].head; p != nil; p = p.next {
			if s, ok := q.live[p.ref]; ok && !s.jumped {
				s.through, s.jumped = ts, true
				q.live[p.ref] = s
			}
		}
	}
}

// join starts tracking an order the book has just added at the back of its level.
func (q *QueueTracker) join(ref, ts uint64, replace bool) {
	b := q.Book
	o := b.orders[ref]
	if o == nil {
		return
	}
	h := o.lvl.half
	tick := Tick(o.price)
	s := queueState{joinNs: ts, price: o.price, shares: o.shares, side: o.side, replace: replace,
		aheadShares: o.lvl.shares - uint64(o.shares), aheadOrders: int32(o.lvl.count - 1)}
	// The own-side best before the join: unchanged unless this order opened a new best level.
	var best uint32
	hasBest := true
	switch {
	case o.lvl.count > 1 || h.best != o.price:
		best = h.best
	case len(h.ranks) >= 2:
		best = h.rank(h.ranks[len(h.ranks)-2])
	default:
		hasBest = false
	}
	if hasBest {
		s.bestShares = h.levels[best].shares
		if best == o.price {
			s.bestShares -= uint64(o.shares)
		}
		diff := int64(best) - int64(o.price) // positive: behind the best
		if o.side == 'S' {
			diff = -diff
		}
		s.relTicks = int32(diff / tick)
		switch {
		case diff < 0:
			s.class = 'i'
		case diff == 0:
			s.class = 'b'
		case diff <= tick:
			s.class = '1'
		default:
			s.class = 'd'
		}
	} else {
		s.class = 'e'
	}
	opp := &b.sides[uint32(o.locate)][0]
	if o.side == 'B' {
		opp = &b.sides[uint32(o.locate)][1]
	}
	if opp.has {
		s.oppShares = opp.levels[opp.best].shares
		if hasBest {
			spread := int64(opp.best) - int64(best)
			if o.side == 'S' {
				spread = -spread
			}
			s.spreadTicks, s.spreadOK = int32(spread/tick), true
		}
	}
	q.live[ref] = s
	q.Joins++
	if len(q.live) > q.Peak {
		q.Peak = len(q.live)
	}
}

func (q *QueueTracker) emit(s queueState, outcome string, end byte, ts uint64) {
	if q.Emit == nil {
		return
	}
	r := QueueRow{JoinNs: s.joinNs, Side: s.side, Price: s.price, RelTicks: int64(s.relTicks),
		JoinClass: classCode[s.class], AheadShares: s.aheadShares, AheadOrders: int(s.aheadOrders),
		BestShares: s.bestShares, OppShares: s.oppShares, SpreadTicks: int64(s.spreadTicks), SpreadOK: s.spreadOK,
		Shares: s.shares, Replace: s.replace, Outcome: outcome, EndMsg: end,
		FilledShares: s.filled, Fills: int(s.fills), FirstFillNs: -1, LifeNs: ts - s.joinNs, ThroughNs: -1}
	if s.fills > 0 {
		r.FirstFillNs = int64(s.firstFill - s.joinNs)
	}
	if s.jumped {
		r.ThroughNs = int64(s.through - s.joinNs)
	}
	q.Emit(r)
}

// Close ends every tracked order still resting as open (censored) at ts, in
// join order, and stops following them.
func (q *QueueTracker) Close(ts uint64) {
	refs := make([]uint64, 0, len(q.live))
	for ref := range q.live {
		refs = append(refs, ref)
	}
	// Deterministic output: by join time, then reference.
	slices.SortFunc(refs, func(a, b uint64) int {
		return cmp.Or(cmp.Compare(q.live[a].joinNs, q.live[b].joinNs), cmp.Compare(a, b))
	})
	for _, ref := range refs {
		q.emit(q.live[ref], Open, 0, ts)
	}
	clear(q.live)
}
