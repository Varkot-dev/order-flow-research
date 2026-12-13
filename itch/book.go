package itch

import "fmt"

// Orders at one price form a FIFO queue. Partial cancels and executions keep
// an order's place; a replace sends the new order to the back.
type order struct {
	ref        uint64
	locate     uint16
	side       byte
	price      uint32
	shares     uint32
	lvl        *level
	prev, next *order
}

type level struct {
	price      uint32
	shares     uint64
	count      int
	head, tail *order
}

type halfBook struct {
	levels map[uint32]*level
	best   uint32
	has    bool
	bid    bool
}

func (h *halfBook) better(a, b uint32) bool {
	if h.bid {
		return a > b
	}
	return a < b
}

func (h *halfBook) push(o *order) {
	l := h.levels[o.price]
	if l == nil {
		l = &level{price: o.price}
		h.levels[o.price] = l
		if !h.has || h.better(o.price, h.best) {
			h.best, h.has = o.price, true
		}
	}
	o.lvl, o.prev, o.next = l, l.tail, nil
	if l.tail != nil {
		l.tail.next = o
	} else {
		l.head = o
	}
	l.tail = o
	l.shares += uint64(o.shares)
	l.count++
}

func (h *halfBook) unlink(o *order) {
	l := o.lvl
	if o.prev != nil {
		o.prev.next = o.next
	} else {
		l.head = o.next
	}
	if o.next != nil {
		o.next.prev = o.prev
	} else {
		l.tail = o.prev
	}
	l.shares -= uint64(o.shares)
	l.count--
	if l.count == 0 {
		delete(h.levels, l.price)
		if l.price == h.best {
			// Rare relative to updates; a scan keeps the structure simple.
			h.has = false
			for p := range h.levels {
				if !h.has || h.better(p, h.best) {
					h.best, h.has = p, true
				}
			}
		}
	}
}

// Execution is one fill against a displayed resting order.
type Execution struct {
	Timestamp   uint64
	Locate      uint16
	Ref, Match  uint64
	Sign        int8 // +1 if the resting order was a sell (buyer-initiated), -1 otherwise
	Shares      uint32
	Price       uint32
	Printable   bool
	AheadShares uint64 // displayed shares queued in front of the resting order
	AheadOrders int
}

type Stats struct {
	Orphans    int // references to orders absent from the book
	Crossed    int // adds or replaces leaving best bid >= best ask
	Executions int
	AtHead     int // executions of the first order in its price queue
}

// Book is the displayed limit order book for every instrument it is fed.
type Book struct {
	orders map[uint64]*order
	sides  map[uint16]*[2]halfBook
	Stats  Stats
}

func NewBook() *Book {
	return &Book{orders: map[uint64]*order{}, sides: map[uint16]*[2]halfBook{}}
}

func (b *Book) half(locate uint16, side byte) (*halfBook, error) {
	if side != 'B' && side != 'S' {
		return nil, fmt.Errorf("itch: invalid side %q", side)
	}
	s := b.sides[locate]
	if s == nil {
		s = &[2]halfBook{{levels: map[uint32]*level{}, bid: true}, {levels: map[uint32]*level{}}}
		b.sides[locate] = s
	}
	if side == 'B' {
		return &s[0], nil
	}
	return &s[1], nil
}

// lookup is half without creating state, for read-only queries.
func (b *Book) lookup(locate uint16, side byte) *halfBook {
	s := b.sides[locate]
	if s == nil || (side != 'B' && side != 'S') {
		return nil
	}
	if side == 'B' {
		return &s[0]
	}
	return &s[1]
}

func (b *Book) add(ref uint64, locate uint16, side byte, price, shares uint32) error {
	if _, dup := b.orders[ref]; dup {
		return fmt.Errorf("itch: duplicate order %d", ref)
	}
	h, err := b.half(locate, side)
	if err != nil {
		return err
	}
	if shares == 0 {
		return fmt.Errorf("itch: order %d has no shares", ref)
	}
	o := &order{ref: ref, locate: locate, side: side, price: price, shares: shares}
	h.push(o)
	b.orders[ref] = o
	s := b.sides[locate]
	if s[0].has && s[1].has && s[0].best >= s[1].best {
		b.Stats.Crossed++
	}
	return nil
}

// reduce removes shares from an order, keeping its queue position.
func (b *Book) reduce(o *order, shares uint32) error {
	if shares > o.shares {
		return fmt.Errorf("itch: order %d has %d shares, cannot remove %d", o.ref, o.shares, shares)
	}
	o.shares -= shares
	o.lvl.shares -= uint64(shares)
	if o.shares == 0 {
		b.remove(o)
	}
	return nil
}

func (b *Book) remove(o *order) {
	h, _ := b.half(o.locate, o.side)
	h.unlink(o)
	delete(b.orders, o.ref)
}

func ahead(o *order) (shares uint64, n int) {
	for p := o.lvl.head; p != o; p = p.next {
		shares += uint64(p.shares)
		n++
	}
	return
}

// Apply updates the book. It returns an execution for 'E' and 'C' messages
// that match a resting order. Unknown order references are counted as
// orphans, which happens when a file starts mid-session.
func (b *Book) Apply(m Message) (Execution, bool, error) {
	switch m.Type {
	case 'A', 'F':
		return Execution{}, false, b.add(m.Ref, m.Locate, m.Side, m.Price, m.Shares)
	case 'E', 'C', 'X', 'D', 'U':
	default:
		return Execution{}, false, nil
	}
	o := b.orders[m.Ref]
	if o == nil {
		b.Stats.Orphans++
		return Execution{}, false, nil
	}
	if o.locate != m.Locate {
		return Execution{}, false, fmt.Errorf("itch: order %d locate %d, message %d", m.Ref, o.locate, m.Locate)
	}
	switch m.Type {
	case 'X':
		return Execution{}, false, b.reduce(o, m.Shares)
	case 'D':
		b.remove(o)
		return Execution{}, false, nil
	case 'U':
		// Validate first so a rejected replace leaves the original order in place.
		if _, dup := b.orders[m.NewRef]; dup || m.Shares == 0 {
			return Execution{}, false, fmt.Errorf("itch: invalid replace %d -> %d", m.Ref, m.NewRef)
		}
		side := o.side
		b.remove(o)
		return Execution{}, false, b.add(m.NewRef, m.Locate, side, m.Price, m.Shares)
	}
	if m.Shares == 0 {
		return Execution{}, false, fmt.Errorf("itch: execution of order %d has no shares", m.Ref)
	}
	e := Execution{Timestamp: m.Timestamp, Locate: m.Locate, Ref: m.Ref, Match: m.Match,
		Sign: 1, Shares: m.Shares, Price: o.price, Printable: m.Type == 'E' || m.Printable == 'Y'}
	if o.side == 'B' {
		e.Sign = -1
	}
	if m.Type == 'C' {
		e.Price = m.Price
	}
	e.AheadShares, e.AheadOrders = ahead(o)
	if err := b.reduce(o, m.Shares); err != nil {
		return Execution{}, false, err
	}
	b.Stats.Executions++
	if e.AheadOrders == 0 {
		b.Stats.AtHead++
	}
	return e, true, nil
}

// Best returns the best price and its displayed shares.
func (b *Book) Best(locate uint16, side byte) (price uint32, shares uint64, ok bool) {
	h := b.lookup(locate, side)
	if h == nil || !h.has {
		return 0, 0, false
	}
	l := h.levels[h.best]
	return l.price, l.shares, true
}

// Depth returns the displayed shares and order count at one price.
func (b *Book) Depth(locate uint16, side byte, price uint32) (shares uint64, orders int) {
	h := b.lookup(locate, side)
	if h == nil {
		return 0, 0
	}
	if l := h.levels[price]; l != nil {
		return l.shares, l.count
	}
	return 0, 0
}

// Ahead returns the displayed shares and orders queued in front of an order.
func (b *Book) Ahead(ref uint64) (shares uint64, orders int, ok bool) {
	o := b.orders[ref]
	if o == nil {
		return 0, 0, false
	}
	shares, orders = ahead(o)
	return shares, orders, true
}

// Len is the number of resting displayed orders.
func (b *Book) Len() int { return len(b.orders) }

// Trade groups consecutive executions with one timestamp and sign: the usual
// footprint of one marketable order sweeping several resting orders.
type Trade struct {
	Timestamp uint64
	Sign      int8
	Shares    uint64
	Fills     int
}

// Merge groups executions of one instrument in feed order.
func Merge(execs []Execution) []Trade {
	var out []Trade
	for _, e := range execs {
		if n := len(out); n > 0 && out[n-1].Timestamp == e.Timestamp && out[n-1].Sign == e.Sign {
			out[n-1].Shares += uint64(e.Shares)
			out[n-1].Fills++
			continue
		}
		out = append(out, Trade{e.Timestamp, e.Sign, uint64(e.Shares), 1})
	}
	return out
}
