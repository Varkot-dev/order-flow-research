// Package itch decodes Nasdaq TotalView-ITCH 5.0 messages and rebuilds the
// displayed limit order book, including the FIFO queue at every price level.
//
// The input is the framing used by Nasdaq's historical binary files: each
// message is preceded by a 2-byte big-endian length. Only the message types
// needed to rebuild the book and sign trades are parsed; every other type is
// skipped using its length prefix.
package itch

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
)

// Lengths of the parsed message types, including the type byte.
var msgLen = map[byte]int{
	'S': 12, // system event
	'R': 39, // stock directory
	'A': 36, // add order, no attribution
	'F': 40, // add order with MPID attribution
	'E': 31, // order executed
	'C': 36, // order executed with price
	'X': 23, // order cancel (partial)
	'D': 19, // order delete
	'U': 35, // order replace
	'P': 44, // non-displayed (hidden) trade
}

// frameLen is msgLen as a table: the map's generic byte hash was a hot spot.
var frameLen = func() (t [256]uint8) {
	for typ, n := range msgLen {
		t[typ] = uint8(n)
	}
	return
}()

// Message is a decoded ITCH message. Fields not used by a type are zero.
// Prices carry four implied decimal places, as on the wire.
type Message struct {
	Type      byte
	Locate    uint16
	Timestamp uint64 // nanoseconds since midnight
	Ref       uint64 // order reference; original reference for 'U'
	NewRef    uint64 // replacement reference for 'U'
	Side      byte   // 'B' or 'S' for 'A', 'F' and 'P'
	Shares    uint32 // added, executed, cancelled or replacement shares
	Price     uint32
	Match     uint64
	Stock     string // trimmed symbol for 'R', 'A', 'F' and 'P'
	Event     byte   // system event code for 'S'
	Printable byte   // 'Y' or 'N' for 'C'
}

// ErrTruncated reports a stream that ends inside a message.
var ErrTruncated = errors.New("itch: truncated message")

// Reader decodes length-prefixed ITCH messages from a stream.
type Reader struct {
	r       *bufio.Reader
	syms    map[string]string // interned symbols: one allocation per distinct Stock
	Skipped map[byte]int      // count of unparsed message types
}

// NewReader buffers r. The buffer holds the largest frame (2+65535 bytes), so
// Peek never fails with bufio.ErrBufferFull.
func NewReader(r io.Reader) *Reader {
	return &Reader{r: bufio.NewReaderSize(r, 1<<20), syms: map[string]string{}, Skipped: map[byte]int{}}
}

// Next returns the next parsed message. It returns io.EOF at a clean end of
// stream and ErrTruncated if the stream ends inside a frame.
func (d *Reader) Next() (Message, error) {
	for {
		// Frames are decoded in place in the bufio buffer. Bytes are discarded
		// as ReadFull would have consumed them, errors included.
		head, err := d.r.Peek(2)
		if err != nil {
			d.r.Discard(len(head))
			if err == io.EOF && len(head) > 0 {
				err = ErrTruncated
			}
			return Message{}, err
		}
		n := int(binary.BigEndian.Uint16(head))
		if n == 0 {
			d.r.Discard(2)
			return Message{}, fmt.Errorf("itch: zero-length frame")
		}
		frame, err := d.r.Peek(2 + n)
		if err != nil {
			d.r.Discard(len(frame))
			if err == io.EOF {
				err = ErrTruncated
			}
			return Message{}, err
		}
		body := frame[2:]
		want := int(frameLen[body[0]])
		if want == 0 {
			d.Skipped[body[0]]++
			d.r.Discard(len(frame))
			continue
		}
		if n != want {
			err = fmt.Errorf("itch: type %q has length %d, want %d", body[0], n, want)
			d.r.Discard(len(frame))
			return Message{}, err
		}
		m := parseSyms(body, d.syms)
		d.r.Discard(len(frame))
		return m, nil
	}
}

func u48(b []byte) uint64 {
	return uint64(b[0])<<40 | uint64(b[1])<<32 | uint64(b[2])<<24 | uint64(b[3])<<16 | uint64(b[4])<<8 | uint64(b[5])
}

// maxSyms bounds the intern table; Nasdaq lists about 12,000 symbols a day.
const maxSyms = 1 << 15

// stock returns the trimmed symbol, reusing an interned copy when syms has one.
func stock(b []byte, syms map[string]string) string {
	b = bytes.TrimRight(b, " ")
	if s, ok := syms[string(b)]; ok {
		return s
	}
	s := string(b)
	if syms != nil && len(syms) < maxSyms {
		syms[s] = s
	}
	return s
}

// parse assumes len(b) == msgLen[b[0]].
func parse(b []byte) Message { return parseSyms(b, nil) }

// parseSyms is parse with symbols interned in syms, which may be nil. The
// named result avoids copying the Message on return.
func parseSyms(b []byte, syms map[string]string) (m Message) {
	be := binary.BigEndian
	m.Type, m.Locate, m.Timestamp = b[0], be.Uint16(b[1:3]), u48(b[5:11])
	switch m.Type {
	case 'S':
		m.Event = b[11]
	case 'R':
		m.Stock = stock(b[11:19], syms)
	case 'A', 'F':
		m.Ref = be.Uint64(b[11:19])
		m.Side = b[19]
		m.Shares = be.Uint32(b[20:24])
		m.Stock = stock(b[24:32], syms)
		m.Price = be.Uint32(b[32:36])
	case 'E', 'C':
		m.Ref = be.Uint64(b[11:19])
		m.Shares = be.Uint32(b[19:23])
		m.Match = be.Uint64(b[23:31])
		if m.Type == 'C' {
			m.Printable = b[31]
			m.Price = be.Uint32(b[32:36])
		}
	case 'X':
		m.Ref = be.Uint64(b[11:19])
		m.Shares = be.Uint32(b[19:23])
	case 'D':
		m.Ref = be.Uint64(b[11:19])
	case 'U':
		m.Ref = be.Uint64(b[11:19])
		m.NewRef = be.Uint64(b[19:27])
		m.Shares = be.Uint32(b[27:31])
		m.Price = be.Uint32(b[31:35])
	case 'P':
		m.Ref = be.Uint64(b[11:19])
		m.Side = b[19]
		m.Shares = be.Uint32(b[20:24])
		m.Stock = stock(b[24:32], syms)
		m.Price = be.Uint32(b[32:36])
		m.Match = be.Uint64(b[36:44])
	}
	return m
}
