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
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"strings"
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
	buf     []byte
	Skipped map[byte]int // count of unparsed message types
}

func NewReader(r io.Reader) *Reader {
	return &Reader{r: bufio.NewReaderSize(r, 1<<20), buf: make([]byte, 0, 64), Skipped: map[byte]int{}}
}

// Next returns the next parsed message. It returns io.EOF at a clean end of
// stream and ErrTruncated if the stream ends inside a frame.
func (d *Reader) Next() (Message, error) {
	for {
		var head [2]byte
		if _, err := io.ReadFull(d.r, head[:]); err != nil {
			if err == io.ErrUnexpectedEOF {
				return Message{}, ErrTruncated
			}
			return Message{}, err
		}
		n := int(binary.BigEndian.Uint16(head[:]))
		if n == 0 {
			return Message{}, fmt.Errorf("itch: zero-length frame")
		}
		if cap(d.buf) < n {
			d.buf = make([]byte, n)
		}
		body := d.buf[:n]
		if _, err := io.ReadFull(d.r, body); err != nil {
			if err == io.EOF || err == io.ErrUnexpectedEOF {
				return Message{}, ErrTruncated
			}
			return Message{}, err
		}
		want, ok := msgLen[body[0]]
		if !ok {
			d.Skipped[body[0]]++
			continue
		}
		if n != want {
			return Message{}, fmt.Errorf("itch: type %q has length %d, want %d", body[0], n, want)
		}
		return parse(body), nil
	}
}

func u48(b []byte) uint64 {
	return uint64(b[0])<<40 | uint64(b[1])<<32 | uint64(b[2])<<24 | uint64(b[3])<<16 | uint64(b[4])<<8 | uint64(b[5])
}

func stock(b []byte) string { return strings.TrimRight(string(b), " ") }

// parse assumes len(b) == msgLen[b[0]].
func parse(b []byte) Message {
	be := binary.BigEndian
	m := Message{Type: b[0], Locate: be.Uint16(b[1:3]), Timestamp: u48(b[5:11])}
	switch m.Type {
	case 'S':
		m.Event = b[11]
	case 'R':
		m.Stock = stock(b[11:19])
	case 'A', 'F':
		m.Ref = be.Uint64(b[11:19])
		m.Side = b[19]
		m.Shares = be.Uint32(b[20:24])
		m.Stock = stock(b[24:32])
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
		m.Stock = stock(b[24:32])
		m.Price = be.Uint32(b[32:36])
		m.Match = be.Uint64(b[36:44])
	}
	return m
}
