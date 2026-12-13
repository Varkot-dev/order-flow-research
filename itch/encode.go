package itch

import "encoding/binary"

// Append writes m as a length-prefixed frame. It inverts Reader.Next for the
// parsed types and is used to build synthetic sessions for tests.
func Append(dst []byte, m Message) []byte {
	n, ok := msgLen[m.Type]
	if !ok {
		panic("itch: cannot encode type " + string(m.Type))
	}
	be := binary.BigEndian
	b := make([]byte, n)
	b[0] = m.Type
	be.PutUint16(b[1:3], m.Locate)
	for i := 0; i < 6; i++ {
		b[5+i] = byte(m.Timestamp >> (40 - 8*i))
	}
	pad := func(dst []byte, s string) {
		copy(dst, s)
		for i := len(s); i < len(dst); i++ {
			dst[i] = ' '
		}
	}
	switch m.Type {
	case 'S':
		b[11] = m.Event
	case 'R':
		pad(b[11:19], m.Stock)
	case 'A', 'F':
		be.PutUint64(b[11:19], m.Ref)
		b[19] = m.Side
		be.PutUint32(b[20:24], m.Shares)
		pad(b[24:32], m.Stock)
		be.PutUint32(b[32:36], m.Price)
	case 'E', 'C':
		be.PutUint64(b[11:19], m.Ref)
		be.PutUint32(b[19:23], m.Shares)
		be.PutUint64(b[23:31], m.Match)
		if m.Type == 'C' {
			b[31] = m.Printable
			be.PutUint32(b[32:36], m.Price)
		}
	case 'X':
		be.PutUint64(b[11:19], m.Ref)
		be.PutUint32(b[19:23], m.Shares)
	case 'D':
		be.PutUint64(b[11:19], m.Ref)
	case 'U':
		be.PutUint64(b[11:19], m.Ref)
		be.PutUint64(b[19:27], m.NewRef)
		be.PutUint32(b[27:31], m.Shares)
		be.PutUint32(b[31:35], m.Price)
	case 'P':
		be.PutUint64(b[11:19], m.Ref)
		b[19] = m.Side
		be.PutUint32(b[20:24], m.Shares)
		pad(b[24:32], m.Stock)
		be.PutUint32(b[32:36], m.Price)
		be.PutUint64(b[36:44], m.Match)
	}
	dst = be.AppendUint16(dst, uint16(n))
	return append(dst, b...)
}
