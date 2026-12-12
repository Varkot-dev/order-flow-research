package main

import (
	"math"
	"math/rand"
	"slices"
	"testing"
)

func TestWindowWraparound(t *testing.T) {
	m := Model{[3]float64{1, 2, 3}, -1, .6}
	var d Detector
	var history []int8
	rng := rand.New(rand.NewSource(42))
	for i := 0; i < 4096; i++ {
		s := int8(2*rng.Intn(2) - 1)
		history = append(history, s)
		z := m.Bias
		for j, w := range windows {
			window := history[max(0, len(history)-w):]
			sum := 0
			for _, v := range window {
				sum += int(v)
			}
			z += m.Weights[j] * math.Abs(float64(sum)) / float64(len(window))
		}
		if math.Abs(d.Observe(s, m)-1/(1+math.Exp(-z))) > 1e-14 {
			t.Fatal(i)
		}
	}
}
func TestDeadlineAndCausality(t *testing.T) {
	r := Request{make([]int8, 160), -1, "adaptive"}
	for i := range r.Signs {
		r.Signs[i] = 1
	}
	m := Model{[3]float64{5, 1, 2}, 0, .55}
	a, err := replay(r, m)
	if err != nil || len(a.Fills) != 24 || a.Fills[0] != 3 {
		t.Fatal(err, a.Fills)
	}
	for j, tick := range a.Fills {
		if tick/4 != j {
			t.Fatal(tick)
		}
	}
	for i := 100; i < 160; i++ {
		r.Signs[i] = -1
	}
	b, _ := replay(r, m)
	if !slices.Equal(a.Scores[:100], b.Scores[:100]) || !slices.Equal(a.Fills[:9], b.Fills[:9]) {
		t.Fatal("future dependence")
	}
	r.Signs[0] = 0
	if _, err := replay(r, m); err == nil {
		t.Fatal("accepted invalid sign")
	}
}

var sink float64

func BenchmarkObserve(b *testing.B) {
	var d Detector
	m := Model{[3]float64{1, 2, 3}, -1, .6}
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		sink = d.Observe(int8(1-2*((i/7)%2)), m)
	}
}
