package main

import (
	"math"
	"testing"
)

// Exact unrounded Bellman tree for short horizons, independent of the grid.
func tree(n int, x, sign, beta, p float64) float64 {
	if n == 0 {
		return 0
	}
	best := math.Inf(1)
	for a := 0; a < 4; a++ {
		residual := x / math.Exp(float64(a)/12)
		y := (residual + 1) / math.Exp(float64(4-a)/12)
		loss := .2*residual + beta*sign*float64(a)
		loss += p*tree(n-1, y, sign, beta, p) + (1-p)*tree(n-1, y, -sign, beta, p)
		best = math.Min(loss, best)
	}
	return best
}
func TestBounds(t *testing.T) {
	for _, p := range []float64{0, .5, .75, 1} {
		for _, beta := range []float64{-.02, 0, .02, .1} {
			for n := 1; n <= 5; n++ {
				exact := .5 + (tree(n, 0, 1, beta, p)+tree(n, 0, -1, beta, p))/(2*float64(n))
				previous := math.Inf(1)
				for _, r := range []int{16, 64, 256} {
					lo, _ := solve(n, r, beta, p, false)
					hi, _ := solve(n, r, beta, p, true)
					if lo > exact+1e-12 || hi < exact-1e-12 || hi-lo > previous+1e-12 {
						t.Fatalf("n=%d p=%g beta=%g bounds=[%g,%g] exact=%g", n, p, beta, lo, hi, exact)
					}
					previous = hi - lo
				}
			}
		}
	}
}
