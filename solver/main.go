// Minimize expected cost + lambda * variance by a threshold graph cut.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
)

const scale = 1e12
const source = 0
const sink = 1

type graph [][]int64

func node(i, k int) int { return 2 + 3*i + k - 1 }

// Edmonds-Karp on the residual capacity matrix. With 74 vertices the dense
// representation keeps reverse arcs simple and avoids any external dependency.
func (g graph) cut() ([]bool, int64) {
	var flow int64
	for {
		seen := make([]bool, len(g))
		seen[source] = true
		parent := make([]int, len(g))
		queue := []int{source}
		for len(queue) > 0 {
			u := queue[0]
			queue = queue[1:]
			for v, c := range g[u] {
				if c > 0 && !seen[v] {
					seen[v] = true
					parent[v] = u
					queue = append(queue, v)
				}
			}
		}
		if !seen[sink] {
			return seen, flow
		}
		amount := int64(math.MaxInt64)
		for v := sink; v != source; v = parent[v] {
			amount = min(amount, g[parent[v]][v])
		}
		for v := sink; v != source; v = parent[v] {
			u := parent[v]
			g[u][v] -= amount
			g[v][u] += amount
		}
		flow += amount
	}
}

type Solution struct {
	Ticks      []int
	Lambda     float64
	LowerBound float64
}

func solve(n int, lambda float64) Solution {
	g := make(graph, 2+3*n)
	for i := range g {
		g[i] = make([]int64, len(g))
	}
	unary := make([]float64, len(g))
	constant := 0.
	for i := 0; i < n; i++ {
		slope := lambda * .45 * .45 * float64(2*(n-i)-1) / float64(n*n)
		constant += float64(4*i) * slope
		for k := 1; k <= 3; k++ {
			unary[node(i, k)] += slope
			if k > 1 {
				g[node(i, k)][node(i, k-1)] = 1 << 55
			}
		}
		for j := i + 1; j < n; j++ {
			impact := func(a, b int) float64 { return .2 / float64(n) * math.Exp(-float64(4*(j-i)+b-a)/12) }
			constant += impact(0, 0)
			for k := 1; k <= 3; k++ {
				unary[node(i, k)] += impact(k, 0) - impact(k-1, 0)
				unary[node(j, k)] += impact(0, k) - impact(0, k-1)
				for l := 1; l <= 3; l++ {
					// Mixed differences are negative. -c*x*y = c*x*(1-y) - c*x.
					c := impact(k-1, l) + impact(k, l-1) - impact(k, l) - impact(k-1, l-1)
					if c < 0 {
						panic("non-submodular impact")
					}
					g[node(i, k)][node(j, l)] = int64(math.Round(c * scale))
					unary[node(i, k)] -= c
				}
			}
		}
	}
	for v, c := range unary {
		if c < 0 {
			constant += c
			g[source][v] = int64(math.Round(-c * scale))
		} else {
			g[v][sink] = int64(math.Round(c * scale))
		}
	}
	selected, flow := g.cut()
	ticks := make([]int, n)
	for i := range ticks {
		ticks[i] = 4 * i
		for k := 1; k <= 3; k++ {
			if selected[node(i, k)] {
				ticks[i]++
			}
		}
	}
	// Each finite arc contributes at most 0.5/scale rounding error.
	arcs := 3*n + 9*n*(n-1)/2
	return Solution{ticks, lambda, .5 + constant + (float64(flow)-.5*float64(arcs))/scale - 1e-11}
}
func main() {
	n := flag.Int("n", 24, "number of four-event blocks (1..24)")
	lambda := flag.Float64("lambda", 0, "variance penalty in inverse basis points (0..1)")
	flag.Parse()
	if *n < 1 || *n > 24 || *lambda < 0 || *lambda > 1 || math.IsNaN(*lambda) {
		fmt.Fprintln(os.Stderr, "invalid block count or penalty")
		os.Exit(2)
	}
	if err := json.NewEncoder(os.Stdout).Encode(solve(*n, *lambda)); err != nil {
		panic(err)
	}
}
