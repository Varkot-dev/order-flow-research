// Solve a sign-conditioned finite-horizon execution problem by backward induction.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
)

type Solution struct {
	Blocks     int
	Resolution int
	Drift      float64
	Stay       float64
	Lower      float64
	Upper      float64
	Actions    [][]int
}

// State is residual impact before the first slot in a block, in lots.
// Even a last-slot fill in every block leaves less than four lots at the next start.
func solve(blocks, resolution int, drift, stay float64, roundUp bool) (float64, [][]int) {
	size := 4*resolution + 1
	step := 1 / float64(resolution)
	var decay, addition [4]float64
	for a := range decay {
		decay[a] = math.Exp(-float64(a) / 12)
		addition[a] = math.Exp(-float64(4-a) / 12)
	}
	carry := math.Exp(-4. / 12)
	transitions := make([][4]int, size)
	for i := range transitions {
		for a := range decay {
			y := float64(i)*carry + addition[a]*float64(resolution)
			if roundUp {
				y = math.Ceil(y)
			}
			transitions[i][a] = int(y)
		}
	}
	next := make([]float64, 2*size)
	curr := make([]float64, 2*size)
	var actions [][]int
	if roundUp {
		actions = make([][]int, blocks)
	}
	for t := blocks - 1; t >= 0; t-- {
		if roundUp {
			actions[t] = make([]int, 2*size)
		}
		for sign := 0; sign < 2; sign++ {
			for i, targets := range transitions {
				best, choice := math.Inf(1), 0
				for a, j := range targets {
					current := .2*float64(i)*step*decay[a] + drift*float64((2*sign-1)*a)
					future := stay*next[sign*size+j] + (1-stay)*next[(1-sign)*size+j]
					if current+future < best {
						best, choice = current+future, a
					}
				}
				curr[sign*size+i] = best
				if roundUp {
					actions[t][sign*size+i] = choice
				}
			}
		}
		curr, next = next, curr
	}
	return .5 + (next[0]+next[size])/(2*float64(blocks)), actions
}

func main() {
	blocks := flag.Int("blocks", 24, "one fill per four-event block")
	res := flag.Int("resolution", 1024, "grid points per residual lot")
	drift := flag.Float64("drift", .02, "conditional drift in bps per event")
	stay := flag.Float64("stay", .75, "probability of retaining the sign")
	flag.Parse()
	if *blocks < 1 || *blocks > 24 || *res < 8 || *res > 32768 || math.IsNaN(*stay) || *stay < 0 || *stay > 1 || math.IsNaN(*drift) || math.Abs(*drift) > 1 {
		fmt.Fprintln(os.Stderr, "invalid model parameters")
		os.Exit(2)
	}
	lo, _ := solve(*blocks, *res, *drift, *stay, false)
	hi, actions := solve(*blocks, *res, *drift, *stay, true)
	if err := json.NewEncoder(os.Stdout).Encode(Solution{*blocks, *res, *drift, *stay, lo, hi, actions}); err != nil {
		panic(err)
	}
}
