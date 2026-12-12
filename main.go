// Replay independent JSON lines. Each observation becomes visible after the fill decision.
package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
)

var windows = [...]int{8, 24, 64}

type Model struct {
	Weights   [3]float64
	Bias      float64
	Threshold float64
}
type Detector struct {
	ring  [64]int8
	sums  [3]int
	count int
}

func (d *Detector) Observe(sign int8, model Model) float64 {
	score := model.Bias
	for i, w := range windows {
		if d.count >= w {
			d.sums[i] -= int(d.ring[(d.count-w)%64])
		}
		d.sums[i] += int(sign)
		score += model.Weights[i] * (math.Abs(float64(d.sums[i])) / float64(min(w, d.count+1)))
	}
	d.ring[d.count%64] = sign
	d.count++
	return 1 / (1 + math.Exp(-score))
}

type Request struct {
	Signs  []int8
	Side   int8
	Policy string
}
type Result struct {
	Scores []float64
	Fills  []int
}

func replay(r Request, model Model) (Result, error) {
	if r.Policy != "score" && r.Policy != "even" && r.Policy != "adaptive" {
		return Result{}, fmt.Errorf("unknown policy %q", r.Policy)
	}
	if r.Policy != "score" && (len(r.Signs) != 160 || (r.Side != 1 && r.Side != -1)) {
		return Result{}, fmt.Errorf("execution needs 64 warmup + 96 events and side +/-1")
	}
	var detector Detector
	out := Result{Scores: make([]float64, len(r.Signs))}
	for i, sign := range r.Signs {
		if sign != 1 && sign != -1 {
			return Result{}, fmt.Errorf("invalid sign at %d", i)
		}
		t := i - 64
		if t >= 0 && r.Policy != "score" && len(out.Fills) == t/4 {
			// One child per block. Wait on elevated scores, with a hard deadline.
			fill := t%4 == 1
			if r.Policy == "adaptive" {
				fill = t%4 == 3 || out.Scores[i-1] < model.Threshold
			}
			if fill {
				sign = r.Side
				out.Fills = append(out.Fills, t)
			}
		}
		out.Scores[i] = detector.Observe(sign, model)
	}
	return out, nil
}

func run(input io.Reader, output io.Writer) error {
	if len(os.Args) != 2 {
		return fmt.Errorf("usage: replay model.json")
	}
	raw, err := os.ReadFile(os.Args[1])
	if err != nil {
		return err
	}
	var model Model
	if err = json.Unmarshal(raw, &model); err != nil {
		return err
	}
	if !(model.Threshold > 0 && model.Threshold < 1) {
		return fmt.Errorf("invalid threshold")
	}
	scanner := bufio.NewScanner(input)
	scanner.Buffer(make([]byte, 4096), 16<<20)
	enc := json.NewEncoder(output)
	for scanner.Scan() {
		var req Request
		if err := json.Unmarshal(scanner.Bytes(), &req); err != nil {
			return err
		}
		result, err := replay(req, model)
		if err != nil {
			return err
		}
		if err = enc.Encode(result); err != nil {
			return err
		}
	}
	return scanner.Err()
}
func main() {
	if err := run(os.Stdin, os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
