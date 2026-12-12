# Dynamic execution under signal delay

A Go Bellman solver chooses one fill per four-event block. Python evaluates each policy by propagating probability mass and residual impact. Across the 24-block model, a policy calibrated on fresh signs loses its advantage after two blocks of delay.

[Read the derivation and results](METHODS.md) or run `go test ./...` and `python control/evaluate.py` from the repository root.
