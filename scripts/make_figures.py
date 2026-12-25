"""Regenerate the README figures from the committed aggregate results.

Reads only results/comparison.json and control/results.json. No raw data.
Usage: python scripts/make_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GRAY, INK = "#2a6fbb", "#d9822b", "#8a8f98", "#22262b"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRAY, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e8eb",
    "grid.linewidth": 0.8, "axes.axisbelow": True,
})


def paired_effects():
    d = json.load(open(ROOT / "results" / "comparison.json"))["paired"]["adaptive_minus_even"]
    rows = [("Early alerts (percentage points)", d["alert_pp"]),
            ("Mean cost (basis points)", d["cost_bps"])]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.6))
    for ax, (label, (est, lo, hi)) in zip(axes, rows):
        ax.axvline(0, color=GRAY, lw=1)
        ax.errorbar([est], [0], xerr=[[est - lo], [hi - est]], fmt="o", color=BLUE,
                    capsize=4, lw=2, ms=7)
        ax.set_yticks([])
        ax.set_xlabel(label)
        pad = (hi - lo) * 0.3
        ax.set_xlim(lo - pad, hi + pad)
        ax.text(est, 0.14, f"{est:+.4g}", ha="left", color=INK, fontsize=9)
        ax.text(lo, -0.22, f"{lo:+.4g}", ha="center", color=GRAY, fontsize=8)
        ax.text(hi, -0.22, f"{hi:+.4g}", ha="center", color=GRAY, fontsize=8)
        ax.set_ylim(-0.4, 0.4)
    fig.suptitle("Adaptive minus even spacing, 5,120 simulated parent orders (95% interval)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "adaptive_vs_even.png", dpi=160)
    plt.close(fig)


def stale_signal():
    d = json.load(open(ROOT / "control" / "results.json"))
    sc = d["scenarios"]
    keys = ["fresh", "one_block_late", "two_blocks_late", "three_blocks_late", "no_signal"]
    labels = ["Fresh", "1 block\nlate", "2 blocks\nlate", "3 blocks\nlate", "No\nsignal"]
    frozen = [sc[k]["mean_cost_bps"] for k in keys]
    refit = [sc[k]["refit_cost_bps"] for k in keys]
    static = d["static_bps"]
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    x = range(len(keys))
    ax.axhline(static, color=GRAY, lw=1.6, ls="--")
    ax.text(4.2, static + 0.0012, "best fixed schedule", va="center", ha="left", color=INK, fontsize=9)
    ax.plot(x, frozen, "-o", color=ORANGE, lw=2, ms=6)
    ax.plot(x, refit, "-o", color=BLUE, lw=2, ms=6)
    ax.text(4.2, frozen[-1], "frozen policy", va="center", ha="left", color=ORANGE, fontsize=9)
    ax.text(4.2, refit[-1] - 0.0014, "re-optimized\nfor known drift", va="top", ha="left",
            color=BLUE, fontsize=9)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.3, 5.6)
    ax.set_ylabel("Expected shortfall (bps)")
    ax.set_title("Synthetic model: the frozen policy beats the fixed schedule through one block of delay, not two",
                 fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "stale_signal.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    paired_effects()
    stale_signal()
