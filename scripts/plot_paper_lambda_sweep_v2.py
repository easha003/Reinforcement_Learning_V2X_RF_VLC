#!/usr/bin/env python3
"""Test-trace miss-versus-RF frontier for lambda sweep v2 (seeds, long run, causal)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "artifacts/evaluations/paper_lambda_sweep_v2/analysis.json"
OUTPUT = ROOT / "artifacts/figures/paper_lambda_sweep_test_frontier_v2"
PPO_COLOR = "#2a78d6"
CAUSAL_COLOR = "#eb6834"
INK = "#2b2b2b"
MUTED = "#8a8a85"
BUDGET = 0.005
CURVE = (
    ("lambda10 (s1101, existing)", "λ=10"),
    ("lambda30 (3 seeds, 300k)", "λ=30"),
    ("lambda100 (3 seeds, 300k)", "λ=100"),
    ("lambda300 (s1101)", "λ=300"),
)
SEED_RUNS = (
    "lambda30-seed1101", "lambda30-seed1102", "lambda30-seed1103",
    "lambda100-seed1101", "lambda100-seed1102", "lambda100-seed1103",
)
LONG = "lambda30 long (s1101, 1M)"


def main() -> None:
    test = json.loads(ANALYSIS.read_text())["test"]
    groups, runs, causal = test["groups"], test["runs"], test["causal"]
    plt.rcParams.update({
        "font.family": "serif", "font.size": 7, "legend.fontsize": 7,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
    })
    figure, axes = plt.subplots(1, 3, figsize=(7.16, 2.3), sharey=True)
    for index, (axis, density) in enumerate(zip(axes, ("10", "20", "30"), strict=True)):
        axis.axhline(BUDGET * 1e3, color=MUTED, linestyle=(0, (4, 3)), linewidth=1)
        if index == 0:
            axis.text(0.98, BUDGET * 1e3, "0.005 budget", color=MUTED, ha="right",
                      va="bottom", transform=axis.get_yaxis_transform())
        for run in SEED_RUNS:
            row = runs[run]
            axis.scatter(row["rf"][index], row["miss"][index] * 1e3, s=10, marker="o",
                         facecolor="white", edgecolor=PPO_COLOR, linewidth=0.8, zorder=2)
        xs = [groups[key]["rf"][index] for key, _ in CURVE]
        ys = [groups[key]["miss"][index] * 1e3 for key, _ in CURVE]
        axis.plot(xs, ys, color=PPO_COLOR, linewidth=2, zorder=3)
        for (key, label), x, y in zip(CURVE, xs, ys, strict=True):
            feasible = groups[key]["feasible_at_5e3"]
            axis.scatter(x, y, s=28, marker="o", zorder=4, linewidth=1.5,
                         facecolor=PPO_COLOR if feasible else "white", edgecolor=PPO_COLOR)
            axis.annotate(label, (x, y), textcoords="offset points", xytext=(4, 4), color=INK)
        long = groups[LONG]
        axis.scatter(long["rf"][index], long["miss"][index] * 1e3, s=46, marker="D", zorder=5,
                     facecolor=PPO_COLOR, edgecolor=INK, linewidth=1.0)
        miss, rf = causal[density]
        axis.scatter(rf, miss * 1e3, s=40, marker="s", zorder=5,
                     facecolor=CAUSAL_COLOR, edgecolor=INK, linewidth=1.2)
        axis.set_title(f"Density {density} veh/lane-km (test)", color=INK)
        axis.set_xlabel("Reserved RF attempts per packet")
        axis.grid(color="#e6e6e3", linewidth=0.6)
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    axes[0].set_ylabel(r"Conditional miss ($\times10^{-3}$)")
    handles = [
        plt.Line2D([], [], color=PPO_COLOR, marker="o", linewidth=2, markersize=5,
                   label="PPO, fixed λ (seed mean; filled: meets budget)"),
        plt.Line2D([], [], color=PPO_COLOR, marker="o", linewidth=0, markersize=3,
                   markerfacecolor="white", label="Individual seeds"),
        plt.Line2D([], [], color=PPO_COLOR, marker="D", linewidth=0, markersize=5,
                   markeredgecolor=INK, label="PPO λ=30, 1M transitions"),
        plt.Line2D([], [], color=CAUSAL_COLOR, marker="s", linewidth=0, markersize=6,
                   markeredgecolor=INK, label="Causal rule t4-DUP-2"),
    ]
    figure.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
                  bbox_to_anchor=(0.5, 1.05))
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        figure.savefig(OUTPUT.with_suffix(suffix), dpi=300, bbox_inches="tight")
    print(OUTPUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
