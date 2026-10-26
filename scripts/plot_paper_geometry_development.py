#!/usr/bin/env python3
"""Plot the matched, development-only heuristic/causal/PPO comparison."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze_paper_geometry_development import analyze

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "artifacts/evaluations/paper_geometry_development_v1/analysis.json"
OUTPUT = ROOT / "artifacts/figures/paper_geometry_development_v1.pdf"


def main() -> None:
    checked = analyze(ROOT)
    if checked != json.loads(ANALYSIS.read_text(encoding="utf-8")):
        raise ValueError("geometry development figure inputs differ from audited analysis")
    policies = checked["by_policy"]
    names = checked["ppo_selected_checkpoint_names"]
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.55), sharey=True)
    for axis, density in zip(axes, ("10", "20", "30"), strict=True):
        for name, label, color, marker, size in (
            ("geometry-vlc-rf2", "Label-free heuristic", "#34815f", "s", 75),
            ("causal-t4-DUP-2", "Calibrated causal reference", "#2863a6", "D", 75),
        ):
            row = policies[name][density]
            axis.scatter(
                row["rf_reservations"], row["conditional_miss"],
                color=color, marker=marker, s=size, label=label, zorder=5,
            )
        for arm, color, marker, label in (
            ("unguided", "#dc8424", "o", "Unguided PPO, 5 seeds"),
            ("guided", "#8d789f", "x", "Guided PPO, 5 seeds"),
        ):
            rows = [
                policies[policy_name][density]
                for key, policy_name in names.items() if key.startswith(f"{arm}-")
            ]
            axis.scatter(
                [row["rf_reservations"] for row in rows],
                [row["conditional_miss"] for row in rows],
                color=color, marker=marker, s=45, alpha=0.9, label=label, zorder=4,
            )
        axis.axhline(0.005, color="#505050", linestyle="--", linewidth=1, zorder=1)
        axis.set_title(f"Density {density}")
        axis.set_xlabel("Reserved RF attempts / eligible packet")
        axis.set_yscale("log")
        axis.grid(True, alpha=0.2, zorder=0)
    axes[0].set_ylabel("Conditional deadline-miss probability")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, 1.04))
    fig.text(
        0.5, 0.01,
        "Previously examined development traces only; dashed line is the exploratory 5e-3 budget.",
        ha="center", fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.84))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, bbox_inches="tight")
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
