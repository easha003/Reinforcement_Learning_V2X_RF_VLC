#!/usr/bin/env python3
"""Plot the frozen, audited one-time independent synthetic test comparison."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze_paper_three_arm_independent import analyze
from verify_paper_three_arm_test_freeze import DECLARATION

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/evaluations/paper_three_arm_independent_v1"
FIGURE = ROOT / "artifacts/figures/paper_independent_frontier_v1.pdf"


def main() -> None:
    recorded = json.loads((OUTPUT / "analysis.json").read_text(encoding="utf-8"))
    checked = analyze(ROOT)
    if checked != recorded:
        raise ValueError("independent figure inputs differ from audited analysis")
    spec = json.loads((ROOT / DECLARATION).read_text(encoding="utf-8"))
    policies = recorded["per_policy_by_density"]
    plt.rcParams.update({"font.family": "sans-serif", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 3.05), sharey=True)
    for axis, density in zip(axes, ("10", "20", "30"), strict=True):
        for name, label, color, marker in (
            (spec["heuristic_policy"], "Simple geometry heuristic", "#34815f", "s"),
            (spec["causal_policy"], "Calibrated causal reference", "#2863a6", "D"),
        ):
            row = policies[name][density]
            axis.scatter(
                row["rf_reservations"], row["conditional_miss"],
                color=color, marker=marker, s=75, label=label, zorder=5,
            )
        for arm, color, marker, label in (
            ("unguided", "#dc8424", "o", "Unguided PPO, five seeds"),
            ("guided", "#8d789f", "x", "Guided PPO, five seeds"),
        ):
            rows = [
                policies[item["policy"]][density]
                for key, item in spec["selected_checkpoints"].items()
                if key.startswith(f"{arm}-")
            ]
            if len(rows) != 5:
                raise ValueError(f"five frozen {arm} policies required")
            axis.scatter(
                [row["rf_reservations"] for row in rows],
                [row["conditional_miss"] for row in rows],
                color=color, marker=marker, s=45, alpha=0.9, label=label, zorder=4,
            )
        axis.axhline(
            spec["miss_budget_per_density"], color="#505050", linestyle="--",
            linewidth=1, zorder=1,
        )
        axis.set_title(f"Density {density}", fontsize=9)
        axis.set_xlabel("RF reservations / packet", fontsize=8.5)
        axis.set_yscale("log")
        axis.tick_params(labelsize=8)
        axis.grid(True, alpha=0.2, zorder=0)
    axes[0].set_ylabel("Conditional deadline-miss probability", fontsize=8.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=2, fontsize=8,
        frameon=False, bbox_to_anchor=(0.5, 1.01),
    )
    fig.text(
        0.5, 0.01,
        "Dashed line: exploratory 0.005 miss budget at each density.",
        ha="center", fontsize=7.5,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.79), w_pad=0.6)
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, bbox_inches="tight")
    plt.close(fig)
    print(FIGURE)


if __name__ == "__main__":
    main()
