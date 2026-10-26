#!/usr/bin/env python3
"""Plot the P2 development-only miss/RF frontier without running simulation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
P2 = ROOT / "artifacts/evaluations/paper_causal_development_v1/result.json"
T3 = ROOT / "artifacts/evaluations/causal_teacher_t3/result.json"
OUTPUT = ROOT / "artifacts/figures/paper_development_frontier_v1.pdf"
P2_SHA256 = "66edac8ad3a3df4fda970a5cd68b11cf07f210040d6be3792d843365778c3820"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    if digest(P2) != P2_SHA256:
        raise ValueError("The frozen P2 result changed; inspect before plotting")
    p2 = json.loads(P2.read_text())
    if digest(T3) != p2["t3_comparator_result_sha256"]:
        raise ValueError("The T3 comparator changed; inspect before plotting")
    if not p2["development_only"] or p2["test_split_opened"]:
        raise ValueError("This plot is restricted to unopened-test development results")
    t3 = json.loads(T3.read_text())
    causal = p2["causal_finalist_results"]
    comparators = t3["results"]
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.75), sharey=True)
    styles = {
        "causal": dict(marker="D", color="#2361a0", label="Tuned causal rules"),
        "unguided": dict(marker="o", color="#d17a00", label="Unguided PPO checkpoints"),
        "guided": dict(marker="x", color="#8a8a8a", label="Stopped guided pilot"),
        "reference": dict(marker="s", color="#4f8a52", label="Earlier/fixed controls"),
    }
    for axis, density in zip(axes, ("10", "20", "30"), strict=True):
        for family, names, source in (
            ("causal", sorted(causal), causal),
            ("unguided", sorted(name for name in comparators if name.startswith("unguided-")), comparators),
            ("guided", sorted(name for name in comparators if name.startswith("guided-")), comparators),
            ("reference", ["causal", "fixed-dup4", "imitation"], comparators),
        ):
            records = [source[name][density] for name in names]
            axis.scatter(
                [item["rf_reservations"] for item in records],
                [item["conditional_miss"] for item in records],
                s=36 if family != "reference" else 28,
                alpha=0.85 if family != "guided" else 0.5,
                linewidths=1.2, zorder=3,
                **styles[family],
            )
        for budget, style in ((5e-3, "--"), (1e-2, ":")):
            axis.axhline(budget, color="#6c6c6c", linewidth=0.9, linestyle=style, zorder=1)
        axis.set_title(f"Density {density} vehicles/km")
        axis.set_xlabel("Reserved RF attempts / packet")
        axis.set_yscale("log")
        axis.set_xlim(0.3, 4.2)
        axis.set_ylim(5e-4, 1e-1)
        axis.grid(True, alpha=0.18, zorder=0)
        for family, record, marker in (
            ("Selected causal", causal["causal-t4-DUP-2"][density], "D"),
            ("PPO-009", comparators["unguided-009"][density], "o"),
        ):
            axis.scatter(
                [record["rf_reservations"]], [record["conditional_miss"]],
                s=100, marker=marker, facecolors="none", edgecolors="#222222",
                linewidths=1.15, label=family, zorder=5,
            )
    axes[0].set_ylabel("Conditional end-to-end deadline-miss probability")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, 1.025))
    fig.text(0.5, 0.005,
             "Development-only reused traces; one PPO seed. Dashed: 5e-3 exploratory budget; dotted: 1e-2 sensitivity.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.045, 1, 0.855))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, bbox_inches="tight")
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
