#!/usr/bin/env python3
"""Per-density miss-versus-RF frontier: fixed-lambda PPO against causal rules (development)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "artifacts/evaluations/paper_lambda_sweep_v1/analysis.json"
CAUSAL_DEV = ROOT / "artifacts/evaluations/paper_causal_development_v1/result.json"
T3 = ROOT / "artifacts/evaluations/causal_teacher_t3/result.json"
OUTPUT = ROOT / "artifacts/figures/paper_lambda_sweep_frontier_v1"
PPO_COLOR = "#2a78d6"
CAUSAL_COLOR = "#eb6834"
INK = "#2b2b2b"
MUTED = "#8a8a85"
BUDGET = 0.005
DENSITIES = ("10", "20", "30")


def causal_points() -> dict[str, dict[str, tuple[float, float]]]:
    finalists = json.loads(CAUSAL_DEV.read_text())["causal_finalist_results"]
    original = json.loads(T3.read_text())["results"]["causal"]
    rows = {name: result.get("densities", result) for name, result in finalists.items()}
    rows["causal (original)"] = original
    return {
        name: {d: (row[d]["rf_reservations"], row[d]["conditional_miss"]) for d in DENSITIES}
        for name, row in rows.items()
    }


def main() -> None:
    analysis = json.loads(ANALYSIS.read_text())
    ppo = []
    for penalty, point in sorted(analysis["lambdas"].items(), key=lambda item: int(item[0])):
        row = point["checkpoints"][point["selection"]["selected"]]
        ppo.append((int(penalty), row["rf"], row["miss"], row["feasible_at_5e3"]))
    causal = causal_points()
    plt.rcParams.update({
        "font.family": "serif", "font.size": 7, "axes.labelsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
    })
    figure, axes = plt.subplots(1, 3, figsize=(7.16, 2.3), sharey=True)
    for index, (axis, density) in enumerate(zip(axes, DENSITIES, strict=True)):
        axis.axhline(BUDGET * 1e3, color=MUTED, linestyle=(0, (4, 3)), linewidth=1)
        if index == 0:
            axis.text(0.98, BUDGET * 1e3, "0.005 budget", color=MUTED, ha="right",
                      va="bottom", transform=axis.get_yaxis_transform())
        xs = [rf[index] for _, rf, _, _ in ppo]
        ys = [miss[index] * 1e3 for _, _, miss, _ in ppo]
        axis.plot(xs, ys, color=PPO_COLOR, linewidth=2, zorder=2)
        for penalty, rf, miss, feasible in ppo:
            axis.scatter(
                rf[index], miss[index] * 1e3, s=28, marker="o", zorder=3,
                facecolor=PPO_COLOR if feasible else "white",
                edgecolor=PPO_COLOR, linewidth=1.5,
            )
            axis.annotate(f"λ={penalty}", (rf[index], miss[index] * 1e3),
                          textcoords="offset points", xytext=(4, 4), color=INK)
        for name, points in causal.items():
            rf, miss = points[density]
            selected = name == "causal-t4-DUP-2"
            axis.scatter(rf, miss * 1e3, s=40 if selected else 22, marker="s", zorder=4,
                         facecolor=CAUSAL_COLOR, edgecolor=INK if selected else "white",
                         linewidth=1.2)
        axis.set_title(f"Density {density} veh/lane-km", color=INK)
        axis.set_xlabel("Reserved RF attempts per packet")
        axis.grid(color="#e6e6e3", linewidth=0.6)
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    axes[0].set_ylabel(r"Conditional miss ($\times10^{-3}$)")
    handles = [
        plt.Line2D([], [], color=PPO_COLOR, marker="o", linewidth=2, markersize=5,
                   label="PPO, fixed λ (filled: meets budget)"),
        plt.Line2D([], [], color=CAUSAL_COLOR, marker="s", linewidth=0, markersize=5,
                   label="Causal rules (threshold × backup)"),
        plt.Line2D([], [], color=CAUSAL_COLOR, marker="s", linewidth=0, markersize=6,
                   markeredgecolor=INK, label="Selected causal rule (t4-DUP-2)"),
    ]
    figure.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
                  bbox_to_anchor=(0.5, 1.04))
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        figure.savefig(OUTPUT.with_suffix(suffix), dpi=300, bbox_inches="tight")
    print(OUTPUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
