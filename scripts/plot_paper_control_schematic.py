#!/usr/bin/env python3
"""Draw a new vector schematic of this paper's causal RF/VLC control loop."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/figures/paper_causal_control_schematic_v1.pdf"


def box(axis, x: float, y: float, width: float, height: float,
        label: str, face: str) -> None:
    axis.add_patch(FancyBboxPatch(
        (x, y), width, height, boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=0.8, edgecolor="#404040", facecolor=face,
    ))
    axis.text(x + width / 2, y + height / 2, label, ha="center", va="center",
              fontsize=8.5, linespacing=1.25)


def arrow(axis, start: tuple[float, float], end: tuple[float, float],
          *, dashed: bool = False, color: str = "#343434") -> None:
    axis.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=10, linewidth=1.15,
        linestyle="--" if dashed else "-", color=color,
        connectionstyle="arc3,rad=0.0",
    ))


def main() -> None:
    plt.rcParams.update({"font.family": "sans-serif", "pdf.fonttype": 42})
    fig, axis = plt.subplots(figsize=(7.16, 2.52))
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")
    box(axis, 0.01, 0.62, 0.205, 0.27,
        "Manhattan mobility\n300-B packet / 10-ms deadline", "#eef1f4")
    box(axis, 0.265, 0.62, 0.205, 0.27,
        "Causal observation\nlocal history + delayed\nRF-use signal", "#e5f0f7")
    box(axis, 0.52, 0.62, 0.205, 0.27,
        "Controller\nheuristic, causal rule,\nor PPO actor", "#eee9f4")
    box(axis, 0.775, 0.62, 0.205, 0.27,
        "Nine actions\nVLC; RF-1 to RF-4;\nDUP-1 to DUP-4", "#f8ebdd")
    box(axis, 0.275, 0.17, 0.205, 0.25,
        "Optical truth\nguided-PPO loss only\n(training, not actor input)", "#f0ecf5")
    box(axis, 0.525, 0.17, 0.205, 0.25,
        "Joint RF/VLC service\n200-m local RF pool;\nhalf-duplex; 2.4-ms VLC", "#e7f1eb")
    box(axis, 0.775, 0.17, 0.205, 0.25,
        "Packet outcome\ndeadline miss +\nRF reservations", "#f5e9e8")
    arrow(axis, (0.217, 0.755), (0.262, 0.755))
    arrow(axis, (0.472, 0.755), (0.517, 0.755))
    arrow(axis, (0.727, 0.755), (0.772, 0.755))
    arrow(axis, (0.875, 0.615), (0.69, 0.43))
    arrow(axis, (0.732, 0.295), (0.772, 0.295))
    arrow(axis, (0.482, 0.38), (0.615, 0.615), dashed=True, color="#71529a")
    axis.plot([0.875, 0.875, 0.245, 0.245], [0.158, 0.075, 0.075, 0.53],
              color="#3b6483", linewidth=0.95)
    arrow(axis, (0.245, 0.53), (0.31, 0.615), color="#3b6483")
    axis.text(0.61, 0.035, "policy-owned feedback at the next frame",
              ha="center", va="bottom", fontsize=7.5, color="#3b6483")
    fig.tight_layout(pad=0.1)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, bbox_inches="tight")
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
