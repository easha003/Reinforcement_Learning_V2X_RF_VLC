#!/usr/bin/env python3
"""Plot the frozen, development-only density-20 P2 packet postmortem."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "artifacts/evaluations/paper_p2_postmortem_v1/result.json"
OUTPUT = ROOT / "artifacts/figures/paper_p2_postmortem_v1.pdf"
SOURCE_SHA256 = "37f8f321ab0b113956b71a8b442a3bb635af55dec01b72e85a2e34040e5e8c1b"


def main() -> None:
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("The frozen postmortem result changed; inspect before plotting")
    report = json.loads(SOURCE.read_text())
    if not report["development_only"] or report["test_split_opened"]:
        raise ValueError("This figure is restricted to development-only evidence")
    paired = report["paired"]
    transition = paired["action_transitions"]
    top = sorted(
        transition, key=lambda name: abs(
            transition[name]["ppo_minus_causal_risk_contribution_per_total_packet"]
        ), reverse=True,
    )[:5]
    shown = sum(
        transition[name]["ppo_minus_causal_risk_contribution_per_total_packet"]
        for name in top
    )
    labels = top + ["Other transitions"]
    effects = [
        transition[name]["ppo_minus_causal_risk_contribution_per_total_packet"] * 1e3
        for name in top
    ] + [(paired["ppo_minus_causal_conditional_miss"] - shown) * 1e3]

    policy = report["policy_summaries"]
    causal = policy["causal-t4-DUP-2"]
    ppo = policy["unguided-009"]
    state = "missing_or_stale_optical_history"
    stale_fraction = [
        causal["by_state_class"][state]["fraction"] * 100,
        ppo["by_state_class"][state]["fraction"] * 100,
    ]
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.1, 3.35),
                                      gridspec_kw={"width_ratios": [1.55, 1]})
    y = np.arange(len(labels))
    left.barh(y, effects, color=["#bc6515" if value >= 0 else "#31815b" for value in effects])
    left.set_yticks(y, labels)
    left.invert_yaxis()
    left.axvline(0, color="#444444", linewidth=0.8)
    left.set_xlabel("PPO − causal miss contribution (×10⁻³ per packet)")
    left.set_title("Matched-packet action transitions")
    left.grid(axis="x", alpha=0.15)

    bars = right.bar(["Causal", "PPO-009"], stale_fraction,
                     color=["#2361a0", "#d17a00"], width=0.55)
    right.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
    right.set_ylim(0, 45)
    right.set_ylabel("Packets with missing/stale optical history (%)")
    right.set_title("Policy-owned causal history")
    right.grid(axis="y", alpha=0.15)
    fig.text(0.5, 0.005,
             "Density 20; development-only reused traces. Policy load/history differ: transition cells are associations, not isolated effects.",
             ha="center", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, bbox_inches="tight")
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
