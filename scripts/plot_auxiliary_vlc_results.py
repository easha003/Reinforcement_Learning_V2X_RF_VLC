#!/usr/bin/env python3
"""Export standalone AV diagnostic figures from the frozen numerical artifacts."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hybrid_v2x_rl.agents.auxiliary_vlc_capture import read_json


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    output = root / "artifacts/evaluations/auxiliary_vlc"
    audit = read_json(output / "hard_states.json")
    propagation = read_json(output / "propagation.json")["rows"]
    resource = read_json(output / "resources.json")["rows"]
    result = read_json(output / "study.json")
    selected = result["selected_model_profile"]["id"]
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.2})

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), constrained_layout=True)
    for ax, density in zip(axes, audit["densities"], strict=True):
        hard = density["hard_rows"]
        if hard:
            scatter = ax.scatter([r["bearing_deg"] for r in hard],
                                 [r["separation_m"] for r in hard],
                                 c=[np.log10(max(r["rf4_risk"], 1e-12)) for r in hard],
                                 s=22, vmin=-4, vmax=0, cmap="magma")
            fig.colorbar(scatter, ax=ax, label="log10 RF-4 propagation miss")
        else:
            ax.text(0.5, 0.5, "No rows with RF-4 risk ≥ 10⁻⁴", ha="center", transform=ax.transAxes)
        ax.set(title=f"Density {density['density']}", xlabel="Primary relative bearing (degrees)",
               ylabel="Pair separation (m)", xlim=(-185, 185))
    fig.suptitle("RF-hard validation geometry (repeated trace rows; not independent samples)")
    for suffix in ("png", "pdf"):
        fig.savefig(figures / f"hard-state-geometry.{suffix}", dpi=180)
    plt.close(fig)

    profiles = list(dict.fromkeys(row["profile"] for row in propagation))
    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    positions = np.arange(len(profiles))
    for j, density in enumerate((10, 20, 30)):
        values = [next(r["hybrid_lower_bound"] for r in propagation
                       if r["profile"] == name and r["density"] == density) for name in profiles]
        ax.bar(positions + (j - 1) * 0.25, np.maximum(values, 1e-12), width=0.25,
               label=f"Density {density}")
    ax.axhline(1e-4, color="black", ls="--", label="Target 10⁻⁴")
    ax.set(yscale="log", ylim=(1e-12, 1), ylabel="Mean conditional miss (plot floor 10⁻¹²)",
           title="AV4 propagation lower bounds — model sensitivities")
    ax.set_xticks(positions, profiles, rotation=25, ha="right")
    ax.legend(ncol=4)
    for suffix in ("png", "pdf"):
        fig.savefig(figures / f"propagation-frontier.{suffix}", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    for ax, density in zip(axes, (10, 20, 30), strict=True):
        rows = [r for r in resource if r["profile"] == selected and r["density"] == density]
        for mechanism, marker in (("unscheduled", "o"), ("scheduled", "x")):
            ax.scatter([r["mean_requested_rf_attempts"] for r in rows],
                       [max(r[f"{mechanism}_mean_miss"], 1e-12) for r in rows],
                       marker=marker, label=mechanism)
        ax.axhline(1e-4, color="black", ls="--")
        ax.set(yscale="log", xlabel="Requested RF attempts per packet",
               ylabel="Mean conditional miss (plot floor 10⁻¹²)",
               title=f"Density {density}")
        ax.legend()
    fig.suptitle(f"Selective optical offload and explicit RF scheduling: {selected}")
    for suffix in ("png", "pdf"):
        fig.savefig(figures / f"offload-scheduling-frontier.{suffix}", dpi=180)
    plt.close(fig)
    print(figures)


if __name__ == "__main__":
    main()
