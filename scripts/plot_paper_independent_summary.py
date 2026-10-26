#!/usr/bin/env python3
"""Draw test-only paired-effect and density-20 action figures from the frozen audit."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from analyze_paper_three_arm_independent import analyze
from matplotlib.ticker import PercentFormatter
from verify_paper_three_arm_test_freeze import DECLARATION

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "artifacts/evaluations/paper_three_arm_independent_v1/analysis.json"
FIGURES = ROOT / "artifacts/figures"

ARM_STYLES = {
    "guided": {"label": "Guided PPO", "color": "#71529a", "marker": "D"},
    "unguided": {"label": "Unguided PPO", "color": "#c06e25", "marker": "o"},
}


def _check_inputs() -> tuple[dict, dict]:
    recorded = json.loads(AUDIT.read_text(encoding="utf-8"))
    if analyze(ROOT) != recorded:
        raise ValueError("independent figure inputs differ from frozen audited analysis")
    spec = json.loads((ROOT / DECLARATION).read_text(encoding="utf-8"))
    if recorded["policies"] != 12 or recorded["windows"] != 1296:
        raise ValueError("independent policy/window roster is incomplete")
    return recorded, spec


def _paired_effects(report: dict) -> Path:
    rows = report["bootstrap_vs_causal"]["by_density"]
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.85))
    x = np.arange(3)
    for arm, offset in (("guided", -0.09), ("unguided", 0.09)):
        style = ARM_STYLES[arm]
        miss = []
        miss_lo = []
        miss_hi = []
        rf = []
        rf_lo = []
        rf_hi = []
        for density in (10, 20, 30):
            row = rows[str(density)]
            arm_row = row[arm]
            miss_point = 1e3 * (arm_row["mean_arm_miss"] - row["baseline"]["miss"])
            miss_ci = [1e3 * value for value in arm_row["arm_minus_baseline_miss_95"]]
            rf_point = row["baseline"]["rf"] - arm_row["mean_arm_rf"]
            rf_ci = arm_row["baseline_minus_arm_rf_95"]
            miss.append(miss_point)
            miss_lo.append(miss_point - miss_ci[0])
            miss_hi.append(miss_ci[1] - miss_point)
            rf.append(rf_point)
            rf_lo.append(rf_point - rf_ci[0])
            rf_hi.append(rf_ci[1] - rf_point)
        for axis, values, lower, upper in (
            (axes[0], miss, miss_lo, miss_hi),
            (axes[1], rf, rf_lo, rf_hi),
        ):
            axis.errorbar(
                x + offset, values, yerr=[lower, upper], fmt=style["marker"],
                color=style["color"], markersize=5, capsize=2.5,
                elinewidth=1.1, label=style["label"], zorder=3,
            )
    for axis in axes:
        axis.axhline(0, color="#444444", linewidth=0.8)
        axis.set_xticks(x, ["10", "20", "30"])
        axis.set_xlabel("Density (vehicles/lane-km)", fontsize=8.5)
        axis.tick_params(labelsize=8)
        axis.grid(axis="y", alpha=0.18)
    axes[0].set_ylabel("PPO − causal miss (×10⁻³)", fontsize=8.5)
    axes[1].set_ylabel("Causal − PPO RF reservations/packet", fontsize=8.5)
    axes[0].set_title("Excess deadline-miss risk", fontsize=9)
    axes[1].set_title("RF reservations saved", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               fontsize=8.5, bbox_to_anchor=(0.5, 1.01))
    fig.text(0.5, 0.015, "Bars: exploratory paired whole-trace 95% bootstrap intervals.",
             ha="center", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.08, 1, 0.88), w_pad=1.4)
    path = FIGURES / "paper_independent_paired_effects_v1.pdf"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _density20_actions(report: dict, spec: dict) -> tuple[Path, Path]:
    results = report["per_policy_by_density"]
    diagnostics = report["density20_diagnostics"]
    policies = [
        ("Calibrated causal", [spec["causal_policy"]]),
        ("Simple heuristic", [spec["heuristic_policy"]]),
        ("Guided PPO", [row["policy"] for key, row in spec["selected_checkpoints"].items()
                        if key.startswith("guided-")]),
        ("Unguided PPO", [row["policy"] for key, row in spec["selected_checkpoints"].items()
                          if key.startswith("unguided-")]),
    ]
    if len(policies[2][1]) != 5 or len(policies[3][1]) != 5:
        raise ValueError("action chart needs all five frozen seeds per PPO arm")
    categories = [
        ("VLC", ("VLC",), "#3c78a8", ""),
        ("RF-2", ("RF-2",), "#d77d32", "///"),
        ("Other RF", ("RF-1", "RF-3", "RF-4"), "#e5b787", "///"),
        ("DUP-1", ("DUP-1",), "#8877ad", "xx"),
        ("DUP-2", ("DUP-2",), "#478d75", "xx"),
        ("DUP-4", ("DUP-4",), "#be655b", "xx"),
        ("DUP-3", ("DUP-3",), "#999999", "xx"),
    ]
    fractions: list[list[float]] = []
    stale: list[float] = []
    for _label, names in policies:
        if any(results[name]["20"]["packets"] != 166929 for name in names):
            raise ValueError("density-20 policy packet denominators differ")
        fractions.append([
            sum(
                sum(results[name]["20"]["action_counts"].get(action, 0) for action in actions)
                / results[name]["20"]["packets"]
                for name in names
            ) / len(names)
            for _category, actions, _color, _hatch in categories
        ])
        stale.append(sum(
            diagnostics[name]["stale_history_packets"] / results[name]["20"]["packets"]
            for name in names
        ) / len(names))
    if any(abs(sum(row) - 1) > 1e-9 for row in fractions):
        raise ValueError("density-20 action shares do not total one")

    fig, (left, right) = plt.subplots(
        1, 2, figsize=(7.16, 3.15), sharey=True,
        gridspec_kw={"width_ratios": [3.5, 1.1]},
    )
    y = np.arange(len(policies))
    start = np.zeros(len(policies))
    for col, (label, _actions, color, hatch) in enumerate(categories):
        values = np.asarray([row[col] for row in fractions])
        left.barh(y, values, left=start, height=0.56, label=label,
                  color=color, hatch=hatch, edgecolor="white", linewidth=0.3)
        start += values
    left.set_yticks(y, [label for label, _names in policies], fontsize=8.5)
    left.invert_yaxis()
    left.set_xlim(0, 1)
    left.xaxis.set_major_formatter(PercentFormatter(1))
    left.set_xlabel("Share of eligible packets", fontsize=8.5)
    left.set_title("Selected action family", fontsize=9)
    left.grid(axis="x", alpha=0.15)
    left.set_axisbelow(True)
    right.barh(y, stale, height=0.56, color="#666666")
    right.set_xlim(0, 0.8)
    right.xaxis.set_major_formatter(PercentFormatter(1))
    right.set_xlabel("Packet share", fontsize=8.5)
    right.set_title("Stale optical history", fontsize=9)
    right.tick_params(axis="y", left=False, labelleft=False)
    right.grid(axis="x", alpha=0.15)
    right.set_axisbelow(True)
    for axis in (left, right):
        axis.tick_params(axis="x", labelsize=8)
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8,
               frameon=False, bbox_to_anchor=(0.5, 0.005))
    fig.tight_layout(rect=(0, 0.16, 1, 0.98), w_pad=0.8)
    path = FIGURES / "paper_independent_density20_actions_v1.pdf"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)

    # A separate single-column composition avoids reducing the wide panel's
    # lettering to an unreadable size in a six-page IEEEtran manuscript.
    compact = [
        ("VLC", 0, "#3c78a8", ""),
        ("RF-2", 1, "#d77d32", "///"),
        ("DUP-1", 3, "#8877ad", "xx"),
        ("DUP-2", 4, "#478d75", "xx"),
        ("DUP-4", 5, "#be655b", "xx"),
        ("Other", None, "#999999", ".."),
    ]
    col_fig, axis = plt.subplots(figsize=(3.5, 2.55))
    start = np.zeros(len(policies))
    for label, index, color, hatch in compact:
        values = np.asarray([
            row[index] if index is not None else row[2] + row[6]
            for row in fractions
        ])
        axis.barh(y, values, left=start, height=0.56, label=label,
                  color=color, hatch=hatch, edgecolor="white", linewidth=0.3)
        start += values
    axis.set_yticks(y, ["Causal", "Heuristic", "Guided PPO", "Unguided PPO"], fontsize=8)
    axis.invert_yaxis()
    axis.set_xlim(0, 1)
    axis.xaxis.set_major_formatter(PercentFormatter(1))
    axis.tick_params(axis="x", labelsize=8)
    axis.grid(axis="x", alpha=0.15)
    axis.set_axisbelow(True)
    axis.set_xlabel("Share of eligible packets", fontsize=8.5)
    handles, labels = axis.get_legend_handles_labels()
    col_fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7.8,
                   frameon=False, bbox_to_anchor=(0.5, 0.005))
    col_fig.tight_layout(rect=(0, 0.20, 1, 1), pad=0.25)
    column_path = FIGURES / "paper_independent_density20_actions_column_v1.pdf"
    col_fig.savefig(column_path, bbox_inches="tight")
    plt.close(col_fig)
    return path, column_path


def main() -> None:
    report, spec = _check_inputs()
    plt.rcParams.update({"font.family": "sans-serif", "pdf.fonttype": 42})
    FIGURES.mkdir(parents=True, exist_ok=True)
    print(_paired_effects(report))
    for path in _density20_actions(report, spec):
        print(path)


if __name__ == "__main__":
    main()
