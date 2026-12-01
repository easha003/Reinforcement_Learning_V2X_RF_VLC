#!/usr/bin/env python3
"""Paper figures on the budget, the cold start and the sources of misses.

Only the policies kept for the paper appear: the fixed actions, the rules t4-DUP-2 (primary)
and t3-DUP-4, and RF-only PPO (lambda = 10, 30, 100; five seeds). Results are steady state
(first period of each window excluded) unless a figure is about the first period itself.
Every figure is drawn at its printed width (one IEEE column) and saved without cropping, so
its 8-pt text prints at 8 pt.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import (  # noqa: E402
    FixedLocator, FuncFormatter, NullFormatter, ScalarFormatter)

import paper_final_figures as pf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "artifacts/evaluations/paper_final_test_v1"
OUT = ROOT / "artifacts/figures/paper_final_v1"
DENSITIES = (10, 20, 30)
BUDGET = 5e-3
PRIMARY, SECOND = "causal-t4-DUP-2", "causal-t3-DUP-4"
RULE_LABEL = {PRIMARY: r"Rule, DUP-2 backup", SECOND: r"Rule, DUP-4 backup"}
LAMBDAS = (10, 30, 100)
CLASSES = (("VLC only", "#1baf7a"), ("VLC + RF backup", "#4a3aa7"), ("RF only", "#a3a29d"))
COLUMN_IN = 3.5
INK, GREY, RULE, RAMP = pf.INK, pf.GREY, pf.RULE, pf.PPO_RAMP
PPO_MARKER = {10: "v", 30: "D", 100: "s"}


def style() -> None:
    pf.style()
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
                         "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "figure.constrained_layout.use": True})


def save(fig: Any, name: str) -> Path:
    path = OUT / f"{name}.pdf"
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=300)
    plt.close(fig)
    return path


# ------------------------------------------------------------------ data

def load_windows(name: str) -> list[dict[str, Any]]:
    return [json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((FINAL / "windows" / name).glob("*.json"))]


def per_period(names: list[str]) -> dict[int, np.ndarray]:
    """Seed-averaged miss and RF reservations per packet for each period of the window."""

    out = {d: np.zeros((2, 8)) for d in DENSITIES}
    for name in names:
        acc = {d: np.zeros((3, 8)) for d in DENSITIES}
        for window in load_windows(name):
            for frame in window["frames"]:
                k = frame["frame_index"] - window["start"]
                acc[frame["density"]][:, k] += (frame["risk_sum"], frame["rf_reservations"],
                                                 frame["packets"])
        for d in DENSITIES:
            out[d] += acc[d][:2] / acc[d][2] / len(names)
    return out


def action_class(label: str) -> str:
    return "VLC only" if label == "VLC" else "VLC + RF backup" if label.startswith("DUP") \
        else "RF only"


def by_class(names: list[str]) -> tuple[dict, dict]:
    """Steady-state share of packets and miss contribution of each action class."""

    share = {d: defaultdict(float) for d in DENSITIES}
    miss = {d: defaultdict(float) for d in DENSITIES}
    for name in names:
        packets = {d: defaultdict(float) for d in DENSITIES}
        risk = {d: defaultdict(float) for d in DENSITIES}
        total = {d: 0 for d in DENSITIES}
        for window in load_windows(name):
            for frame in window["frames"]:
                if frame["frame_index"] < window["start"] + 1:
                    continue
                d = frame["density"]
                total[d] += frame["packets"]
                for label, count in frame["action_counts"].items():
                    packets[d][action_class(label)] += count
                for label, value in frame["action_risk_sum"].items():
                    risk[d][action_class(label)] += value
        for d in DENSITIES:
            for c, v in packets[d].items():
                share[d][c] += v / total[d] / len(names)
            for c, v in risk[d].items():
                miss[d][c] += v / total[d] / len(names)
    return share, miss


# ------------------------------------------------------------------ figures

RULE_MARKER = {PRIMARY: ("o", 6.5), SECOND: ("^", 6.5)}


def fig_budget_plane(groups: dict[str, Any]) -> Path:
    """Worst-density miss against equal-density RF reservations: the constrained problem."""

    fig, ax = plt.subplots(figsize=(COLUMN_IN, 2.7))
    pf.budget(ax, shade=True)
    for prefix, dash, marker in (("RF", "-", "o"), ("DUP", (0, (3, 2)), "s")):
        names = [f"fixed-{prefix}-{k}" for k in range(1, 5)]
        xs = [groups[n]["equal_density_rf"] for n in names]
        ys = [max(groups[n]["miss"]) for n in names]
        ax.plot(xs, ys, color=GREY, linestyle=dash, marker=marker, markersize=3.5,
                markerfacecolor="white", markeredgewidth=0.8, linewidth=0.9, zorder=2)
        ax.annotate(f"{prefix}-$k$", (xs[-1], ys[-1]), xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", color=pf.MUTED)
    vlc = groups["fixed-VLC"]
    ax.plot([vlc["equal_density_rf"]], [max(vlc["miss"])], marker="D", color=GREY, markersize=4,
            linestyle="", zorder=3)
    ax.annotate("VLC only", (0, max(vlc["miss"])), xytext=(5, 0), textcoords="offset points",
                va="center", color=pf.MUTED)
    handles = [Line2D([], [], color=GREY, marker="o", markerfacecolor="white", markersize=3.5,
                      linewidth=0.9, label="Fixed actions")]
    for name in (PRIMARY, SECOND):
        marker, size = RULE_MARKER[name]
        x, y = groups[name]["equal_density_rf"], max(groups[name]["miss"])
        ax.plot([x], [y], marker=marker, markersize=size, color=RULE, markeredgecolor=INK,
                markeredgewidth=0.6, linestyle="", zorder=6)
        handles.append(Line2D([], [], marker=marker, markersize=size, color=RULE,
                              markeredgecolor=INK, markeredgewidth=0.6, linestyle="",
                              label=RULE_LABEL[name]))
    for lam in LAMBDAS:
        group = groups[f"rf-lambda{lam}"]
        seeds = group["per_member"].values()
        sx = [np.mean(m["rf"]) for m in seeds]
        sy = [max(m["miss"]) for m in seeds]
        x, y = group["equal_density_rf"], max(group["miss"])
        ax.errorbar([x], [y], xerr=[[x - min(sx)], [max(sx) - x]],
                    yerr=[[y - min(sy)], [max(sy) - y]], fmt=PPO_MARKER[lam], color=RAMP[lam],
                    markeredgecolor=INK, markeredgewidth=0.6, markersize=5.0, elinewidth=0.8,
                    capsize=0, zorder=5)
        handles.append(Line2D([], [], marker=PPO_MARKER[lam], color=RAMP[lam],
                              markeredgecolor=INK, markeredgewidth=0.6, markersize=5.0,
                              linestyle="", label=f"PPO $\\lambda$={lam}"))
    order = [handles[i] for i in (0, 3, 1, 4, 2, 5)]
    fig.legend(handles=order, loc="outside upper center", ncol=3, handlelength=1.6,
               columnspacing=0.9, handletextpad=0.4)
    ax.set_yscale("log")
    ax.set_ylim(5e-4, 1.0)
    ax.set_xlim(-0.2, 4.35)
    ax.set_xlabel("RF reservations per packet (mean over densities)")
    ax.set_ylabel("Worst-density miss probability")
    ax.grid(True, which="major", color="#ecebe7", linewidth=0.5)
    ax.text(4.3, BUDGET * 0.82, "budget $d=5\\times10^{-3}$", ha="right", va="top", color=INK)
    ax.text(4.3, 5.6e-4, "meets $d$ at every density", ha="right", va="bottom",
            color="#4f7a52")
    return save(fig, "fig_budget_plane")


def log_axis_plain(ax: Any, ticks: list[float]) -> None:
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    formatter = ScalarFormatter()
    formatter.set_scientific(False)
    ax.yaxis.set_major_formatter(formatter)
    ax.yaxis.set_minor_formatter(NullFormatter())


def fig_cold_start(rule: dict[int, np.ndarray], ppo: dict[int, np.ndarray], density: int = 30
                   ) -> Path:
    """Miss and RF reservations in each period of the 0.8-s window, at one density."""

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(COLUMN_IN, 2.95), sharex=True)
    periods = np.arange(1, 9)
    lines = ((rule, RULE, "-", "o", RULE_LABEL[PRIMARY]),
             (ppo, RAMP[30], (0, (4, 2)), "D", "PPO $\\lambda$=30 (mean of 5 seeds)"))
    for series, color, dash, marker, label in lines:
        top.plot(periods, series[density][0] * 1e3, color=color, linestyle=dash, marker=marker,
                 markersize=3.6, linewidth=1.4, label=label, zorder=5)
        bottom.plot(periods, series[density][1], color=color, linestyle=dash, marker=marker,
                    markersize=3.6, linewidth=1.4, zorder=5)
    for ax in (top, bottom):
        ax.axvspan(0.5, 1.5, color="#ecebe7", zorder=0)
        ax.grid(True, axis="y", color="#ecebe7", linewidth=0.5)
        ax.set_xlim(0.5, 8.5)
    top.axhline(BUDGET * 1e3, color=INK, linestyle=pf.BUDGET_STYLE, linewidth=1.0, zorder=4)
    top.text(8.4, BUDGET * 1e3 * 1.08, "$d$", ha="right", va="bottom", color=INK)
    log_axis_plain(top, [1, 2, 5, 10, 20])
    top.set_ylim(0.8, 25)
    top.set_ylabel("Miss ($10^{-3}$)")
    top.text(1.0, 0.9, "cold\nstart", ha="center", va="bottom", color=pf.MUTED)
    top.text(5.0, 22, "steady state", ha="center", va="top", color=pf.MUTED)
    top.set_title(f"{density} veh/lane-km", pad=3)
    bottom.legend(*top.get_legend_handles_labels(), loc="upper right", handlelength=2.2)
    bottom.set_ylim(0, 4.4)
    bottom.set_ylabel("RF reservations\nper packet")
    bottom.set_xticks(periods)
    bottom.set_xlabel("Period of the 0.8-s window (100 ms each)")
    return save(fig, "fig_cold_start")


def fig_cold_start_pairs(pairs: list[tuple[str, dict, int, dict]], density: int = 30) -> Path:
    """Both rule-PPO pairs, one column each: (rule name, rule series, lambda, PPO series)."""

    fig, axes = plt.subplots(2, 2, figsize=(COLUMN_IN, 2.6), sharex=True, sharey="row")
    periods = np.arange(1, 9)
    for col, (rule_name, rule, lam, ppo) in enumerate(pairs):
        top, bottom = axes[0, col], axes[1, col]
        lines = ((rule, RULE, "-", RULE_MARKER[rule_name][0], RULE_LABEL[rule_name]),
                 (ppo, RAMP[lam], (0, (4, 2)), PPO_MARKER[lam], f"PPO $\\lambda$={lam}"))
        for series, color, dash, marker, label in lines:
            top.plot(periods, series[density][0] * 1e3, color=color, linestyle=dash,
                     marker=marker, markersize=3.4, linewidth=1.3, label=label, zorder=5)
            bottom.plot(periods, series[density][1], color=color, linestyle=dash,
                        marker=marker, markersize=3.4, linewidth=1.3, zorder=5)
        for ax in (top, bottom):
            ax.axvspan(0.5, 1.5, color="#ecebe7", zorder=0)
            ax.grid(True, axis="y", color="#ecebe7", linewidth=0.5)
            ax.set_xlim(0.5, 8.5)
        top.axhline(BUDGET * 1e3, color=INK, linestyle=pf.BUDGET_STYLE, linewidth=1.0, zorder=4)
        log_axis_plain(top, [0.5, 1, 2, 5, 10, 20])
        top.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        # each column's legend doubles as its title
        top.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, frameon=False,
                   handlelength=2.2, borderaxespad=0.2)
        bottom.set_xticks(periods)
    for col, tag in enumerate(("(a)", "(b)")):
        axes[0, col].text(8.4, BUDGET * 1e3 * 1.08, "$d$", ha="right", va="bottom", color=INK)
        axes[0, col].text(0.97, 0.96, tag, transform=axes[0, col].transAxes, ha="right",
                          va="top", color=INK)
    axes[1, 0].text(1.62, 4.1, "cold start", ha="left", va="top", color=pf.MUTED)
    axes[0, 0].set_ylim(0.3, 25)
    axes[0, 0].set_ylabel("Miss probability\n($\\times10^{-3}$)")
    axes[1, 0].set_ylim(0, 4.4)
    axes[1, 0].set_ylabel("RF reservations\nper packet")
    fig.supxlabel("Period of the 0.8-s window (100 ms each)", fontsize=8)
    return save(fig, "fig_cold_start_pairs")


DEVELOPMENT_RULES = ROOT / "artifacts/evaluations/paper_causal_development_v1/windows"


def rule_development(name: str, skip: int = 1) -> tuple[float, float]:
    """Worst-density miss and density-mean RF per packet of a rule on the development windows."""

    acc = {d: np.zeros(3) for d in DENSITIES}
    for path in sorted((DEVELOPMENT_RULES / name).glob("*.json")):
        window = json.loads(path.read_text(encoding="utf-8"))
        for frame in window["frames"]:
            if frame["frame_index"] >= window["start"] + skip:
                acc[frame["density"]] += (frame["risk_sum"], frame["rf_reservations"],
                                          frame["packets"])
    miss = [acc[d][0] / acc[d][2] for d in DENSITIES]
    rf = [acc[d][1] / acc[d][2] for d in DENSITIES]
    return max(miss), sum(rf) / len(rf)


def fig_training_curves(curves: dict[int, Any], rules: dict[str, tuple[float, float]]) -> Path:
    """PPO checkpoints on the development traces (steady state): five-seed mean and range per
    price, with the development level of each rule as a labelled reference line."""

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(COLUMN_IN, 2.65), sharex=True)
    for lam in LAMBDAS:
        runs = curves[lam]
        grid = np.array(sorted({x for run in runs.values() for x in run["x"]}))
        for key, ax, scale in (("worst", top, 1e3), ("rf", bottom, 1.0)):
            values = scale * np.array([np.interp(grid, run["x"], run[key])
                                       for run in runs.values()])
            ax.fill_between(grid / 1e3, values.min(axis=0), values.max(axis=0),
                            color=RAMP[lam], alpha=0.12, linewidth=0, zorder=2)
            ax.plot(grid / 1e3, values.mean(axis=0), color=RAMP[lam],
                    linestyle=pf.PPO_DASH[lam], marker=PPO_MARKER[lam], markersize=3.2,
                    linewidth=1.3, zorder=5, label=f"PPO $\\lambda$={lam}")
    # rules are not trained: a flat line at their development level, tagged once at the
    # left (before the first checkpoint) with the marker they carry in the other figures
    for name, (miss, rf) in rules.items():
        marker = RULE_MARKER[name][0]
        for ax, level in ((top, miss * 1e3), (bottom, rf)):
            ax.plot([0, 305], [level, level], color=RULE, linewidth=1.1, zorder=4)
            ax.plot([18], [level], marker=marker, markersize=3.6, color=RULE, zorder=6,
                    linestyle="", label=RULE_LABEL[name] if ax is top else None)
    top.axhline(BUDGET * 1e3, color=INK, linestyle=pf.BUDGET_STYLE, linewidth=1.0, zorder=4)
    top.text(300, BUDGET * 1e3 * 1.08, "$d$", ha="right", va="bottom", color=INK)
    log_axis_plain(top, [1, 2, 5, 10, 20])
    top.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    top.set_ylim(0.7, 40)
    top.set_ylabel("Worst-density miss\nprobability ($\\times10^{-3}$)")
    bottom.set_ylim(0, 4.2)
    bottom.set_ylabel("RF reservations\nper packet")
    bottom.set_xlim(0, 305)
    bottom.set_xticks([0, 100, 200, 300])
    bottom.set_xlabel("Training transitions ($\\times10^{3}$)")
    for ax, tag in ((top, "(a)"), (bottom, "(b)")):
        ax.grid(True, axis="y", color="#ecebe7", linewidth=0.5)
        ax.text(0.985, 0.95, tag, transform=ax.transAxes, ha="right", va="top", color=INK)
    ppo = [Line2D([], [], color=RAMP[lam], linestyle=pf.PPO_DASH[lam], linewidth=1.3,
                  marker=PPO_MARKER[lam], markersize=3.2, label=f"PPO $\\lambda$={lam}")
           for lam in LAMBDAS]
    rule = [Line2D([], [], color=RULE, linewidth=1.1, marker=RULE_MARKER[name][0],
                   markersize=3.6, label=RULE_LABEL[name]) for name in rules]
    band = Patch(color=GREY, alpha=0.3, label="Range of five seeds")
    # column-major order: PPO prices in the first column, rules and the band in the second
    fig.legend(handles=ppo + rule + [band], loc="outside upper center", ncol=2,
               handlelength=2.2, columnspacing=1.4)
    return save(fig, "fig_training_curves")


def fig_miss_sources(rule: tuple[dict, dict], ppo: tuple[dict, dict]) -> Path:
    """How each policy sends packets, and which of those packets produce its misses."""

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(COLUMN_IN, 2.75), sharex=True)
    positions, ticks, labels = [], [], []
    for i, _ in enumerate(DENSITIES):
        positions.append((3 * i, 3 * i + 1))
    for (share, miss), offset, short in ((rule, 0, "Rule"), (ppo, 1, "PPO")):
        for i, d in enumerate(DENSITIES):
            x = positions[i][offset]
            ticks.append(x)
            labels.append(short)
            base_share = base_miss = 0.0
            for name, color in CLASSES:
                s, m = 100 * share[d].get(name, 0.0), 1e3 * miss[d].get(name, 0.0)
                top.bar(x, s, bottom=base_share, width=0.8, color=color, edgecolor="white",
                        linewidth=0.6)
                bottom.bar(x, m, bottom=base_miss, width=0.8, color=color, edgecolor="white",
                           linewidth=0.6)
                base_share += s
                base_miss += m
            bottom.text(x, base_miss + 0.12, f"{base_miss:.1f}", ha="center", va="bottom",
                        color=INK)
    bottom.axhline(BUDGET * 1e3, color=INK, linestyle=pf.BUDGET_STYLE, linewidth=1.0)
    bottom.text(3.5, 4.15, "Rule: DUP-2 backup.  PPO: $\\lambda$=30, mean of 5 seeds.",
                ha="center", va="center", color=pf.MUTED)
    bottom.text(7.45, BUDGET * 1e3 - 0.12, "$d$", ha="right", va="top", color=INK)
    top.set_ylim(0, 100)
    top.set_ylabel("Packets (%)")
    bottom.set_ylim(0, 5.6)
    bottom.set_ylabel("Miss ($10^{-3}$)")
    bottom.set_xticks(ticks)
    bottom.set_xticklabels(labels)
    bottom.set_xlim(-0.6, 7.6)
    for i, d in enumerate(DENSITIES):
        bottom.text(3 * i + 0.5, -0.30, f"{d} veh/lane-km", ha="center", va="top",
                    transform=bottom.get_xaxis_transform(), color=INK)
    for ax in (top, bottom):
        ax.grid(True, axis="y", color="#ecebe7", linewidth=0.5)
        ax.set_axisbelow(True)
    handles = [Patch(color=color, label=name) for name, color in CLASSES]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, handlelength=1.2,
               columnspacing=1.0)
    return save(fig, "fig_miss_sources")


def fig_paired_differences(groups: dict[str, Any]) -> Path:
    """RF reservations saved by each PPO configuration against the primary rule (95% CI)."""

    fig, ax = plt.subplots(figsize=(COLUMN_IN, 2.6))
    y, yticks, ylabels = 0.0, [], []
    for i, d in enumerate(DENSITIES):
        ax.text(-1.57, y, f"{d} veh/lane-km", ha="left", va="center", color=pf.MUTED)
        y -= 1
        for lam in LAMBDAS:
            group = groups[f"rf-lambda{lam}"]
            low, high = group["vs_primary_rule"]["rf_saved_95"][i]
            point = groups[PRIMARY]["rf"][i] - group["rf"][i]
            meets = group["miss"][i] <= BUDGET
            ax.errorbar([point], [y], xerr=[[point - low], [high - point]], fmt=PPO_MARKER[lam],
                        color=RAMP[lam], markeredgecolor=INK, markeredgewidth=0.6,
                        markerfacecolor=RAMP[lam] if meets else "white", markersize=5.0,
                        elinewidth=1.2, capsize=2, zorder=5)
            yticks.append(y)
            ylabels.append(f"PPO $\\lambda$={lam}")
            y -= 1
        if i < len(DENSITIES) - 1:
            ax.axhline(y + 0.5, color="#d6d5d0", linewidth=0.6)
    ax.axvline(0, color=INK, linewidth=0.8)
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-1.6, 0.2)
    ax.set_ylim(y + 0.5, 0.6)
    ax.set_xlabel("RF reservations saved per packet vs. the rule")
    ax.grid(True, axis="x", color="#ecebe7", linewidth=0.5)
    ax.text(-0.04, 0.0, "\u2190 PPO uses more RF", ha="right", va="center", color=pf.MUTED)
    handles = [Line2D([], [], marker="o", color=GREY, markerfacecolor=GREY, linestyle="",
                      markeredgecolor=INK, markeredgewidth=0.6, label="meets $d$"),
               Line2D([], [], marker="o", color=GREY, markerfacecolor="white", linestyle="",
                      markeredgecolor=INK, markeredgewidth=0.6, label="misses $d$"),
               Line2D([], [], color=INK, linewidth=1.2, marker="|", markersize=5,
                      label="95% interval")]
    ax.legend(handles=handles, loc="lower left", handletextpad=0.3, borderaxespad=0.3)
    return save(fig, "fig_paired_differences")


def main() -> None:
    style()
    analysis = json.loads((FINAL / "analysis_steady_state.json").read_text(encoding="utf-8"))
    groups = analysis["steady_state"]
    ppo30 = groups["rf-lambda30"]["members"]
    print(fig_budget_plane(groups))
    print(fig_cold_start(per_period([PRIMARY]), per_period(ppo30)))
    ppo100 = groups["rf-lambda100"]["members"]
    print(fig_cold_start_pairs([(PRIMARY, per_period([PRIMARY]), 30, per_period(ppo30)),
                                (SECOND, per_period([SECOND]), 100, per_period(ppo100))]))
    print(fig_miss_sources(by_class([PRIMARY]), by_class(ppo30)))
    curves = pf.training_curves(ROOT, pf.rf_only_runs(ROOT), skip=1)
    print(fig_training_curves(curves, {name: rule_development(name)
                                       for name in (PRIMARY, SECOND)}))
    print(fig_paired_differences(groups))


if __name__ == "__main__":
    main()
