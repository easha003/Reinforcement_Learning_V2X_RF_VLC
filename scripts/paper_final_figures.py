#!/usr/bin/env python3
"""Paper figures and tables from the final fresh-trace test and the RF-only development runs.

Fig. 2 knowledge ladder II, Fig. 3 headline, Fig. 4 action maps, Fig. 5 training
curves (development), Table II. Reads only finished evidence; writes PDFs and
LaTeX under artifacts/figures/paper_final_v1.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import LogFormatterSciNotation, LogLocator, NullFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FINAL = Path("artifacts/evaluations/paper_final_test_v1")
RF_DEVELOPMENT = Path("artifacts/evaluations/paper_rf_only_ppo_v1/development")
OUT = Path("artifacts/figures/paper_final_v1")
DENSITIES = (10, 20, 30)
BUDGET = 5e-3
COLUMN_IN, PAGE_IN = 3.5, 7.16
RULE = "#eb6834"
AQUA = "#1baf7a"
PPO_RAMP = {10: "#7fb2ee", 30: "#2a78d6", 100: "#0f3b7a"}
PPO_DASH = {10: (0, (1, 1.3)), 30: (0, (4, 2)), 100: "-"}
BUDGET_STYLE = (0, (5, 1.5, 1, 1.5))
GREY, LIGHT_GREY, INK, MUTED = "#8c8c88", "#c9c8c3", "#1b1b1a", "#52514e"
ACTION_CLASSES = (("VLC only", "#1baf7a"), ("VLC + RF backup", "#4a3aa7"), ("RF only", "#a3a29d"))


def style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.0,
        "axes.edgecolor": "#3a3a38", "axes.labelcolor": INK, "xtick.color": INK,
        "ytick.color": INK, "text.color": INK, "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def log_miss_axis(ax: Any, *, dense: bool = True) -> None:
    """Log miss axis; `dense` labels 1, 2 and 5 x 10^n (for plots spanning ~1-2 decades)."""

    ax.set_yscale("log")
    if dense:
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_major_formatter(LogFormatterSciNotation(
            labelOnlyBase=False, minor_thresholds=(np.inf, np.inf)))
    ax.yaxis.set_minor_formatter(NullFormatter())


def budget(ax: Any, *, shade: bool = False) -> None:
    ax.axhline(BUDGET, color=INK, linestyle=BUDGET_STYLE, linewidth=1.0, zorder=4)
    if shade:
        ax.axhspan(1e-9, BUDGET, color="#e9f2ea", zorder=0)


def density_axes(width: float, height: float, *, sharey: bool = True,
                 dense: bool = True) -> tuple[Any, Any]:
    fig, axes = plt.subplots(1, 3, figsize=(width, height), sharey=sharey,
                             gridspec_kw={"wspace": 0.12})
    for ax, density in zip(axes, DENSITIES, strict=True):
        ax.set_title(f"{density} veh/lane-km", pad=3)
        log_miss_axis(ax, dense=dense)
        ax.grid(True, which="major", color="#ecebe7", linewidth=0.5)
        ax.set_xlabel("RF reservations per packet")
    axes[0].set_ylabel("Conditional miss probability")
    fig.subplots_adjust(top=0.92)
    return fig, axes


VIEW_SUFFIX = {"steady": "", "full": "_full", "skip2": "_skip2"}
_suffix = ""


def save(fig: Any, root: Path, name: str) -> Path:
    path = root / OUT / f"{name}{_suffix}.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)
    return path


# ------------------------------------------------------------------ data


def load_final(root: Path, view: str = "steady") -> dict[str, Any]:
    """Final-test groups: steady state (primary, Addendum 1), full windows, or skip-two."""

    output = root / FINAL
    if view == "full":
        analysis = json.loads((output / "analysis.json").read_text(encoding="utf-8"))
    else:
        payload = json.loads((output / "analysis_steady_state.json").read_text(encoding="utf-8"))
        analysis = {"groups": payload["steady_state" if view == "steady" else "robustness_skip_two"],
                    "primary_rule": payload["primary_rule"],
                    "headline_lambda": payload["headline_steady_state"]["headline_lambda"]}
    return {"analysis": analysis, "results_dir": output / "results", "view": view}


def checkpoint_metrics(window_dir: Path, skip: int) -> dict[int, tuple[float, float]]:
    """(miss, RF per packet) per density from stored windows, skipping each window's first periods."""

    windows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(window_dir.glob("*.json"))]
    out = {}
    for density in DENSITIES:
        risk = rf = packets = 0.0
        for window in windows:
            for frame in window["frames"]:
                if frame["density"] == density and frame["frame_index"] >= window["start"] + skip:
                    risk += frame["risk_sum"]
                    rf += frame["rf_reservations"]
                    packets += frame["packets"]
        out[density] = (risk / packets, rf / packets)
    return out


def point(groups: dict[str, Any], name: str, i: int) -> tuple[float, float]:
    return groups[name]["rf"][i], groups[name]["miss"][i]


# ------------------------------------------------------------------ Fig. 2


def fig2_ladder(root: Path, data: dict[str, Any], zoom: dict[int, tuple[float, float, float, float]]
                ) -> Path:
    groups = data["analysis"]["groups"]
    fig, axes = density_axes(PAGE_IN, 2.35, dense=False)
    rules = [n for n in groups if n.startswith("causal-")]
    for i, (ax, density) in enumerate(zip(axes, DENSITIES, strict=True)):
        budget(ax)
        for prefix, dash, marker in (("RF", "-", "o"), ("DUP", (0, (3, 2)), "s")):
            xs, ys = zip(*(point(groups, f"fixed-{prefix}-{k}", i) for k in range(1, 5)),
                         strict=True)
            ax.plot(xs, ys, color=GREY, linestyle=dash, marker=marker, markersize=3.2,
                    markerfacecolor="white", markeredgewidth=0.8, zorder=2)
            if i == 0:
                ax.annotate(f"{prefix}-k", (xs[-1], ys[-1]), xytext=(0, 5),
                            textcoords="offset points", fontsize=6.5, color=MUTED, ha="center")
        x, y = point(groups, "fixed-VLC", i)
        ax.plot([x], [y], marker="D", color=GREY, markersize=3.6, zorder=3)
        if i == 0:
            ax.annotate("VLC only", (x, y), xytext=(4, -1), textcoords="offset points",
                        fontsize=6.5, color=MUTED, va="center")
        pts = sorted(point(groups, n, i) for n in rules)
        ax.plot(*zip(*pts, strict=True), color=RULE, marker="o", markersize=3.4, zorder=5)
        # ringed like Fig. 3; the uncalibrated rule sits on it, drawn smaller so both show
        ax.plot(*point(groups, data["analysis"]["primary_rule"], i), marker="o", markersize=7.0,
                color=RULE, markeredgecolor=INK, markeredgewidth=0.6, linestyle="", zorder=5.5)
        ax.plot(*point(groups, "geometry-vlc-rf2", i), marker="^", color=GREY,
                markeredgecolor=INK, markeredgewidth=0.5, markersize=4.6, linestyle="", zorder=6)
        ax.plot(*point(groups, "original-estimator-dup4", i), marker="v", color=AQUA,
                markersize=4.6, linestyle="", zorder=6)
        ax.plot(*point(groups, "uncalibrated-t4-DUP-2", i), marker="P", color=AQUA,
                markeredgecolor=INK, markeredgewidth=0.4, markersize=4.0, linestyle="", zorder=6)
        for name in ("oracle-t4-DUP-2", "oracle-t1-DUP-2"):
            ax.plot(*point(groups, name, i), marker="*", color=INK, markersize=6.5,
                    linestyle="", zorder=7)
        x0, x1, y0, y1 = zoom[density]
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, linestyle=":",
                               linewidth=0.7, edgecolor=MUTED, zorder=4))
        ax.set_xlim(-0.2, 4.4)
    # legend fills column by column: fixed actions | estimators | rules and oracle | guides
    handles = [
        Line2D([], [], color=GREY, marker="o", markerfacecolor="white", markersize=3.2,
               label="Fixed RF-k (all vehicles)"),
        Line2D([], [], color=GREY, linestyle=(0, (3, 2)), marker="s", markerfacecolor="white",
               markersize=3.2, label="Fixed DUP-k"),
        Line2D([], [], color=GREY, marker="D", linestyle="", markersize=3.6,
               label="Fixed VLC only"),
        Line2D([], [], color=GREY, marker="^", markeredgecolor=INK, markeredgewidth=0.5,
               linestyle="", markersize=4.6, label="Geometry heuristic"),
        Line2D([], [], color=AQUA, marker="v", linestyle="", markersize=4.6,
               label="Original estimator"),
        Line2D([], [], color=AQUA, marker="P", markeredgecolor=INK, markeredgewidth=0.4,
               linestyle="", markersize=4.8, label="Uncalibrated estimator"),
        Line2D([], [], color=RULE, marker="o", markersize=3.4, label="Calibrated rule family"),
        Line2D([], [], color=RULE, marker="o", markersize=7.0, markeredgecolor=INK,
               markeredgewidth=0.6, linestyle="", label="Primary rule (t4-DUP-2)"),
        Line2D([], [], color=INK, marker="*", linestyle="", markersize=6.5,
               label=r"Oracle, $\tau=10^{-2}$ and $10^{-3}$ (coincide)"),
        Line2D([], [], color=INK, linestyle=BUDGET_STYLE, linewidth=1.0,
               label=r"Budget $5\times10^{-3}$"),
        Rectangle((0, 0), 1, 1, fill=False, linestyle=":", linewidth=0.7, edgecolor=MUTED,
                  label="Region shown in Fig. 3"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4,
               handlelength=1.8, columnspacing=1.6)
    return save(fig, root, "fig2_knowledge_ladder")


# ------------------------------------------------------------------ Fig. 3


def fig3_headline(root: Path, data: dict[str, Any]) -> tuple[Path, dict[int, tuple]]:
    groups = data["analysis"]["groups"]
    headline = data["analysis"]["headline_lambda"]
    fig, axes = density_axes(PAGE_IN, 2.45)
    rules = [n for n in groups if n.startswith("causal-")]
    lambdas = sorted(int(n.split("lambda")[1]) for n in groups if n.startswith("rf-lambda"))
    zoom: dict[int, tuple[float, float, float, float]] = {}
    for i, (ax, density) in enumerate(zip(axes, DENSITIES, strict=True)):
        budget(ax, shade=True)
        pts = sorted(point(groups, n, i) for n in rules)
        ax.plot(*zip(*pts, strict=True), color=RULE, marker="o", markersize=3.6, zorder=4)
        primary = point(groups, data["analysis"]["primary_rule"], i)
        ax.plot(*primary, marker="o", markersize=6.0, color=RULE, markeredgecolor=INK,
                markeredgewidth=0.6, zorder=6)
        means = []
        for penalty in lambdas:
            group = groups[f"rf-lambda{penalty}"]
            color = PPO_RAMP[penalty]
            for member in group["per_member"].values():
                ax.plot(member["rf"][i], member["miss"][i], marker="o", markersize=2.6,
                        color=color, alpha=0.75, linestyle="", zorder=5)
            means.append(point(groups, f"rf-lambda{penalty}", i))
            ax.plot(*means[-1], marker="D" if penalty == headline else "o",
                    markersize=5.6, color=color, markeredgecolor=INK, markeredgewidth=0.6,
                    linestyle="", zorder=7)
        ax.plot(*zip(*means, strict=True), color=PPO_RAMP[30], linestyle=(0, (2, 2)),
                linewidth=0.8, zorder=3)
        xs = [p[0] for p in pts + means] + [m["rf"][i] for p in lambdas
                                            for m in groups[f"rf-lambda{p}"]["per_member"].values()]
        ys = [p[1] for p in pts + means] + [m["miss"][i] for p in lambdas
                                            for m in groups[f"rf-lambda{p}"]["per_member"].values()]
        x0, x1 = min(xs) - 0.08, max(xs) + 0.08
        y0, y1 = min(ys) / 1.5, max(max(ys) * 1.5, BUDGET * 2)
        ax.set_xlim(x0, x1)
        zoom[density] = (x0, x1, y0, y1)
    axes[0].set_ylim(min(z[2] for z in zoom.values()), max(z[3] for z in zoom.values()))
    handles = [Line2D([], [], color=RULE, marker="o", markersize=3.6,
                      label="Calibrated rule family"),
               Line2D([], [], color=RULE, marker="o", markersize=6.0, markeredgecolor=INK,
                      markeredgewidth=0.6, linestyle="", label="Primary rule (t4-DUP-2)")]
    handles += [Line2D([], [], color=PPO_RAMP[p], marker="D" if p == headline else "o",
                       markeredgecolor=INK, markeredgewidth=0.6, markersize=5.0, linestyle="",
                       label=f"PPO $\\lambda$={p} (mean of 5 seeds)") for p in lambdas]
    handles += [Line2D([], [], color=GREY, marker="o", markersize=2.6, alpha=0.75, linestyle="",
                       label="PPO single seed"),
                Line2D([], [], color=INK, linestyle=BUDGET_STYLE, linewidth=1.0,
                       label="Budget (shaded: met)")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4,
               handlelength=1.8, columnspacing=1.2)
    return save(fig, root, "fig3_ppo_vs_rule"), zoom


# ------------------------------------------------------------------ Fig. 4


def _class_of(label: str) -> int:
    return 0 if label == "VLC" else 1 if label.startswith("DUP") else 2


def action_grid(maps: list[dict[str, dict[str, int]]], extent: float, bin_m: float
                ) -> np.ndarray:
    size = int(round(2 * extent / bin_m))
    grid = np.zeros((3, size, size))
    for policy_map in maps:
        for label, cells in policy_map.items():
            cls = _class_of(label)
            for key, count in cells.items():
                ix, iy = (int(v) for v in key.split(","))
                grid[cls, iy, ix] += count
    return grid


def _window(totals: list[np.ndarray], extent: float, bin_m: float, coverage: float = 0.99
            ) -> tuple[float, float, float, float]:
    """Smallest centred window holding `coverage` of packets, padded, with the transmitter."""

    total = np.sum(totals, axis=0)
    centers = -extent + bin_m * (np.arange(total.shape[0]) + 0.5)

    def bounds(weights: np.ndarray) -> tuple[float, float]:
        cumulative = np.cumsum(weights) / weights.sum()
        tail = (1 - coverage) / 2
        return (centers[np.searchsorted(cumulative, tail)],
                centers[min(np.searchsorted(cumulative, 1 - tail), len(centers) - 1)])

    x0, x1 = bounds(total.sum(axis=0))
    y0, y1 = bounds(total.sum(axis=1))
    return min(x0, 0) - 10, max(x1, 0) + 10, min(y0, 0) - 10, max(y1, 0) + 10


def _action_map_panels(data: dict[str, Any]) -> tuple[tuple, dict, float, tuple]:
    """Per-policy, per-density action grids of the primary rule and the headline PPO seeds."""

    analysis = data["analysis"]
    headline = analysis["headline_lambda"]
    members = analysis["groups"][f"rf-lambda{headline}"]["members"]
    policies = (("Calibrated rule", [analysis["primary_rule"]]),
                (f"PPO $\\lambda$={headline} (5 seeds)", members))
    grids: dict[tuple[int, int], np.ndarray] = {}
    extent = bin_m = 0.0
    for r, (_, names) in enumerate(policies):
        results = [json.loads((data["results_dir"] / f"{n}.json").read_text(encoding="utf-8"))
                   for n in names]
        extent, bin_m = results[0]["action_map_extent_m"], results[0]["action_map_bin_m"]
        for c, density in enumerate(DENSITIES):
            grids[r, c] = action_grid([res["action_map"][str(density)] for res in results],
                                      extent, bin_m)
    window = _window([g.sum(axis=0) for g in grids.values()], extent, bin_m)
    return policies, grids, extent, window


def _draw_action_map(ax: Any, grid: np.ndarray, extent: float, window: tuple, min_count: int
                     ) -> None:
    total = grid.sum(axis=0)
    image = np.ones((*total.shape, 4))
    dominant = grid.argmax(axis=0)
    share = np.divide(grid.max(axis=0), total, out=np.zeros_like(total), where=total > 0)
    strength = np.clip((share - 1 / 3) / (2 / 3), 0.25, 1.0)
    for cls, (_, color) in enumerate(ACTION_CLASSES):
        rgba = np.array(to_rgba(color))
        mask = (dominant == cls) & (total >= min_count)
        image[mask] = 1 - strength[mask, None] * (1 - rgba)
        image[mask, 3] = 1.0
    image[total < min_count] = (1, 1, 1, 0)
    ax.imshow(image, origin="lower", extent=(-extent, extent, -extent, extent),
              interpolation="nearest", zorder=1)
    ax.add_patch(Rectangle((-4.5, -0.9), 4.5, 1.8, color=INK, zorder=3))
    x0, x1, y0, y1 = window
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.grid(True, color="#ecebe7", linewidth=0.4, zorder=0)


def fig4_action_maps(root: Path, data: dict[str, Any], *, min_count: int = 20) -> Path:
    rows, grids, extent, window = _action_map_panels(data)
    x0, x1, y0, y1 = window
    # size the figure to the equal-aspect panels so no empty band opens between the rows
    left, right, wspace, hspace, top_in, bottom_in = 0.1, 0.99, 0.06, 0.12, 0.25, 0.42
    panel_h = (right - left) * PAGE_IN / (3 + 2 * wspace) * (y1 - y0) / (x1 - x0)
    height = top_in + bottom_in + panel_h * (2 + hspace)
    fig, axes = plt.subplots(2, 3, figsize=(PAGE_IN, height), sharex=True, sharey=True,
                             gridspec_kw={"wspace": wspace, "hspace": hspace, "left": left,
                                          "right": right, "top": 1 - top_in / height,
                                          "bottom": bottom_in / height})
    for (r, c), grid in grids.items():
        ax = axes[r, c]
        _draw_action_map(ax, grid, extent, window, min_count)
        if r == 0:
            ax.set_title(f"{DENSITIES[c]} veh/lane-km", pad=3)
        if r == 1:
            ax.set_xlabel("Ahead of transmitter (m)")
        if c == 0:
            ax.set_ylabel(f"{rows[r][0]}\nLeft of transmitter (m)")
    handles = [Rectangle((0, 0), 1, 1, color=color, label=name) for name, color in ACTION_CLASSES]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
               handlelength=1.2)
    return save(fig, root, "fig4_action_maps")


MAP_CLASSES = (("VLC only", "#1baf7a"), ("VLC + RF backup", "#4a3aa7"), ("RF only", "#bdbcb7"))


def fig_action_maps_column(root: Path, data: dict[str, Any], *, min_count: int = 20,
                           clear: float = 2 / 3, pad_y: float = 2.5) -> Path:
    """Single-column action maps for the paper: densities by rows, policies by columns.

    Each 5-m cell shows its most frequent action class as a vector square: full size when that
    class holds at least `clear` of the cell's packets, half size when the decisions are mixed.
    Class is carried by colour and lightness (dark backup, mid VLC, light RF only), mixing by
    size, so the map reads in grayscale and under colour-vision deficiency."""

    from matplotlib.collections import PatchCollection

    policies, grids, extent, window = _action_map_panels(data)
    x0, x1, y0, y1 = window
    # _window pads the 99% band by 10 m. Panel height grows with the lateral range at equal
    # aspect, and the paper column is short of height, so pad that band by pad_y instead.
    y0, y1 = y0 + 10 - pad_y, y1 - 10 + pad_y
    titles = ("(a) Rule, DUP-2 backup", "(b) PPO $\\lambda$=30, five seeds")
    with plt.rc_context({"xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8}):
        left, right, wspace, hspace, top_in, bottom_in = 0.155, 0.93, 0.07, 0.08, 0.44, 0.34
        panel_h = (right - left) * COLUMN_IN / (2 + wspace) * (y1 - y0) / (x1 - x0)
        height = top_in + bottom_in + panel_h * (3 + 2 * hspace)
        fig, axes = plt.subplots(3, 2, figsize=(COLUMN_IN, height), sharex=True, sharey=True,
                                 gridspec_kw={"wspace": wspace, "hspace": hspace,
                                              "left": left, "right": right,
                                              "top": 1 - top_in / height,
                                              "bottom": bottom_in / height})
        for (p, d), grid in grids.items():
            ax = axes[d, p]
            bin_m = 2 * extent / grid.shape[1]
            centres = -extent + bin_m * (np.arange(grid.shape[1]) + 0.5)
            total = grid.sum(axis=0)
            dominant = grid.argmax(axis=0)
            share = np.divide(grid.max(axis=0), total, out=np.zeros_like(total),
                              where=total > 0)
            for cls, (_, colour) in enumerate(MAP_CLASSES):
                squares = []
                for iy, ix in zip(*np.nonzero((dominant == cls) & (total >= min_count))):
                    side = bin_m if share[iy, ix] >= clear else 0.5 * bin_m
                    squares.append(Rectangle((centres[ix] - side / 2, centres[iy] - side / 2),
                                             side, side))
                ax.add_collection(PatchCollection(squares, facecolor=colour,
                                                  edgecolor="none", zorder=2))
            ax.add_patch(Rectangle((-4.5, -0.9), 4.5, 1.8, color=INK, zorder=3))
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.set_aspect("equal")
            ax.grid(True, color="#ecebe7", linewidth=0.4, zorder=0)
            if d == 0:
                ax.set_title(titles[p], pad=3)
            if p == 1:
                ax.annotate(f"{DENSITIES[d]} veh/lane-km", xy=(1.04, 0.5),
                            xycoords="axes fraction", rotation=270, ha="left", va="center")
        fig.supxlabel("Ahead of follower (m)", y=0.0, va="bottom", fontsize=8)
        fig.supylabel("Left of follower (m)", x=0.0, ha="left", fontsize=8)
        from matplotlib.legend_handler import HandlerTuple
        handles = [Line2D([], [], linestyle="", marker="s", markersize=6.0, color=colour,
                          label=name) for name, colour in MAP_CLASSES]
        # A mixed cell is a half-size square in its most frequent class's colour, so the
        # legend shows one small square per class rather than a separate grey swatch.
        mixed = tuple(Line2D([], [], linestyle="", marker="s", markersize=2.8, color=colour)
                      for _, colour in MAP_CLASSES)
        follower = Line2D([], [], color=INK, linewidth=2.6, solid_capstyle="butt")
        labels = [name for name, _ in MAP_CLASSES] + ["mixed", "follower"]
        # One legend row leaves a clear gap above the panel titles; the spacing is tight so
        # the row stays inside the column width.
        fig.legend(handles=handles + [mixed, follower], labels=labels, loc="upper center",
                   bbox_to_anchor=(0.5, 1.0), ncol=5, handlelength=1.1, handletextpad=0.2,
                   columnspacing=0.5, borderaxespad=0.1,
                   handler_map={tuple: HandlerTuple(ndivide=None, pad=0.05)})
        return save(fig, root, "fig_action_maps_column")


# ------------------------------------------------------------------ Fig. 5


def training_curves(root: Path, runs: dict[str, tuple[int, Path, Path]], *, skip: int = 0
                    ) -> dict[int, Any]:
    """Per lambda: (transitions, worst-density miss, equal-density RF) per checkpoint and seed."""

    curves: dict[int, dict[str, Any]] = {}
    for run, (penalty, result_path, run_dir) in runs.items():
        result = json.loads(result_path.read_text(encoding="utf-8"))
        reports = sorted((run_dir / "iterations").glob("iteration-*.json"))
        transitions = [json.loads(p.read_text(encoding="utf-8"))["cumulative_counters"][
            "environment_transitions"] for p in reports]
        xs, worst, rf = [], [], []
        selected = None
        for name in sorted(result["results"], key=lambda n: int(n.rsplit("-i", 1)[1])):
            index = int(name.rsplit("-i", 1)[1])
            if skip:
                metrics = checkpoint_metrics(result_path.parent / "windows" / name, skip)
            else:
                rows = result["results"][name]
                metrics = {d: (rows[str(d)]["conditional_miss"], rows[str(d)]["rf_reservations"])
                           for d in DENSITIES}
            xs.append(transitions[index - 1])
            worst.append(max(metrics[d][0] for d in DENSITIES))
            rf.append(sum(metrics[d][1] for d in DENSITIES) / 3)
            if name == result["selection"]["selected"]:
                selected = len(xs) - 1
        curves.setdefault(penalty, {})[run] = {"x": xs, "worst": worst, "rf": rf,
                                               "selected": selected}
    return curves


def fig5_training(root: Path, curves: dict[int, Any], *, name: str = "fig5_training_curves"
                  ) -> Path:
    """Seed mean per lambda with the min-max range of the seeds as a light band."""

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(COLUMN_IN, 3.1), sharex=True,
                                      gridspec_kw={"hspace": 0.12})
    log_miss_axis(top)
    budget(top)
    handles = []
    for penalty, runs in sorted(curves.items()):
        color = PPO_RAMP.get(penalty, GREY)
        grid = np.array(sorted({x for run in runs.values() for x in run["x"]}))
        for key, axis in (("worst", top), ("rf", bottom)):
            values = np.array([np.interp(grid, run["x"], run[key]) for run in runs.values()])
            axis.fill_between(grid / 1e3, values.min(axis=0), values.max(axis=0), color=color,
                              alpha=0.15, linewidth=0, zorder=2)
            axis.plot(grid / 1e3, values.mean(axis=0), color=color, linewidth=1.7,
                      linestyle=PPO_DASH.get(penalty, "-"), zorder=5)
        handles.append(Line2D([], [], color=color, linewidth=1.6,
                              linestyle=PPO_DASH.get(penalty, "-"), label=f"$\\lambda$={penalty}"))
    top.set_ylabel("Worst-density miss")
    bottom.set_ylabel("RF reservations\nper packet")
    bottom.set_xlabel("Training transitions (thousands)")
    for axis in (top, bottom):
        axis.grid(True, color="#ecebe7", linewidth=0.5)
    handles += [Rectangle((0, 0), 1, 1, color=GREY, alpha=0.3, label="Range of 5 seeds"),
                Line2D([], [], color=INK, linestyle=BUDGET_STYLE, linewidth=1.0,
                       label="Budget")]
    # Column-major legend: rows read lambda 10, 30, 100 / seed range, budget.
    lam, extra = handles[:3], handles[3:]
    ordered = [lam[0], extra[0], lam[1], extra[1], lam[2]] if len(lam) == 3 else handles
    fig.legend(handles=ordered, loc="lower center", bbox_to_anchor=(0.5, 0.9), ncol=3,
               fontsize=7, handlelength=1.8, columnspacing=1.0)
    fig.subplots_adjust(top=0.86)
    return save(fig, root, name)


def rf_only_runs(root: Path) -> dict[str, tuple[int, Path, Path]]:
    runs = {}
    for path in sorted((root / RF_DEVELOPMENT).glob("result-lambda*-seed*.json")):
        run = path.stem.removeprefix("result-")
        penalty = int(run.split("-")[0].removeprefix("lambda"))
        runs[run] = (penalty, path, root / f"artifacts/logs/paper-rf-only-ppo-{run}")
    return runs


# ------------------------------------------------------------------ Table II


def table2(root: Path, data: dict[str, Any]) -> Path:
    groups = data["analysis"]["groups"]
    headline = data["analysis"]["headline_lambda"]
    lambdas = sorted(int(n.split("lambda")[1]) for n in groups if n.startswith("rf-lambda"))

    def fmt_interval(pair: list[float]) -> str:
        return f"[{pair[0]:+.3f}, {pair[1]:+.3f}]"

    lines = [r"\begin{tabular}{llcccccc}", r"\toprule",
             r"Policy & $\rho$ & Miss ($10^{-3}$) & RF/pkt & RF saved, 95\% CI & "
             r"$P(\mathrm{miss}>b)$ & Seeds ok & Cost, $p=1$ \\", r"\midrule"]
    order = [data["analysis"]["primary_rule"]] + [f"rf-lambda{p}" for p in lambdas]
    order += [n for n in ("p1-lambda30", "p1-lambda100", "dual-lambda10") if n in groups]
    for name in order:
        group = groups[name]
        label = {data["analysis"]["primary_rule"]: "Calibrated rule"}.get(name, name)
        if name.startswith("rf-lambda"):
            label = f"RF-only PPO, $\\lambda$={name.removeprefix('rf-lambda')}" + (
                " (headline)" if int(name.removeprefix("rf-lambda")) == headline else "")
        elif name.startswith("p1-lambda"):
            label = f"Price-1 PPO, $\\lambda$={name.removeprefix('p1-lambda')}"
        elif name == "dual-lambda10":
            label = r"Dual-ascent PPO ($\lambda\approx10$)"
        for i, density in enumerate(DENSITIES):
            ci = (fmt_interval(group["vs_primary_rule"]["rf_saved_95"][i])
                  if name != data["analysis"]["primary_rule"] else "--")
            seeds = (f"{group['feasible_members']}/{len(group['members'])}" if i == 0 else "")
            lines.append(f"{label if i == 0 else ''} & {density} & {1e3 * group['miss'][i]:.2f}"
                         f" & {group['rf'][i]:.3f} & {ci} & "
                         f"{group['p_miss_above_budget'][i]:.2f} & {seeds} & "
                         f"{group['cost']['1'][i]:.3f} \\\\")
        lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path = root / OUT / f"table2_main_numbers{_suffix}.tex"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


TABLE1_ROWS = (
    ("Service", r"300 B, 3-ms deadline, $10^{-5}$ target",
     r"300 B every 100 ms, 10-ms deadline, $5\times10^{-3}$ budget"),
    ("Mobility", "Manhattan-grid traces, 10/20/30 veh/lane-km",
     "same grid and densities; 900-s traces"),
    ("RF access", r"analytical pool ($M=400$, 0.5-ms attempts); contenders within $R_{ct}$ scaled by RF fraction $f$",
     r"NR mode 2 ($M=800$, 2-ms attempts, 2-antenna MRC); attempts reserved within 200 m in each period; half duplex"),
    ("VLC", "headlamp--photodiode OOK; blockage-onset rate",
     "same link; per-frame building and vehicle blockage; finite TX/RX slots"),
    ("Information", r"noisy vehicle states ($\sigma_p$ 0.5 m, $\sigma_\theta$ $2^\circ$, 50 ms, 200-ms forecast)",
     "same, plus action-dependent optical feedback"),
    ("Decision", "ideal allocation; seven threshold rules with 0--3 RF fallback",
     "per packet: VLC, RF-$k$, DUP-$k$; calibrated rule or PPO"),
    ("Resource metric", r"pool demand $\mathcal{D}(f)$", r"RF reservations per packet ($fN$ in $\mathcal{D}$)"),
)


def table1(root: Path) -> Path:
    """Part I versus this paper (static; values from both configurations)."""

    lines = [r"\begin{tabular}{p{0.20\columnwidth}p{0.32\columnwidth}p{0.40\columnwidth}}",
             r"\toprule", r" & Part I & This paper \\", r"\midrule"]
    lines += [f"{a} & {b} & {c} \\\\" for a, b, c in TABLE1_ROWS]
    lines += [r"\bottomrule", r"\end{tabular}"]
    path = root / OUT / "table1_part1_vs_part2.tex"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    global _suffix
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", choices=("training", "final", "all", "maps"))
    parser.add_argument("--views", default="steady,full,skip2")
    args = parser.parse_args()
    style()
    if args.what == "maps":
        data = load_final(ROOT, "steady")
        print(fig4_action_maps(ROOT, data))
        print(fig_action_maps_column(ROOT, data))
        return
    print(table1(ROOT))
    views = args.views.split(",")
    for view in views:
        _suffix = VIEW_SUFFIX[view]
        if args.what in ("training", "all") and view != "skip2":
            curves = training_curves(ROOT, rf_only_runs(ROOT), skip=0 if view == "full" else 1)
            print(fig5_training(ROOT, curves))
        if args.what in ("final", "all"):
            data = load_final(ROOT, view)
            path, zoom = fig3_headline(ROOT, data)
            print(path)
            print(fig2_ladder(ROOT, data, zoom))
            print(table2(ROOT, data))
            if view == "steady":
                _suffix = ""
                print(fig4_action_maps(ROOT, data))
                print(fig_action_maps_column(ROOT, data))


if __name__ == "__main__":
    main()
